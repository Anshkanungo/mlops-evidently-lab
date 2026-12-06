"""Build the two batches Evidently compares: reference (older products) and current (newer).

1. Label the OFF snapshot with the MLflow lab's own script (scripts/build_eval_set.py, a byte-for-byte
   copy), so the 28,223 products and their expected diets are exactly the MLflow lab's eval set.
2. Add each product's last edit time, OFF completeness score and scan count from the snapshot.
3. Turn the evidence into columns Evidently can compare (lengths and counts, not raw text).
4. Run the champion rules (v3) to add predicted_diet and the rule that fired.
5. Split by last edit: before 2025 -> reference, 2025 or later -> current.

Usage:
    python -m src.prepare            # writes data/reference.parquet, data/current.parquet, data/batches.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from scripts.build_eval_set import build
from src.predict import metrics, predict

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
CUTOFF = pd.Timestamp('2025-01-01')  # edited before -> reference; on or after -> current
TARGET, PREDICTION = 'expected_diet', 'predicted_diet'  # column roles for Evidently: src/monitor.py


def count_ingredients(text):
    """Top-level ingredients: items split by ',' or ';' outside brackets. 'Sugar, Spice (salt, pepper)' -> 2."""
    depth, items, current = 0, 0, ''
    for ch in text:
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth = max(depth - 1, 0)
        if ch in ',;' and depth == 0:
            items += bool(current.strip())
            current = ''
        else:
            current += ch
    return items + bool(current.strip())


def add_features(df):
    """Numeric and categorical columns for drift, from the evidence columns."""
    out = df.copy()
    out['ingredients_chars'] = out['ingredients_text'].str.len()
    out['ingredients_count'] = out['ingredients_text'].map(count_ingredients)
    out['n_allergens'] = out['allergens'].map(len)
    out['n_traces'] = out['traces'].map(len)
    out['has_allergen_tags'] = out['n_allergens'].gt(0).map({True: 'yes', False: 'no'})
    return out


def label_snapshot(snapshot, golden):
    """The MLflow lab's eval set + edit time, completeness and scans from the snapshot."""
    labelled, _, _ = build(snapshot, golden)
    extra = pd.read_parquet(snapshot, columns=['barcode', 'last_modified_t', 'completeness', 'unique_scans_n'])
    extra = extra.drop_duplicates('barcode').rename(columns={'unique_scans_n': 'scans'})
    df = labelled.merge(extra, on='barcode', how='left', validate='one_to_one')
    if df['last_modified_t'].isna().any():
        raise ValueError('some labelled products have no last_modified_t')
    df['last_modified'] = pd.to_datetime(df['last_modified_t'], unit='s')
    for col in ('allergens', 'traces'):
        df[col] = df[col].map(list)
    return df.drop(columns='last_modified_t')


def split_batches(df, cutoff=CUTOFF):
    old = df['last_modified'] < cutoff
    return df[old].reset_index(drop=True), df[~old].reset_index(drop=True)


def summarize(df):
    test = df[df['split'] == 'test']
    return {
        'rows': len(df),
        'edited': [str(df['last_modified'].min().date()), str(df['last_modified'].max().date())],
        'by_diet': df[TARGET].value_counts().to_dict(),
        'test_rows': len(test),
        # quality on the test split only: v3 was tuned on dev, so dev scores are optimistic
        'test_metrics': metrics(test[TARGET], test[PREDICTION]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--snapshot', type=Path, default=DATA / 'off_products.parquet')
    ap.add_argument('--golden', type=Path, default=DATA / 'golden_products.json')
    args = ap.parse_args()

    golden = json.loads(args.golden.read_text())['products']
    df = predict(add_features(label_snapshot(args.snapshot, golden)))
    reference, current = split_batches(df)
    reference.to_parquet(DATA / 'reference.parquet', index=False)
    current.to_parquet(DATA / 'current.parquet', index=False)

    summary = {
        'snapshot': args.snapshot.name,
        'snapshot_md5': hashlib.md5(args.snapshot.read_bytes()).hexdigest(),
        'labelled_products': len(df),
        'cutoff': str(CUTOFF.date()),
        'reference': summarize(reference),
        'current': summarize(current),
    }
    (DATA / 'batches.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
