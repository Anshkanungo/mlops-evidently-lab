"""Build a labelled eval set from Pantry Path's Open Food Facts snapshot.

The snapshot (410,009 products) has no hand labels, so the expected diet comes from
OFF fields the diet rules never read, which keeps the test from being circular:

    vegan           the label `en:vegan` (a claim or certification printed on the pack)
    non-vegetarian  a meat / fish category (en:meats, en:seafood, ...)
    vegetarian      a dairy-milk or eggs category, and not labelled vegan

Each product gets a fixed `split` from a hash of its barcode: 80% `dev` (look at its
mistakes, tune the rules) and 20% `test` (score only; never tuned on).

Duplicates: OFF often lists one product under several barcodes. Rows with the same name and
ingredients are kept once, and a dev copy wins, so test holds only products dev has never seen
(nothing moves from dev into test). Golden products, and copies of them, are left out entirely:
the golden set is the registry's independent gate, and the baseline trains on dev.

Products whose evidence conflicts (a meat category *and* a vegan label, a meat-alternative
category, or a plant-milk category) are dropped, not guessed. Cheese is left out: animal
rennet makes many cheeses non-vegetarian, and the label rarely says which.

Usage:
    python scripts/build_eval_set.py --snapshot data/off_products.parquet
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

MEAT_CATEGORIES = {'en:meats', 'en:prepared-meats', 'en:sausages', 'en:poultries', 'en:seafood',
                   'en:fishes', 'en:meals-with-meat'}
VEGETARIAN_CATEGORIES = {'en:milks', 'en:eggs'}
CONFLICT_CATEGORIES = {'en:meat-alternatives', 'en:meat-analogues', 'en:plant-based-milk-alternatives',
                       'en:milk-substitutes', 'en:dairy-substitutes', 'en:plant-based-foods'}
TEST_SHARE = 5  # 1 in 5 barcodes -> test
KEEP = ['barcode', 'split', 'name', 'brand', 'expected_diet', 'label_source', 'ingredients_text', 'allergens', 'traces',
        'complete']


def split_of(barcode):
    """'test' for 1 in TEST_SHARE barcodes, else 'dev'. Same answer on every machine and rerun."""
    return 'test' if int(hashlib.md5(barcode.encode()).hexdigest()[:8], 16) % TEST_SHARE == 0 else 'dev'


def content_key(name, ingredients_text):
    """Name + ingredients, lower-cased, punctuation and spacing ignored: one key per real product."""
    norm = lambda s: ' '.join(re.sub(r'\W+', ' ', (s or '').lower()).split())
    return norm(name) + '|' + norm(ingredients_text)


def as_set(tags):
    return set(tags) if tags is not None else set()


def expected_diet(labels, categories):
    """(diet, source) or (None, reason it was dropped)."""
    vegan_label = 'en:vegan' in labels
    meat = categories & MEAT_CATEGORIES
    if categories & CONFLICT_CATEGORIES and not vegan_label:
        return None, 'plant-based category'
    if meat and (vegan_label or 'en:vegetarian' in labels):
        return None, 'meat category + veg label'
    if meat:
        return 'non-vegetarian', 'category ' + sorted(meat)[0]
    if vegan_label:
        return 'vegan', 'label en:vegan'
    veg = categories & VEGETARIAN_CATEGORIES
    if veg:
        return 'vegetarian', 'category ' + sorted(veg)[0]
    return None, 'no usable label'


def dedupe(out, golden):
    """Drop golden products (by barcode or content) and keep one row per content key, dev first."""
    keys = [content_key(n, t) for n, t in zip(out['name'], out['ingredients_text'])]
    out = out.assign(key=keys)
    golden_keys = {content_key(p['name'], p['evidence']['ingredients_text']) for p in golden}
    golden_codes = {p['barcode'] for p in golden}
    is_golden = out['barcode'].isin(golden_codes) | out['key'].isin(golden_keys)
    kept = out[~is_golden].sort_values('split', kind='stable')  # 'dev' sorts before 'test'
    deduped = kept.drop_duplicates('key', keep='first').sort_index()
    removed = {'golden products and their copies': int(is_golden.sum()),
               'test copies of a dev product': int(((kept['split'] == 'test')
                                                     & kept['key'].isin(set(kept.loc[kept['split'] == 'dev', 'key']))).sum()),
               'all duplicate rows removed': int(len(kept) - len(deduped))}
    return deduped.drop(columns='key'), removed


def build(snapshot, golden):
    df = pd.read_parquet(snapshot)
    text = df['ingredients_text'].fillna('').where(df['ingredients_lang'].eq('en'), '')
    labelled = [expected_diet(as_set(l), as_set(c)) for l, c in zip(df['labels_tags'], df['categories_tags'])]
    out = pd.DataFrame({
        'barcode': df['barcode'],
        'split': df['barcode'].map(split_of),
        'name': df['product_name'].fillna(''),
        'brand': df['brands'].fillna(''),
        'expected_diet': [d for d, _ in labelled],
        'label_source': [s for _, s in labelled],
        'ingredients_text': text,
        # same shape as the golden set: tags without the 'en:' prefix
        'allergens': [[t.removeprefix('en:') for t in (a if a is not None else [])] for a in df['allergens_tags']],
        'traces': [[t.removeprefix('en:') for t in (a if a is not None else [])] for a in df['traces_tags']],
        # the snapshot has no `states_tags`, so "complete" = English ingredient text present
        'complete': text.str.strip().ne(''),
    })
    dropped = out.loc[out['expected_diet'].isna(), 'label_source'].value_counts()
    out = out[out['expected_diet'].notna() & out['complete']].drop_duplicates('barcode')
    out, removed = dedupe(out, golden)
    return out[KEEP].reset_index(drop=True), dropped, removed


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--snapshot', type=Path, default=ROOT / 'data' / 'off_products.parquet')
    ap.add_argument('--golden', type=Path, default=ROOT / 'data' / 'golden_products.json')
    ap.add_argument('--out', type=Path, default=ROOT / 'data' / 'off_eval.parquet')
    args = ap.parse_args()

    golden = json.loads(args.golden.read_text())['products']
    out, dropped, removed = build(args.snapshot, golden)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    summary = {
        # file name only: where it sits differs per machine; the md5 is what identifies it
        'snapshot': args.snapshot.name,
        'snapshot_md5': hashlib.md5(args.snapshot.read_bytes()).hexdigest(),
        'rows': len(out),
        'by_diet': out['expected_diet'].value_counts().to_dict(),
        'by_split': {k: g['expected_diet'].value_counts().to_dict() for k, g in out.groupby('split')},
        'by_source': out['label_source'].value_counts().to_dict(),
        'dropped': dropped.to_dict(),
        'duplicates': removed,
    }
    args.out.with_suffix('.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
