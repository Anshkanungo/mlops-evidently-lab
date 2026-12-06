import json
from pathlib import Path

import pandas as pd
import pytest

from src.prepare import add_features, count_ingredients, label_snapshot, split_batches

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = json.loads((ROOT / 'data' / 'golden_products.json').read_text())['products']


@pytest.mark.parametrize('text, n', [
    ('', 0),
    ('Sugar', 1),
    ('Sugar, salt; pepper', 3),
    ('Spice (salt, pepper), oil', 2),
    ('Chocolate [cocoa, sugar (cane)], milk,', 2),
])
def test_count_ingredients_ignores_commas_inside_brackets(text, n):
    assert count_ingredients(text) == n


def test_add_features():
    df = pd.DataFrame([{'ingredients_text': 'Milk, sugar (cane, beet)', 'allergens': ['milk'], 'traces': []}])
    row = add_features(df).iloc[0]
    assert (row['ingredients_chars'], row['ingredients_count'], row['n_allergens'], row['n_traces']) == (24, 2, 1, 0)
    assert row['has_allergen_tags'] == 'yes'


def test_split_at_cutoff():
    df = pd.DataFrame({'last_modified': pd.to_datetime(['2024-12-31 23:59:59', '2025-01-01 00:00:00', '2020-05-01 12:00:00'])})
    reference, current = split_batches(df)
    assert len(reference) == 2 and len(current) == 1
    assert current['last_modified'].iloc[0] == pd.Timestamp('2025-01-01')


def snapshot_row(barcode, name, text, labels=(), categories=(), allergens=(), t=1_700_000_000):
    return {'barcode': barcode, 'code': barcode, 'product_name': name, 'brands': 'B', 'categories_tags': list(categories),
            'allergens_tags': list(allergens), 'traces_tags': [], 'ingredients_text': text, 'ingredients_lang': 'en',
            'labels_tags': list(labels), 'ingredients_analysis_tags': [], 'unique_scans_n': 3, 'completeness': 0.5,
            'last_modified_t': t}


def test_label_snapshot_keeps_labelled_products_and_adds_edit_time(tmp_path):
    rows = [snapshot_row('111', 'Beef jerky', 'Beef, salt', categories=['en:meats'], t=1_735_689_600),  # 2025-01-01
            snapshot_row('222', 'Oat bar', 'Oats, sugar', labels=['en:vegan']),
            snapshot_row('333', 'Mystery', 'Stuff')]                                                  # no label: dropped
    path = tmp_path / 'snap.parquet'
    pd.DataFrame(rows).to_parquet(path)
    df = label_snapshot(path, GOLDEN).set_index('barcode')
    assert sorted(df.index) == ['111', '222']
    assert df.loc['111', 'expected_diet'] == 'non-vegetarian' and df.loc['222', 'expected_diet'] == 'vegan'
    assert df.loc['111', 'last_modified'] == pd.Timestamp('2025-01-01')
    assert df.loc['111', 'scans'] == 3 and isinstance(df.loc['111', 'allergens'], list)
