"""The gate on synthetic batches: it must pass when nothing changed and catch each kind of change.

1,500 rows per batch, so Evidently uses the same distance tests as on the real batches (> 1,000 rows).
"""
import numpy as np
import pandas as pd
import pytest

from src.gate import run_gate

DIET_RULE = {'vegan': 'vegan-clean', 'vegetarian': 'animal-product', 'non-vegetarian': 'meat-word'}
DIET_SOURCE = {'vegan': 'label en:vegan', 'vegetarian': 'category en:milks', 'non-vegetarian': 'category en:meats'}


def batch(seed, n=1500, mix=(0.3, 0.2, 0.5), allergen_rate=0.4, mean_items=8):
    rng = np.random.default_rng(seed)
    diet = rng.choice(['vegan', 'vegetarian', 'non-vegetarian'], size=n, p=mix)
    items = rng.poisson(mean_items, n) + 1
    n_allergens = rng.binomial(3, allergen_rate, n)
    return pd.DataFrame({
        'split': 'test',
        'ingredients_count': items,
        'ingredients_chars': items * 12 + rng.integers(0, 20, n),
        'n_allergens': n_allergens,
        'n_traces': rng.binomial(2, 0.2, n),
        'has_allergen_tags': np.where(n_allergens > 0, 'yes', 'no'),
        'completeness': rng.uniform(0.3, 0.9, n),
        'scans': rng.poisson(1, n),
        'expected_diet': diet,
        'label_source': [DIET_SOURCE[d] for d in diet],
        'predicted_diet': diet,              # perfect rules unless a test breaks them
        'rule': [DIET_RULE[d] for d in diet],
    })


@pytest.fixture(scope='module')
def reference():
    return batch(seed=1)


def statuses(result):
    return {c['check']: c['status'] for c in result['checks']}


def test_same_distribution_passes_with_no_warnings(reference):
    result = run_gate(reference, batch(seed=2))
    assert result['result'] == 'PASS' and result['warnings'] == []


def test_evidence_drift_warns_but_passes_by_default(reference):
    # newer products: longer ingredient lists, allergen tags filled in less often
    current = batch(seed=3, allergen_rate=0.1, mean_items=14)
    result = run_gate(reference, current)
    assert statuses(result)['evidence_drift'] == 'fail'
    assert result['result'] == 'PASS' and 'evidence_drift' in result['warnings']


def test_fail_on_drift_turns_the_warning_into_a_failure(reference):
    result = run_gate(reference, batch(seed=3, allergen_rate=0.1, mean_items=14), fail_on_drift=True)
    assert result['result'] == 'FAIL' and 'evidence_drift' in result['failed']


def test_meat_served_as_vegetarian_blocks(reference):
    current = batch(seed=4)
    meat = current.index[current['expected_diet'] == 'non-vegetarian']
    flipped = meat[: int(len(meat) * 0.05)]            # 5% of meat called vegetarian; reference has 0%
    current.loc[flipped, 'predicted_diet'] = 'vegetarian'
    result = run_gate(reference, current)
    assert result['result'] == 'FAIL' and 'false_safe_vegetarian' in result['failed']
    assert statuses(result)['evidence_drift'] == 'pass'  # inputs look the same: only labels catch this


def test_small_change_inside_tolerance_passes(reference):
    current = batch(seed=5)
    meat = current.index[current['expected_diet'] == 'non-vegetarian']
    current.loc[meat[:3], 'predicted_diet'] = 'vegan'  # ~0.4% of meat, under the 1-point tolerance
    assert run_gate(reference, current)['result'] == 'PASS'


def test_coverage_drop_blocks(reference):
    current = batch(seed=6)
    current.loc[current.index[:100], 'predicted_diet'] = 'unknown'  # 6.7% withheld
    result = run_gate(reference, current)
    assert 'coverage' in result['failed']


def test_label_mix_shift_alone_moves_predictions_not_safety(reference):
    # like the real 2025-26 batch: far more vegan products, rules just as good
    result = run_gate(reference, batch(seed=7, mix=(0.6, 0.1, 0.3)))
    s = statuses(result)
    assert s['prediction_drift'] == 'fail' and s['false_safe_vegetarian'] == 'pass'
    assert result['result'] == 'PASS'


def test_batch_without_labels_skips_safety(reference):
    current = batch(seed=8).drop(columns=['expected_diet', 'label_source'])
    result = run_gate(reference, current)
    assert statuses(result)['safety'] == 'skipped' and result['result'] == 'PASS'
