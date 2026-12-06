import hashlib
from pathlib import Path

import pandas as pd
import pytest

from src.predict import metrics, predict, rule_of
from src.rules import classify

ROOT = Path(__file__).resolve().parent.parent
CHAMPION_RULES_MD5 = '4533839ce6110adef08dddae05aea3f9'  # `rules_file_md5` tag of pantry-diet-rules v3 (@champion)


def ev(text, allergens=(), traces=(), complete=True):
    return {'ingredients_text': text, 'allergens': list(allergens), 'traces': list(traces), 'complete': complete}


def test_rules_are_the_registry_champion():
    assert hashlib.md5((ROOT / 'src' / 'rules' / 'v3.py').read_bytes()).hexdigest() == CHAMPION_RULES_MD5


@pytest.mark.parametrize('evidence, name, rule', [
    (ev('', complete=False), None, 'incomplete'),
    (ev('Beef, salt'), None, 'meat-word'),
    (ev('Cured with water, salt, sodium nitrite'), None, 'cure-only'),
    (ev('Water, salt, sugar, sodium nitrite'), 'Original Bacon', 'meat-in-name'),
    (ev('Milk, cultures'), None, 'animal-product'),
    (ev('Oats, sugar', traces=['milk']), None, 'vegan-with-traces'),
    (ev('Oats, sugar'), None, 'vegan-clean'),
])
def test_every_v3_outcome_maps_to_a_rule(evidence, name, rule):
    diet, reason = classify(evidence, name)
    assert rule_of(diet, reason) == rule


def test_unknown_reason_is_an_error_not_a_silent_category():
    with pytest.raises(ValueError):
        rule_of('vegan', 'Some new reason')


def test_predict_adds_verdict_columns_and_keeps_rows():
    df = pd.DataFrame([{'name': 'Tuna', 'ingredients_text': 'Tuna, water', 'allergens': [], 'traces': [], 'complete': True},
                       {'name': 'Jam', 'ingredients_text': 'Sugar, fruit', 'allergens': [], 'traces': [], 'complete': True}])
    out = predict(df)
    assert list(out['predicted_diet']) == ['non-vegetarian', 'vegan']
    assert list(out['rule']) == ['meat-word', 'vegan-clean']
    assert len(out) == len(df) and 'predicted_diet' not in df.columns


def test_false_safe_vegetarian_counts_meat_served_as_veg():
    expected = ['non-vegetarian'] * 4 + ['vegan'] * 2
    predicted = ['non-vegetarian', 'non-vegetarian', 'vegetarian', 'vegan', 'vegan', 'non-vegetarian']
    m = metrics(expected, predicted)
    assert m['false_safe_vegetarian'] == 0.5      # 2 of 4 meat products called vegan/vegetarian
    assert m['false_safe_vegan'] == 0.25          # 1 of 4 non-vegan called vegan
    assert m['false_unsafe'] == 0.5               # 1 of 2 vegan hidden
    assert m['coverage'] == 1.0


def test_unknown_lowers_coverage_and_counts_as_wrong():
    m = metrics(['vegan', 'vegan'], ['vegan', 'unknown'])
    assert m['coverage'] == 0.5 and m['accuracy'] == 0.5


def test_metrics_reject_bad_labels():
    with pytest.raises(ValueError):
        metrics(['vegan'], ['pescatarian'])
