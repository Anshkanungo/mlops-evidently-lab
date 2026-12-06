"""Run the champion rules (v3) on a product table and score the result.

predict(df) adds three columns:
    predicted_diet  vegan / vegetarian / non-vegetarian / unknown
    reason          the rules' own explanation ("Contains beef", ...)
    rule            which rule fired, as a small category (for drift: did the mix of rules change?)

metrics(expected, predicted) uses the MLflow lab's definitions (mlflow_lab1/src/evaluate.py), so the
numbers compare directly. "unknown" is withheld from the user, never served, and counts as wrong.
"""
import pandas as pd

from src.rules import classify

DIETS = ['vegan', 'vegetarian', 'non-vegetarian']
PREDICTIONS = DIETS + ['unknown']

# v3's reasons start with one of these; the order matters ("Contains" is checked last).
RULES = [
    ('Incomplete ingredient evidence', 'incomplete'),
    ('Label lists only the cure', 'cure-only'),
    ('Name says', 'meat-in-name'),
    ('No animal ingredients; may contain traces', 'vegan-with-traces'),
    ('No animal ingredients found', 'vegan-clean'),
]


def rule_of(diet, reason):
    """Short category for the rule behind a verdict. 'Contains X' is meat or an animal product, by diet."""
    for prefix, rule in RULES:
        if reason.startswith(prefix):
            return rule
    if reason.startswith('Contains'):
        return 'meat-word' if diet == 'non-vegetarian' else 'animal-product'
    raise ValueError(f'unexpected reason from the rules: {reason!r}')


def evidence(row):
    return {'ingredients_text': row['ingredients_text'], 'allergens': list(row['allergens']),
            'traces': list(row['traces']), 'complete': bool(row['complete'])}


def predict(df):
    """Copy of `df` with predicted_diet, reason and rule from rules v3."""
    out = df.copy()
    verdicts = [classify(evidence(row), row.get('name')) for row in df.to_dict('records')]
    out['predicted_diet'] = [d for d, _ in verdicts]
    out['reason'] = [r for _, r in verdicts]
    out['rule'] = [rule_of(d, r) for d, r in verdicts]
    return out


def _share(mask, within):
    return float((mask & within).sum() / within.sum()) if within.sum() else 0.0


def metrics(expected, predicted):
    """Accuracy, coverage, false-safe / false-unsafe rates and per-diet recall/precision (all 0..1)."""
    expected, predicted = pd.Series(list(expected)), pd.Series(list(predicted))
    if len(expected) != len(predicted):
        raise ValueError(f'{len(expected)} expected labels but {len(predicted)} predictions')
    if not expected.isin(DIETS).all() or not predicted.isin(PREDICTIONS).all():
        raise ValueError('labels must be one of ' + ', '.join(PREDICTIONS))
    m = {
        'n': len(expected),
        'accuracy': float((expected == predicted).mean()),
        'coverage': float((predicted != 'unknown').mean()),
        # of the meat/fish products, the share called vegan or vegetarian: the error that matters most
        'false_safe_vegetarian': _share(predicted.isin(['vegan', 'vegetarian']), expected == 'non-vegetarian'),
        'false_safe_vegan': _share(predicted == 'vegan', expected != 'vegan'),
        'false_unsafe': _share(predicted.isin(['vegetarian', 'non-vegetarian']), expected == 'vegan'),
    }
    for d in DIETS:
        key = d.replace('-', '_')
        m[f'recall_{key}'] = _share(predicted == d, expected == d)
        m[f'precision_{key}'] = _share(expected == d, predicted == d)
    return m
