"""Shared Evidently code: column roles, Dataset building, and reading drift results back out.

Column groups (all built in src/prepare.py):
    EVIDENCE    what the rules read, as numbers: if these move, the rules see different inputs
    METADATA    facts about the OFF record (completeness, scans). Context only: both rise when a
                product is edited, and the batches are split by edit date, so their drift is partly
                built in. Shown in the report, left out of the gate.
    LABELS      expected_diet (target) and label_source: the mix of products
    OUTPUTS     predicted_diet and the rule that fired: what Pantry Path would serve

Evidently picks the drift test per column: for more than 1,000 rows it uses distances
(Wasserstein for numbers, Jensen-Shannon for categories, threshold 0.1: drift = how far apart,
not just "statistically different"); for smaller batches it uses p-value tests (K-S, chi-square).
"""
from evidently import DataDefinition, Dataset, MulticlassClassification, Report
from evidently.metrics import DriftedColumnsCount, ValueDrift

EVIDENCE = ['ingredients_chars', 'ingredients_count', 'n_allergens', 'n_traces', 'has_allergen_tags']
METADATA = ['completeness', 'scans']
LABELS = ['expected_diet', 'label_source']
OUTPUTS = ['predicted_diet', 'rule']
NUMERICAL = ['ingredients_chars', 'ingredients_count', 'n_allergens', 'n_traces', 'completeness', 'scans']
TARGET, PREDICTION = 'expected_diet', 'predicted_diet'
MONITORED = EVIDENCE + METADATA + LABELS + OUTPUTS


def dataset(df):
    """Evidently Dataset over the monitored columns this frame has (a label-free batch has no LABELS)."""
    cols = [c for c in MONITORED if c in df.columns]
    has_target = TARGET in cols and PREDICTION in cols
    definition = DataDefinition(
        numerical_columns=[c for c in cols if c in NUMERICAL],
        categorical_columns=[c for c in cols if c not in NUMERICAL],
        classification=[MulticlassClassification(target=TARGET, prediction_labels=PREDICTION)] if has_target else None,
    )
    return Dataset.from_pandas(df[cols].reset_index(drop=True), data_definition=definition)


def column_drift(snapshot):
    """{column: {score, method, threshold, drifted}} from the ValueDrift tests in a snapshot run with tests."""
    out = {}
    for test in snapshot.dict()['tests']:
        params = test['metric_config']['params']
        if params['type'].endswith('ValueDrift'):
            out[params['column']] = {'method': params['method'], 'threshold': params['threshold'],
                                     'drifted': test['status'] == 'FAIL'}
    for metric in snapshot.dict()['metrics']:
        column = metric['config'].get('column')
        if metric['config']['type'].endswith('ValueDrift') and column in out:
            out[column]['score'] = round(float(metric['value']), 4)
    return out


def drift(current, reference, columns):
    """Run Evidently's drift tests on `columns`. Returns (snapshot, per-column results, share drifted)."""
    report = Report([DriftedColumnsCount(columns=columns)] + [ValueDrift(column=c) for c in columns],
                    include_tests=True)
    snapshot = report.run(dataset(current), dataset(reference))
    per_column = column_drift(snapshot)
    return snapshot, per_column, sum(r['drifted'] for r in per_column.values()) / len(columns)
