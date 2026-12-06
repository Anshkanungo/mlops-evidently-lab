"""Evidently reports: reference (edited before 2025) vs current (edited 2025-2026).

    reports/drift_report.html     DataDriftPreset + DataSummaryPreset over all monitored columns (the course lab's report)
    reports/quality_report.html   ClassificationPreset on each batch's test rows: did the rules get worse?
    reports/control_report.html   the reference split into two random halves: should show no drift.
                                  If it did, the drift tests would be too jumpy to trust.
    reports/summary.json          the numbers behind all three, plus drift within each diet

Within-diet drift answers "is it the products or just the mix?": if evidence columns stop drifting when
meat is compared only with meat (and vegan with vegan), the batch changed because it holds a different
mix of diets, not because products of the same diet started to look different.

Usage:
    python -m src.reports
"""
import json
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import ClassificationPreset, DataDriftPreset, DataSummaryPreset

from src.gate import labelled_rows
from src.monitor import EVIDENCE, MONITORED, PREDICTION, TARGET, dataset, drift
from src.predict import DIETS, metrics

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / 'reports'
SEED = 0


def random_halves(df, seed=SEED):
    shuffled = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    half = len(shuffled) // 2
    return shuffled.iloc[:half], shuffled.iloc[half:]


def drift_summary(current, reference, columns):
    _, per_column, share = drift(current, reference, columns)
    return {'rows': [len(reference), len(current)], 'share_drifted': round(share, 4),
            'drifted': [c for c, r in per_column.items() if r['drifted']], 'columns': per_column}


def main():
    REPORTS.mkdir(exist_ok=True)
    reference = pd.read_parquet(ROOT / 'data' / 'reference.parquet')
    current = pd.read_parquet(ROOT / 'data' / 'current.parquet')

    Report([DataDriftPreset(columns=MONITORED), DataSummaryPreset()]).run(
        dataset(current), dataset(reference)).save_html(str(REPORTS / 'drift_report.html'))

    ref_test, cur_test = labelled_rows(reference), labelled_rows(current)
    Report([ClassificationPreset()]).run(
        dataset(cur_test), dataset(ref_test)).save_html(str(REPORTS / 'quality_report.html'))

    half_a, half_b = random_halves(reference)
    Report([DataDriftPreset(columns=MONITORED)]).run(
        dataset(half_b), dataset(half_a)).save_html(str(REPORTS / 'control_report.html'))

    summary = {
        'drift': drift_summary(current, reference, MONITORED),
        'control': drift_summary(half_b, half_a, MONITORED),
        'within_diet_evidence_drift': {
            d: drift_summary(current[current[TARGET] == d], reference[reference[TARGET] == d], EVIDENCE)
            for d in DIETS},
        'quality_test_split': {
            'reference': metrics(ref_test[TARGET], ref_test[PREDICTION]),
            'current': metrics(cur_test[TARGET], cur_test[PREDICTION]),
        },
        'diet_mix': {
            'reference': reference[TARGET].value_counts(normalize=True).round(4).to_dict(),
            'current': current[TARGET].value_counts(normalize=True).round(4).to_dict(),
        },
        'rule_mix': {
            'reference': reference['rule'].value_counts(normalize=True).round(4).to_dict(),
            'current': current['rule'].value_counts(normalize=True).round(4).to_dict(),
        },
    }
    (REPORTS / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    print(f"drift:   {summary['drift']['share_drifted']:.0%} of {len(MONITORED)} columns: {summary['drift']['drifted']}")
    print(f"control: {summary['control']['share_drifted']:.0%} of {len(MONITORED)} columns: {summary['control']['drifted']}")
    for d, s in summary['within_diet_evidence_drift'].items():
        print(f"within {d:15} {s['rows']}: {s['share_drifted']:.0%} of evidence columns: {s['drifted']}")
    for name, m in summary['quality_test_split'].items():
        print(f"{name:9} test n={m['n']}: accuracy {m['accuracy']:.2%}, false-safe veg {m['false_safe_vegetarian']:.2%}, "
              f"false-safe vegan {m['false_safe_vegan']:.2%}, false-unsafe {m['false_unsafe']:.2%}")


if __name__ == '__main__':
    main()
