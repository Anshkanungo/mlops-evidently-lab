"""Drift gate: should Pantry Path keep serving the champion rules on this batch of products?

Two kinds of check:
    warn   drift (Evidently): the inputs or the verdicts look different from the reference batch.
           Drift is a reason to look, not proof the rules got worse, so by default it doesn't fail
           the gate. Pass --fail-on-drift when the batch has no labels and drift is the only signal.
    block  safety (needs labels): the error that hurts users got worse. Measured on the `test` split
           when the batch has one (rules v3 was tuned on dev).
               false_safe_vegetarian  meat/fish called vegan or vegetarian   <= reference + tolerance
               false_safe_vegan       non-vegan called vegan                 <= reference + tolerance
               coverage               share with a verdict (not 'unknown')   >= reference - tolerance

Exit code 0 = pass, 1 = fail. Writes reports/gate.json.

Usage:
    python -m src.gate                                   # data/current.parquet vs data/reference.parquet
    python -m src.gate --current other.parquet --fail-on-drift
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.monitor import EVIDENCE, PREDICTION, TARGET, drift
from src.predict import metrics

ROOT = Path(__file__).resolve().parent.parent
DRIFT_SHARE = 0.5   # Evidently's default: the batch drifted if half or more of the columns did
TOLERANCE = 0.01    # 1 percentage point; well above the noise between v3's dev and test scores


def labelled_rows(df):
    """Test-split rows if the batch has a split, else all rows."""
    if 'split' in df.columns and (df['split'] == 'test').any():
        return df[df['split'] == 'test']
    return df


def check(name, kind, passed, value, limit, detail):
    return {'check': name, 'kind': kind, 'status': 'pass' if passed else 'fail',
            'value': round(value, 4), 'limit': round(limit, 4), 'detail': detail}


def run_gate(reference, current, tolerance=TOLERANCE, fail_on_drift=False):
    checks = []

    _, evidence, share = drift(current, reference, EVIDENCE)
    drifted = [c for c, r in evidence.items() if r['drifted']]
    checks.append(check('evidence_drift', 'warn', share < DRIFT_SHARE, share, DRIFT_SHARE,
                        f'{len(drifted)}/{len(EVIDENCE)} evidence columns drifted: {", ".join(drifted) or "none"}'))

    _, outputs, _ = drift(current, reference, [PREDICTION])
    out = outputs[PREDICTION]
    checks.append(check('prediction_drift', 'warn', not out['drifted'], out['score'], out['threshold'],
                        f'predicted_diet mix, {out["method"]}'))

    if TARGET in current.columns:
        ref, cur = labelled_rows(reference), labelled_rows(current)
        ref_m, cur_m = metrics(ref[TARGET], ref[PREDICTION]), metrics(cur[TARGET], cur[PREDICTION])
        for key in ('false_safe_vegetarian', 'false_safe_vegan'):
            limit = ref_m[key] + tolerance
            checks.append(check(key, 'block', cur_m[key] <= limit, cur_m[key], limit,
                                f'reference {ref_m[key]:.2%} on {ref_m["n"]} rows, current on {cur_m["n"]} rows'))
        limit = ref_m['coverage'] - tolerance
        checks.append(check('coverage', 'block', cur_m['coverage'] >= limit, cur_m['coverage'], limit,
                            f'reference {ref_m["coverage"]:.2%}'))
    else:
        checks.append({'check': 'safety', 'kind': 'block', 'status': 'skipped',
                       'detail': 'batch has no expected_diet labels; only drift can be checked'})

    failing_kinds = {'block', 'warn'} if fail_on_drift else {'block'}
    failed = [c['check'] for c in checks if c['status'] == 'fail' and c['kind'] in failing_kinds]
    warned = [c['check'] for c in checks if c['status'] == 'fail' and c['kind'] not in failing_kinds]
    return {'result': 'FAIL' if failed else 'PASS', 'failed': failed, 'warnings': warned,
            'fail_on_drift': fail_on_drift, 'tolerance': tolerance, 'checks': checks}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--reference', type=Path, default=ROOT / 'data' / 'reference.parquet')
    ap.add_argument('--current', type=Path, default=ROOT / 'data' / 'current.parquet')
    ap.add_argument('--tolerance', type=float, default=TOLERANCE)
    ap.add_argument('--fail-on-drift', action='store_true')
    ap.add_argument('--out', type=Path, default=ROOT / 'reports' / 'gate.json')
    args = ap.parse_args()

    result = run_gate(pd.read_parquet(args.reference), pd.read_parquet(args.current),
                      args.tolerance, args.fail_on_drift)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    for c in result['checks']:
        label = 'WARN' if c['check'] in result['warnings'] else c['status'].upper()
        print(f"[{label:7}] {c['kind']:5} {c['check']:22} {c.get('detail', '')}")
    print(f"Gate: {result['result']}" + (f" (warnings: {', '.join(result['warnings'])})" if result['warnings'] else ''))
    sys.exit(1 if result['result'] == 'FAIL' else 0)


if __name__ == '__main__':
    main()
