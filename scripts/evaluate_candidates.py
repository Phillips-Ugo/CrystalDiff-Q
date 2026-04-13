"""
Evaluate generation results from candidates_metadata.json.
Reports: sign match %, MAE vs target, mean |error|, count, optional band_gap stats.
Usage: python scripts/evaluate_candidates.py results/test_post_training
       python scripts/evaluate_candidates.py results/test_post_training --json
"""

import argparse
import json
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def load_metadata(path: Path) -> list:
    p = path if path.suffix == ".json" else path / "candidates_metadata.json"
    if not p.exists():
        raise FileNotFoundError(f"Not found: {p}")
    with open(p) as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


def evaluate(records: list, target_property: str = "formation_energy") -> dict:
    if not records:
        return {"n": 0, "sign_match_pct": 0.0, "mae": 0.0, "mean_error": 0.0}

    target_key = "target_value"
    pred_key = "predictions"
    err_key = "error"

    targets = []
    preds = []
    errors = []
    sign_match = 0
    for r in records:
        t = r.get(target_key)
        pred = r.get(pred_key, {}).get(target_property)
        err = r.get(err_key)
        if t is None or pred is None:
            continue
        targets.append(float(t))
        preds.append(float(pred))
        if err is not None:
            errors.append(abs(float(err)))
        # Sign match: same sign (both < 0 or both >= 0)
        if (t < 0) == (pred < 0):
            sign_match += 1

    n = len(targets)
    if n == 0:
        return {"n": 0, "sign_match_pct": 0.0, "mae": 0.0, "mean_error": 0.0}

    mae = sum(abs(t - p) for t, p in zip(targets, preds)) / n
    mean_err = sum(errors) / len(errors) if errors else mae
    sign_pct = 100.0 * sign_match / n

    return {
        "n": n,
        "sign_match_pct": round(sign_pct, 2),
        "sign_match_count": sign_match,
        "mae": round(mae, 6),
        "mean_error": round(mean_err, 6),
        "min_pred": round(min(preds), 4),
        "max_pred": round(max(preds), 4),
        "target_min": round(min(targets), 4),
        "target_max": round(max(targets), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate candidates_metadata.json")
    parser.add_argument("path", type=str, help="Directory containing candidates_metadata.json or path to JSON")
    parser.add_argument("--property", type=str, default="formation_energy")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON only")
    args = parser.parse_args()

    path = Path(args.path)
    if not path.exists():
        print(f"Error: path not found: {path}", file=sys.stderr)
        sys.exit(1)

    try:
        records = load_metadata(path)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)

    metrics = evaluate(records, target_property=args.property)

    if args.json:
        print(json.dumps(metrics))
        return

    print(f"Results: {path}")
    print(f"  Candidates:     {metrics['n']}")
    print(f"  Sign match:     {metrics['sign_match_count']}/{metrics['n']} ({metrics['sign_match_pct']}%)")
    print(f"  MAE vs target:  {metrics['mae']}")
    print(f"  Mean |error|:   {metrics['mean_error']}")
    print(f"  Pred range:     [{metrics['min_pred']}, {metrics['max_pred']}]")
    print(f"  Target range:   [{metrics['target_min']}, {metrics['target_max']}]")


if __name__ == "__main__":
    main()
