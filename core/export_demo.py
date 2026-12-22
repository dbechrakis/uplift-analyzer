from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np

from core.adjusted import regression_adjusted_effect
from core.balance import covariate_balance
from core.cace import adjusted_complier_effect, complier_effect
from core.data import DATASET_ROWS, FEATURES, default_seed, load_criteo_sample
from core.learners import compare_uplift_learners
from core.metrics import average_treatment_effect, relative_uplift
from core.segments import uplift_by_segment
from core.srm import sample_ratio_check
from core.uplift_model import (
    qini_analysis,
    qini_arrays,
    selection_curve,
    split_holdout,
    t_learner_scores,
)

OUTCOMES = ("conversion", "visit")


def every_thousandth(qini: np.ndarray) -> list[float]:
    """Curve at 0, 0.1%, ..., 100% of the users. 201 points move the profit by up to 1,000."""
    at = np.linspace(0, len(qini) - 1, 1001).round().astype(int)
    return [round(float(v), 2) for v in qini[at]]


def build_demo_data(
    sample_size: int,
    seed: int,
    validation_path: Path,
    qini_bootstrap: int = 200,
    learner_bootstrap: int = 100,
    max_iter: int = 100,
) -> dict:
    df = load_criteo_sample(sample_size, seed)
    started = time.time()
    validation = json.loads(validation_path.read_text()) if validation_path.exists() else None
    out: dict = {
        "generated": date.today().isoformat(),
        "data_source": "criteo",
        "sample_size": sample_size,
        "seed": seed,
        "full_rows": DATASET_ROWS,
        "sample_ratio": sample_ratio_check(df).to_dict(),
        "balance": covariate_balance(df).to_dict(),
        "outcomes": {},
    }
    if validation:
        full = validation["full_data"]
        out["full_data"] = {
            "unadjusted": {o: full["unadjusted"][o] for o in OUTCOMES},
            "adjusted": full["adjusted"],
            "propensity": full.get("propensity", {}),
            "cace": full["cace"],
            "cace_adjusted": full.get("cace_adjusted", {}),
            "max_abs_smd": full["max_abs_smd"],
        }
        out["sampling_validation"] = validation["sampling"]
        out["code_simulations"] = validation["code_simulations"]
    for outcome in OUTCOMES:
        train, test = split_holdout(df, outcome, 0.3, 42)
        _, chosen_on = selection_curve(train, outcome, FEATURES, 42, max_iter)
        _, paid_on = qini_arrays(
            test[outcome].to_numpy(),
            test["treatment"].to_numpy(),
            t_learner_scores(train, test, outcome, FEATURES, 42, max_iter),
        )
        qini = qini_analysis(
            df,
            outcome=outcome,
            n_bootstrap=qini_bootstrap,
            n_curve_points=201,
            max_iter=max_iter,
        ).to_dict()
        out["outcomes"][outcome] = {
            "control_rate": float(df.loc[df["treatment"] == 0, outcome].mean()),
            "ate": average_treatment_effect(df, outcome).to_dict(),
            "adjusted": regression_adjusted_effect(df, outcome).to_dict(),
            "relative": relative_uplift(df, outcome).to_dict(),
            "cace": complier_effect(df, outcome).to_dict(),
            "cace_adjusted": adjusted_complier_effect(df, outcome).to_dict(),
            "segments": {
                f: uplift_by_segment(df, f, n_bins=5, outcome=outcome).to_dict() for f in FEATURES
            },
            "qini": qini,
            "policy_scale": {
                "n_test": len(test),
                "treated_share_test": float(test["treatment"].mean()),
                "n_treated_train": int(train["treatment"].sum()),
                "choose_qini": every_thousandth(chosen_on),
                "pay_qini": every_thousandth(paid_on),
            },
            "learners": compare_uplift_learners(
                df, outcome, n_bootstrap=learner_bootstrap, max_iter=max_iter
            ).to_dict(),
        }
    out["runtime_seconds"] = round(time.time() - started)
    return out


def peeking_data(sequential_path: Path) -> dict:
    record = json.loads(sequential_path.read_text())
    rows = [r for r in record["rows"] if r["outcome"] == "visit" and r["adjustment"] == "none"]
    rules = ["fixed", "peek", "bonferroni", "pocock", "obf", "msprt"]
    looks = record["look_counts"]

    def table(lift: float) -> dict:
        return {
            rule: {
                str(k): next(
                    r["rejection_rate"]
                    for r in rows
                    if r["rule"] == rule and r["n_looks"] == k and r["injected_lift"] == lift
                )
                for k in looks
            }
            for rule in rules
        }

    return {
        "data_source": "criteo",
        "n_arm": record["n_arm"],
        "replications": record["null_replications"],
        "looks": looks,
        "rules": rules,
        "false_positive": table(0.0),
        "power_at_5_percent_lift": table(0.05),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export aggregate results for the static demo")
    parser.add_argument("--output", default="demo/data.json")
    parser.add_argument("--sample-size", type=int, default=500_000)
    parser.add_argument("--validation", default="outputs/validation.json")
    parser.add_argument("--sequential", default="outputs/sequential.json")
    parser.add_argument("--peeking-only", action="store_true")
    args = parser.parse_args()
    if args.peeking_only:
        target = Path(args.output)
        data = json.loads(target.read_text())
        data["peeking"] = peeking_data(Path(args.sequential))
        target.write_text(json.dumps(data, separators=(",", ":")))
        print(f"added peeking to {args.output}")
        return
    data = build_demo_data(args.sample_size, default_seed(), Path(args.validation))
    if Path(args.sequential).exists():
        data["peeking"] = peeking_data(Path(args.sequential))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {args.output} ({Path(args.output).stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
