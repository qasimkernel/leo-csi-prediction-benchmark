"""Per-section deterministic regression tests (seed s=0) across Main and B2..B8."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict

from src.baselines import (
    evaluate_all_baselines_for_seed,
    regime_floor_bound,
    steady_state_kalman_ar1_bound,
)
from src.models import evaluate_neural_model_across_seeds, run_section_b8_target_offset
from src.physics import ChannelConfig, build_paired_seed_dataset

REFS_PATH = Path(__file__).parent / "regression_refs.json"


def compute_current_section_values() -> Dict[str, float]:
    """Compute deterministic seed s=0 reference metrics for all 8 sections (Main..B8)."""
    res_main = evaluate_all_baselines_for_seed(0, ChannelConfig(mode="ar1", rho=0.9), k_lags=1)
    res_b2 = evaluate_all_baselines_for_seed(0, ChannelConfig(mode="ar1", rho=0.25), k_lags=1)

    ds_b3 = [build_paired_seed_dataset(0, ChannelConfig(mode="ar1", rho=0.9), k_lags=1)]
    nn_b3 = evaluate_neural_model_across_seeds("Shared_Lin", ds_b3, steps=200)

    res_b4 = evaluate_all_baselines_for_seed(0, ChannelConfig(mode="rand_los", rho=0.5), k_lags=1)
    res_b5 = evaluate_all_baselines_for_seed(0, ChannelConfig(mode="ar1", rho=0.5), k_lags=4)
    res_b6 = evaluate_all_baselines_for_seed(
        0, ChannelConfig(mode="ar1", rho=0.9, snr_db=0.0), k_lags=4
    )
    res_b7 = evaluate_all_baselines_for_seed(
        0, ChannelConfig(mode="doppler", rho=0.9, fd_max=0.05), k_lags=4
    )
    res_b8 = run_section_b8_target_offset(n_seeds=1, steps=50)

    return {
        "Main_CF_LS_Kproj_EstR_new": float(res_main["CF_LS_Kproj_EstR"]["new"]["norm_mse"]),
        "B2_CF_LS_Kproj_EstR_new": float(res_b2["CF_LS_Kproj_EstR"]["new"]["norm_mse"]),
        "B3_Shared_Lin_new": float(nn_b3["per_seed"][0]["new"]["norm_mse"]),
        "B4_CF_LS_Kproj_EstR_new": float(res_b4["CF_LS_Kproj_EstR"]["new"]["norm_mse"]),
        "B5_CF_LS_Kproj_EstR_new": float(res_b5["CF_LS_Kproj_EstR"]["new"]["norm_mse"]),
        "B6_CF_LS_Kproj_EstR_new": float(res_b6["CF_LS_Kproj_EstR"]["new"]["norm_mse"]),
        "B7_CF_LS_Kproj_EstR_new": float(res_b7["CF_LS_Kproj_EstR"]["new"]["norm_mse"]),
        "B7_Derot_Phase_K_new": float(res_b7["Derot_Phase_K"]["new"]["norm_mse"]),
        "B8_offset0_Copy_Prev_new": float(
            res_b8["offset_0"]["Copy_Prev_per_seed_norm_mse"]["new"][0]
        ),
    }


def record_references() -> None:
    old_refs: Dict[str, float] = (
        json.loads(REFS_PATH.read_text(encoding="utf-8")) if REFS_PATH.exists() else {}
    )
    vals = compute_current_section_values()
    REFS_PATH.write_text(json.dumps(vals, indent=2) + "\n", encoding="utf-8")

    print("=== regression_refs.json DIFF (Old -> New) ===")
    all_keys = list(dict.fromkeys(list(old_refs.keys()) + list(vals.keys())))
    for k in all_keys:
        o_v = old_refs.get(k)
        n_v = vals.get(k)
        status = "UNCHANGED" if (o_v is not None and n_v is not None and math.isclose(o_v, n_v, rel_tol=1e-12)) else "ADDED/CHANGED"
        print(f"  {k:<28}: {o_v} -> {n_v} [{status}]")


def test_per_section_single_seed_regression() -> None:
    if not REFS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {REFS_PATH}. Run `python -m tests.test_regression --record` once first."
        )

    expected: Dict[str, float] = json.loads(REFS_PATH.read_text(encoding="utf-8"))
    actual = compute_current_section_values()

    k0 = steady_state_kalman_ar1_bound(0.9, 0.0)
    assert math.isclose(k0["norm_mse"], 0.31622777, rel_tol=1e-6)
    assert math.isclose(regime_floor_bound("doppler", 0.9)["norm_mse"], 0.10, rel_tol=1e-6)
    assert math.isclose(regime_floor_bound("jakes")["norm_mse"], 0.0, abs_tol=1e-9)

    for key, exp_val in expected.items():
        act_val = actual[key]
        assert math.isclose(act_val, exp_val, rel_tol=1e-5, abs_tol=1e-9), (
            f"Regression mismatch for {key}: expected {exp_val:.8f}, got {act_val:.8f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true", help="Record reference values to JSON")
    args = parser.parse_args()
    if args.record:
        record_references()
    else:
        test_per_section_single_seed_regression()
        print("ALL 8 PER-SECTION REGRESSION TESTS PASSED SUCCESSFULLY.")