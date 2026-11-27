"""Verification tests for baselines, Derot_Phase_K, Kalman/regime floors, and Jakes J0 ACF."""

import math
import numpy as np
from scipy.special import j0

from src.baselines import (
    ALL_BASELINES,
    PER_USER_BASELINES,
    SCALABLE_BASELINES,
    _phase_extrapolate_window,
    compute_mse_metrics,
    evaluate_all_baselines_for_seed,
    fit_derot_phase_k,
    oracle_ar1_bound,
    predict_derot_phase_k,
    regime_floor_bound,
    steady_state_kalman_ar1_bound,
)
from src.physics import ChannelConfig, build_paired_seed_dataset, generate_channel


def test_baseline_registry_and_permutation_equivariance() -> None:
    assert len(SCALABLE_BASELINES) == 13
    assert len(PER_USER_BASELINES) == 1
    assert len(ALL_BASELINES) == 14

    res = evaluate_all_baselines_for_seed(
        s=0, cfg=ChannelConfig(mode="ar1", rho=0.9), k_lags=1
    )
    assert set(res.keys()) == set(ALL_BASELINES)

    for name in SCALABLE_BASELINES:
        val_norm = res[name]["val"]["norm_mse"]
        same_norm = res[name]["same"]["norm_mse"]
        shuf_norm = res[name]["shuffled"]["norm_mse"]
        new_norm = res[name]["new"]["norm_mse"]
        assert val_norm > 0.0 and math.isfinite(val_norm)
        assert math.isclose(same_norm, shuf_norm, rel_tol=1e-11, abs_tol=1e-12), (
            f"{name} broke permutation equivariance: {same_norm} vs {shuf_norm}"
        )
        assert new_norm > 0.0 and math.isfinite(new_norm)

    assert res["LS_PerUser_K"]["val"]["norm_mse"] > 0.0
    assert res["LS_PerUser_K"]["same"]["norm_mse"] > 0.0
    assert res["LS_PerUser_K"]["shuffled"] is None
    assert res["LS_PerUser_K"]["new"] is None


def test_derot_phase_k_pure_rotation_and_ar1() -> None:
    """
    1) On a noise-free pure rotation, Derot_Phase_K must predict with NMSE < 1e-10.
    2) On AR(1) rho=0.9 with no Doppler (K=1 and K=4), it must run cleanly without crashing.
    """
    rng = np.random.default_rng(2026)
    n_tr, n_te, k_lags, u_users = 30, 20, 4, 45

    def _make_pure_rot(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
        amps = rng.uniform(0.25, 0.75, size=(n_samples, 1, u_users))
        phi0 = rng.uniform(-math.pi, math.pi, size=(n_samples, 1, u_users))
        omega = rng.uniform(-0.35, 0.35, size=(n_samples, 1, u_users))
        t_steps = np.arange(k_lags + 1, dtype=np.float64)[None, :, None]
        z_seq = amps * np.exp(1j * (phi0 + omega * t_steps))

        x = np.zeros((n_samples, k_lags, u_users, 2), dtype=np.float32)
        x[..., 0] = z_seq[:, :k_lags, :].real.astype(np.float32)
        x[..., 1] = z_seq[:, :k_lags, :].imag.astype(np.float32)

        y = np.zeros((n_samples, u_users, 2), dtype=np.float32)
        y[..., 0] = z_seq[:, k_lags, :].real.astype(np.float32)
        y[..., 1] = z_seq[:, k_lags, :].imag.astype(np.float32)
        return x, y

    x_tr, y_tr = _make_pure_rot(n_tr)
    x_te, y_te = _make_pure_rot(n_te)
    a, b = fit_derot_phase_k(x_tr, y_tr)
    assert math.isclose(a + b, 1.0, rel_tol=1e-6)

    pred_te = predict_derot_phase_k(x_te, a, b)
    nmse_rot = compute_mse_metrics(pred_te, y_te)["norm_mse"]
    assert nmse_rot < 1e-10, f"Derot_Phase_K pure-rotation NMSE too high: {nmse_rot:.3e}"

    # AR(1) rho=0.9 without Doppler (K=1 and K=4) must not crash and must produce low finite NMSE
    for k_test in (1, 4):
        res_ar1 = evaluate_all_baselines_for_seed(
            s=0, cfg=ChannelConfig(mode="ar1", rho=0.9), k_lags=k_test
        )
        dp_nmse = res_ar1["Derot_Phase_K"]["new"]["norm_mse"]
        assert math.isfinite(dp_nmse) and 0.0 < dp_nmse < 0.25


def test_stationary_ar1_physics_consistency() -> None:
    oracle_0 = oracle_ar1_bound(0.0)
    assert oracle_0["label"] == "oracle (LoS known), not a method"
    assert math.isclose(oracle_0["norm_mse"], 1.0)

    oracle_b4 = oracle_ar1_bound(0.5, mode="rand_los")
    assert oracle_b4["label"] == "oracle (LoS known), not a method"
    assert math.isclose(oracle_b4["norm_mse"], 0.5)

    res_0 = evaluate_all_baselines_for_seed(
        s=0, cfg=ChannelConfig(mode="ar1", rho=0.0), k_lags=1
    )
    copy_0 = res_0["Copy_Prev"]["new"]["norm_mse"]
    proj_0 = res_0["Proj_LoS"]["new"]["norm_mse"]
    sw32_0 = res_0["Slide_W32"]["new"]["norm_mse"]
    assert 1.80 < copy_0 < 2.20
    assert proj_0 < copy_0 - 0.30
    assert sw32_0 < 1.15

    res_0_k32 = evaluate_all_baselines_for_seed(
        s=0, cfg=ChannelConfig(mode="ar1", rho=0.0), k_lags=32
    )
    assert res_0_k32["Proj_LoS"]["new"]["norm_mse"] < 1.15

    res_9 = evaluate_all_baselines_for_seed(
        s=0, cfg=ChannelConfig(mode="ar1", rho=0.9), k_lags=1
    )
    assert res_9["Copy_Prev"]["new"]["norm_mse"] < 0.13
    assert res_9["CF_LS_Kproj"]["new"]["norm_mse"] < 0.13
    assert res_9["CF_LS_Kproj_EstR"]["new"]["norm_mse"] < 0.13


def test_kalman_and_regime_floors() -> None:
    k_inf = steady_state_kalman_ar1_bound(0.9, float("inf"))
    assert k_inf["label"] == "Kalman bound (assumes unlimited history)"
    assert math.isclose(k_inf["norm_mse"], 0.10, rel_tol=1e-12)

    k_0db = steady_state_kalman_ar1_bound(0.9, 0.0)
    p = k_0db["norm_mse"]
    r = 1.0
    rhs = 0.9 * (p - (p * p) / (p + r)) + 0.1
    assert math.isclose(p, rhs, rel_tol=1e-12)
    assert math.isclose(p, math.sqrt(0.1), rel_tol=1e-12)

    dop_floor = regime_floor_bound("doppler", rho=0.9)
    assert dop_floor["label"] == "floor (not a method)"
    assert math.isclose(dop_floor["norm_mse"], 0.10, rel_tol=1e-12)

    jak_floor = regime_floor_bound("jakes")
    assert jak_floor["label"] == "floor (not a method)"
    assert math.isclose(jak_floor["norm_mse"], 0.0, abs_tol=1e-12)


def test_phase_extrap_pure_rotation() -> None:
    rng = np.random.default_rng(123)
    n_samples, w_len, u_users = 12, 8, 45
    amps = rng.uniform(0.2, 0.8, size=(n_samples, 1, u_users))
    phi0 = rng.uniform(-math.pi, math.pi, size=(n_samples, 1, u_users))
    omega = rng.uniform(-0.4, 0.4, size=(n_samples, 1, u_users))

    t_steps = np.arange(w_len + 1, dtype=np.float64)[None, :, None]
    z_seq = amps * np.exp(1j * (phi0 + omega * t_steps))

    win = np.zeros((n_samples, w_len, u_users, 2), dtype=np.float32)
    win[..., 0] = z_seq[:, :w_len, :].real.astype(np.float32)
    win[..., 1] = z_seq[:, :w_len, :].imag.astype(np.float32)

    target = np.zeros((n_samples, u_users, 2), dtype=np.float32)
    target[..., 0] = z_seq[:, w_len, :].real.astype(np.float32)
    target[..., 1] = z_seq[:, w_len, :].imag.astype(np.float32)

    pred = _phase_extrapolate_window(win)
    max_err = float(np.max(np.abs(pred - target)))
    assert max_err < 1e-6, f"Pure rotation extrapolation error too large: {max_err}"


def test_jakes_autocorrelation_vs_bessel_j0() -> None:
    fd_hz = 0.1
    cfg = ChannelConfig(mode="jakes", fd_jakes=fd_hz, u_users=2500, d_frames=1200)
    _, g_clean, meta = generate_channel(seed=99, cfg=cfg)

    los = meta["los_amp_u"][None, :] * np.exp(1j * meta["phi_u"][None, :])
    nlos = (g_clean[..., 0].astype(np.float64) + 1j * g_clean[..., 1].astype(np.float64)) - los
    power = float(np.mean(np.abs(nlos) ** 2))

    for tau in (0, 1, 2, 3, 4):
        emp_acf = float(np.real(np.mean(nlos[tau:] * np.conj(nlos[: len(nlos) - tau]))) / power)
        theo_acf = float(j0(2.0 * math.pi * fd_hz * tau))
        assert abs(emp_acf - theo_acf) < 0.03, (
            f"Jakes ACF mismatch at lag {tau}: empirical={emp_acf:.4f}, J0={theo_acf:.4f}"
        )


def test_doppler_phase_extrapolation_advantage() -> None:
    res_dop = evaluate_all_baselines_for_seed(
        s=0, cfg=ChannelConfig(mode="doppler", fd_max=0.05), k_lags=4
    )
    pe8 = res_dop["Phase_Extrap_K8"]["new"]["norm_mse"]
    sw32 = res_dop["Slide_W32"]["new"]["norm_mse"]
    assert pe8 < sw32, f"Expected Phase_Extrap_K8 ({pe8:.4f}) < Slide_W32 ({sw32:.4f})"


def test_k_lag_window_alignment() -> None:
    ds = build_paired_seed_dataset(s=1, cfg=ChannelConfig(mode="ar1", rho=0.5), k_lags=8)
    assert ds["X_test"].shape == (99, 8, 45, 2)
    res_k8 = evaluate_all_baselines_for_seed(
        s=1, cfg=ChannelConfig(mode="ar1", rho=0.5), k_lags=8
    )
    assert res_k8["CF_Shared_LS"]["new"]["norm_mse"] > 0.0
    assert res_k8["LS_PerUser_K"]["same"]["norm_mse"] > 0.0


if __name__ == "__main__":
    test_baseline_registry_and_permutation_equivariance()
    test_derot_phase_k_pure_rotation_and_ar1()
    test_stationary_ar1_physics_consistency()
    test_kalman_and_regime_floors()
    test_phase_extrap_pure_rotation()
    test_jakes_autocorrelation_vs_bessel_j0()
    test_doppler_phase_extrapolation_advantage()
    test_k_lag_window_alignment()
    print("ALL BASELINE, DEROT_PHASE_K, KALMAN & JAKES J0 TESTS PASSED SUCCESSFULLY.")