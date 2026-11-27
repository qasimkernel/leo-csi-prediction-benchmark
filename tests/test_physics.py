"""Unit and statistical verification tests for src/physics.py."""

import math
import numpy as np

from src.physics import (
    ALPHA_U,
    KAPPA,
    LOS_AMP,
    SIG2,
    D,
    U,
    ChannelConfig,
    build_paired_seed_dataset,
    generate_channel,
)


def test_constants() -> None:
    assert U == 45
    assert D == 660
    assert math.isclose(SIG2, 0.010500, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(LOS_AMP ** 2 + 2.0 * SIG2, ALPHA_U, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(LOS_AMP ** 2 / (2.0 * SIG2), KAPPA, rel_tol=0.0, abs_tol=1e-12)


def test_ar1_moments_and_correlation() -> None:
    cfg = ChannelConfig(mode="ar1", rho=0.9, u_users=400, d_frames=2000)
    g_obs, g_clean, meta = generate_channel(seed=42, cfg=cfg)
    assert g_obs.shape == (2000, 400, 2)
    assert np.array_equal(g_obs, g_clean)

    los = meta["los_amp_u"][None, :] * np.exp(1j * meta["phi_u"][None, :])
    nlos = (g_clean[..., 0] + 1j * g_clean[..., 1]) - los

    emp_var_re = float(np.var(nlos.real))
    emp_var_im = float(np.var(nlos.imag))
    assert abs(emp_var_re - SIG2) / SIG2 < 0.04
    assert abs(emp_var_im - SIG2) / SIG2 < 0.04

    corr_lag1 = float(np.real(np.mean(nlos[1:] * np.conj(nlos[:-1]))) / (2.0 * SIG2))
    assert abs(corr_lag1 - math.sqrt(0.9)) < 0.03


def test_random_los_power_preservation() -> None:
    cfg = ChannelConfig(mode="rand_los", rho=0.5)
    _, _, meta = generate_channel(seed=101, cfg=cfg)
    amps = meta["los_amp_u"]
    assert float(np.min(amps)) > 0.15
    assert float(np.max(amps)) < 0.80
    assert math.isclose(float(np.mean(amps ** 2)), LOS_AMP ** 2, rel_tol=1e-5)


def test_noisy_csi_snr() -> None:
    for snr_db in (20.0, 10.0, 0.0):
        cfg = ChannelConfig(mode="ar1", rho=0.9, snr_db=snr_db, u_users=300, d_frames=1000)
        g_obs, g_clean, _ = generate_channel(seed=7, cfg=cfg)
        err = g_obs - g_clean
        expected_var = SIG2 * (10.0 ** (-snr_db / 10.0))
        emp_var = float(np.mean(err ** 2))
        assert abs(emp_var - expected_var) / expected_var < 0.05


def test_doppler_and_jakes_modes() -> None:
    cfg_dop = ChannelConfig(mode="doppler", fd_max=0.05)
    _, g_dop, meta_dop = generate_channel(seed=102, cfg=cfg_dop)
    assert g_dop.shape == (D, U, 2)
    assert np.all(np.abs(meta_dop["fd_u"]) <= 0.05)

    cfg_jak = ChannelConfig(mode="jakes", fd_jakes=0.1, u_users=400, d_frames=2000)
    _, g_jak, meta_jak = generate_channel(seed=103, cfg=cfg_jak)
    los = meta_jak["los_amp_u"][None, :] * np.exp(1j * meta_jak["phi_u"][None, :])
    nlos = (g_jak[..., 0] + 1j * g_jak[..., 1]) - los
    assert abs(float(np.var(nlos.real)) - SIG2) / SIG2 < 0.05
    assert abs(float(np.var(nlos.imag)) - SIG2) / SIG2 < 0.05


def test_chronological_splits_and_three_way_dataset() -> None:
    ds_k1 = build_paired_seed_dataset(s=0, cfg=ChannelConfig(mode="ar1", rho=0.9), k_lags=1)
    assert ds_k1["X_train"].shape == (460, 1, 45, 2)
    assert ds_k1["X_val"].shape == (100, 1, 45, 2)
    assert ds_k1["X_test"].shape == (99, 1, 45, 2)
    assert ds_k1["X_test_shuf"].shape == (99, 1, 45, 2)
    assert ds_k1["X_test_new"].shape == (99, 1, 45, 2)

    unshuf = ds_k1["X_test_shuf"][:, :, ds_k1["inv_perm"], :]
    assert np.array_equal(unshuf, ds_k1["X_test"])

    ds_k4 = build_paired_seed_dataset(s=0, cfg=ChannelConfig(mode="ar1", rho=0.9), k_lags=4)
    assert ds_k4["X_train"].shape == (457, 4, 45, 2)
    assert ds_k4["X_val"].shape == (100, 4, 45, 2)
    assert ds_k4["X_test"].shape == (99, 4, 45, 2)
    assert np.array_equal(ds_k4["Y_test"], ds_k1["Y_test"])
    assert np.array_equal(ds_k4["Y_val"], ds_k1["Y_val"])


if __name__ == "__main__":
    test_constants()
    test_ar1_moments_and_correlation()
    test_random_los_power_preservation()
    test_noisy_csi_snr()
    test_doppler_and_jakes_modes()
    test_chronological_splits_and_three_way_dataset()
    print("ALL PHYSICS TESTS PASSED SUCCESSFULLY.")
    