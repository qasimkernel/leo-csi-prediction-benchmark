"""Verification tests for Paper_CNN (9,670 params), Paper_CNN_Skip, --quick mode, and whitened Shared_Lin."""

import tempfile
from pathlib import Path
import torch

from src.baselines import evaluate_all_baselines_for_seed
from src.models import (
    LR_GRID,
    QUICK_LR,
    build_model,
    compute_dead_relu_forensics,
    evaluate_neural_model_across_seeds,
    run_full_benchmark,
    select_best_lr,
)
from src.physics import ChannelConfig, build_paired_seed_dataset


def test_paper_cnn_and_skip_architectures() -> None:
    paper_m = build_model("Paper_CNN", k_lags=1, u_users=45)
    n_params = sum(p.numel() for p in paper_m.parameters())
    assert n_params == 9670, f"Expected exact 9670 parameters for Paper_CNN (K=1), got {n_params}"
    assert isinstance(paper_m.backbone.out_act, torch.nn.Identity), "Paper_CNN must not use Tanh output"

    skip_m = build_model("Paper_CNN_Skip", k_lags=1, u_users=45)
    skip_m.eval()
    x_sample = torch.randn(4, 1, 45, 2)
    with torch.no_grad():
        y_init = skip_m(x_sample)
        assert torch.allclose(y_init, x_sample[:, -1, :, :], atol=1e-6)

    all_names = [
        "Paper_B1_1000steps",
        "Paper_CNN",
        "Paper_CNN_Skip",
        "Paper_CNN_SlotHead_Old",
        "Shared_CNN",
        "No_Pool",
        "No_Drop",
        "No_BN",
        "With_Tanh",
        "Dense_NoPool_NoDrop_NoBN",
        "Dense_Tanh_Only",
        "Pure_Conv",
        "Pure_Conv_3Restarts",
        "Add_Only_Pool",
        "Conv1x1_Head",
        "Shared_Lin",
        "Shared_MLP",
        "Res_Global",
        "Res_Global_ShufTr",
        "Res_WinMean",
        "Res_PerUser",
    ]
    equivariant_names = {"Shared_CNN", "Conv1x1_Head", "Shared_Lin", "Shared_MLP", "Res_WinMean"}

    for k_lags in (1, 4):
        x = torch.randn(3, k_lags, 45, 2)
        perm = torch.randperm(45)
        inv_perm = torch.argsort(perm)
        x_shuf = x[:, :, perm, :]

        for name in all_names:
            m = build_model(name, k_lags=k_lags, u_users=45)
            m.eval()
            with torch.no_grad():
                y = m(x)
                assert y.shape == (3, 45, 2), f"{name} bad shape at K={k_lags}: {y.shape}"
                assert torch.isfinite(y).all(), f"{name} produced non-finite values"

                if name in equivariant_names:
                    y_shuf = m(x_shuf)[:, inv_perm, :]
                    max_diff = float(torch.max(torch.abs(y - y_shuf)).item())
                    assert max_diff < 1e-5, f"{name} broke permutation equivariance: {max_diff}"


def test_lr_sweep_3_restarts_and_quick_fixed_lr() -> None:
    assert 1e-4 in LR_GRID and len(LR_GRID) == 6
    ds_list = [
        build_paired_seed_dataset(s=s, cfg=ChannelConfig(mode="ar1", rho=0.9), k_lags=1)
        for s in range(3)
    ]
    chosen_lr, scores, cached = select_best_lr("Shared_Lin", ds_list, steps=40, n_restarts=3)
    assert chosen_lr in LR_GRID
    assert len(scores) == 6
    assert len(cached) == 3

    # Fixed LR mode (used by --quick) skips LR grid sweep and uses 1 LR + 1 restart
    q_lr, q_scores, q_cached = select_best_lr(
        "Shared_Lin", ds_list, steps=20, n_restarts=1, fixed_lr=QUICK_LR
    )
    assert q_lr == QUICK_LR
    assert len(q_scores) == 1
    assert len(q_cached) == 3

    dead_model = build_model("Pure_Conv", k_lags=1, u_users=45)
    with torch.no_grad():
        for mod in dead_model.modules():
            if isinstance(mod, torch.nn.Conv2d):
                mod.weight.zero_()
                if mod.bias is not None:
                    mod.bias.fill_(-10.0)
    x_te = ds_list[0]["X_test"]
    with torch.no_grad():
        y_pred = dead_model(torch.from_numpy(x_te)).numpy()
    diag = compute_dead_relu_forensics(dead_model, x_te, y_pred)
    assert diag["test_pred_std"] < 1e-6
    assert diag["zero_relu_fractions"][2] > 0.999
    assert diag["dead_relu_collapse"] is True


def test_whitened_shared_lin_matches_cf_shared_ls_on_jakes_k4() -> None:
    cfg = ChannelConfig(mode="jakes", fd_jakes=0.1)
    ds_0 = build_paired_seed_dataset(s=0, cfg=cfg, k_lags=4)
    base_res = evaluate_all_baselines_for_seed(s=0, cfg=cfg, k_lags=4)
    cf_new = base_res["CF_Shared_LS"]["new"]["norm_mse"]

    sl_res = evaluate_neural_model_across_seeds("Shared_Lin", [ds_0], steps=1500, n_restarts=2)
    sl_new = sl_res["per_seed"][0]["new"]["norm_mse"]
    assert sl_new <= 1.25 * cf_new, (
        f"Whitened Shared_Lin ({sl_new:.6f}) did not match CF_Shared_LS ({cf_new:.6f})"
    )


if __name__ == "__main__":
    test_paper_cnn_and_skip_architectures()
    test_lr_sweep_3_restarts_and_quick_fixed_lr()
    test_whitened_shared_lin_matches_cf_shared_ls_on_jakes_k4()
    print("ALL MODEL, 3-RESTART, QUICK-MODE & WHITENED SHARED_LIN TESTS PASSED SUCCESSFULLY.")