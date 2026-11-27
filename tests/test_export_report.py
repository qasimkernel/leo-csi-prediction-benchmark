"""End-to-end verification tests for 4-way verdicts, dual-comparator Doppler, and optional pdftotext."""

import tempfile
from pathlib import Path
from unittest.mock import patch

from src.export_report import count_collapsed_seeds, paired_t_verdict, run_export_pipeline
from src.models import run_full_benchmark


def test_paired_t_verdict_and_collapse_rules() -> None:
    base = [1.00, 1.02, 0.98, 1.01, 0.99, 1.00, 1.03, 0.97, 1.01, 0.99]
    better = [0.90, 0.91, 0.89, 0.90, 0.88, 0.91, 0.92, 0.88, 0.90, 0.89]
    res_win = paired_t_verdict(base, better)
    assert res_win["verdict"] == "WIN"

    tiny_gain = [b * 0.995 for b in base]
    res_tie = paired_t_verdict(base, tiny_gain)
    assert res_tie["verdict"] == "practical tie"

    noisy_gain = [0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 1.50]
    res_inc = paired_t_verdict(base, noisy_gain)
    assert abs(res_inc["rel_gain_pct"]) >= 2.0
    assert res_inc["ci95_low"] < 0.0 < res_inc["ci95_high"]
    assert res_inc["verdict"] == "inconclusive (high variance)"

    worse = [1.10, 1.12, 1.09, 1.11, 1.10, 1.13, 1.08, 1.12, 1.11, 1.09]
    res_loss = paired_t_verdict(base, worse)
    assert res_loss["verdict"] == "LOSS"

    assert paired_t_verdict(base, None)["verdict"] == "N/A on new users"
    assert count_collapsed_seeds([0.11, 0.12, 0.10, 11.56, 0.11]) == 1
    assert count_collapsed_seeds([0.0002, 0.0002, 0.0020]) == 0


def test_smoke_benchmark_and_pdf_verification() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        raw_json = tmp / "smoke_results.json"
        analyzed_json = tmp / "smoke_analyzed.json"
        fig_png = tmp / "smoke_fig.png"
        pdf_file = tmp / "smoke_report.pdf"
        readme_file = tmp / "SMOKE_README.md"

        run_full_benchmark(output_path=str(raw_json), quick=True)
        summary = run_export_pipeline(
            input_json=str(raw_json),
            analyzed_json=str(analyzed_json),
            fig_path=str(fig_png),
            pdf_path=str(pdf_file),
            readme_path=str(readme_file),
            quick_json_path=str(raw_json),
        )

        assert fig_png.exists() and fig_png.stat().st_size > 10_000
        assert pdf_file.exists() and pdf_file.stat().st_size > 5_000
        readme_txt = readme_file.read_text(encoding="utf-8")
        assert "in this reconstruction" in readme_txt
        assert "Derot_Phase_K" in readme_txt
        assert "depending on the comparator" in readme_txt
        assert "Doppler is constant per user, not a real LEO pass." in readme_txt
        assert "the cause was not isolated" in readme_txt
        assert "Built with AI assistance" in readme_txt
        assert summary["pdf_verification"]["missing_or_clipped_lines"] == 0

        with patch("shutil.which", return_value=None):
            summary_no_pdf = run_export_pipeline(
                input_json=str(raw_json),
                analyzed_json=str(analyzed_json),
                fig_path=str(fig_png),
                pdf_path=str(pdf_file),
                readme_path=str(readme_file),
                quick_json_path=str(raw_json),
            )
            assert summary_no_pdf["pdf_verification"]["status"] == "skipped_missing_pdftotext"


if __name__ == "__main__":
    test_paired_t_verdict_and_collapse_rules()
    test_smoke_benchmark_and_pdf_verification()
    print("ALL EXPORT & OPTIONAL PDF VERIFICATION TESTS PASSED SUCCESSFULLY.")