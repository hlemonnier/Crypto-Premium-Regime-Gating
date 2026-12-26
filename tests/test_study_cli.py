"""A study with missing inputs must not overwrite previously exported research."""

import subprocess
import sys
from pathlib import Path

import pytest


def test_study_does_not_substitute_the_demo_for_missing_archives(tmp_path: Path) -> None:
    previous = tmp_path / "study_summary.json"
    previous.write_text("previous run")
    result = subprocess.run(
        [
            sys.executable, "-m", "src.pipeline", "--study",
            "--data-root", str(tmp_path / "missing"), "--output-dir", str(tmp_path),
            "--n-boot", "10",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert previous.read_text() == "previous run"
    assert result.returncode != 0
    assert "src.fetch_study_data" in result.stderr


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("stratgy: {}", "stratgy"),
        ("data: {target_aset: ETH}", "target_aset"),
        ("outputs: {table_dir: nowhere}", "table_dir"),
        ("holdout: {asset: [ETH]}", "asset"),
        ("sensitivity: {latency_bar_grid: [1]}", "latency_bar_grid"),
        ("walkforward: {min_train_month: 8}", "min_train_month"),
        ("walkforward: {grid: {carry_weight: []}}", "carry_weight"),
        ("walkforward: {grid: {carry_weigth: [1]}}", "carry_weigth"),
        ("calibrated_edge: {fx_weigt: 0.5}", "fx_weigt"),
        ("[]", "mapping"),
    ],
)
def test_settings_typos_stop_the_cli_before_export(tmp_path: Path, body: str, error: str) -> None:
    config = tmp_path / "study.yaml"
    config.write_text(body)
    output = tmp_path / "export"
    result = subprocess.run(
        [
            sys.executable, "-m", "src.pipeline", "--config", str(config),
            "--output-dir", str(output), "--n-boot", "10",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert error in result.stderr
    assert not output.exists()


def test_study_and_holdout_are_exclusive(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable, "-m", "src.pipeline", "--study", "--holdout",
            "--output-dir", str(tmp_path), "--n-boot", "10",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "--holdout" in result.stderr and "--study" in result.stderr
    assert not list(tmp_path.iterdir())
