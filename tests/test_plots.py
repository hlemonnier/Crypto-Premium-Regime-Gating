"""Figure generation from partial study tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.plots import generate_all_figures


def test_figures_with_missing_tables_keep_their_current_file(tmp_path: Path) -> None:
    tables, figures = tmp_path / "tables", tmp_path / "figures"
    (tables / "holdout").mkdir(parents=True)
    figures.mkdir()
    published = figures / "fig1_svb_depeg_decomposition.png"
    published.write_bytes(b"published")

    dates = pd.date_range("2025-03-01", periods=60, freq="D", tz="UTC", name="date_utc")
    rng = np.random.default_rng(0)
    names = [f"{rule}/{pair}" for rule in ("naive_2leg", "upgraded_v2", "calibrated_edge") for pair in ("BTC", "book")]
    daily = pd.DataFrame(rng.normal(0.0, 2.0, (len(dates), len(names))), index=dates, columns=names)
    daily.reset_index().to_csv(tables / "holdout" / "daily_returns_bps.csv", index=False)

    outputs = generate_all_figures(tables, figures)

    assert list(outputs) == ["fig6_holdout"]
    assert outputs["fig6_holdout"].stat().st_size > 0
    assert published.read_bytes() == b"published"
