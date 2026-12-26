from pathlib import Path
from datetime import date, timedelta

import numpy as np

from financial_xai.market import calibrate_panel, load_return_panel, split_panel


def _write_asset(path: Path, name: str, offset: float) -> None:
    rows = ["date,close,ret"]
    price = 100.0 + offset
    first = date(2020, 1, 1)
    rows.append(f"{first.isoformat()},{price},")
    for i in range(1, 80):
        ret = 0.002 * np.sin(i / 5) + (0.04 if i == 40 else 0.0)
        price *= np.exp(ret)
        rows.append(f"{(first + timedelta(days=i)).isoformat()},{price},{ret}")
    (path / f"{name}.csv").write_text("\n".join(rows), encoding="utf-8")


def test_load_panel_and_split(tmp_path):
    _write_asset(tmp_path, "A", 0)
    _write_asset(tmp_path, "B", 1)
    panel = load_return_panel(tmp_path)
    assert panel.returns.shape == (79, 2)
    train, test = split_panel(panel, train_end="2020-02-10")
    assert train.returns.shape[0] > 2
    assert test.returns.shape[0] > 0


def test_calibration_fits_on_development_prefix(tmp_path):
    _write_asset(tmp_path, "A", 0)
    _write_asset(tmp_path, "B", 1)
    panel = load_return_panel(tmp_path)
    summary = calibrate_panel(panel, train_end="2020-02-10", source_files=["A.csv", "B.csv"])
    assert summary.assets == 2
    assert summary.development_observations < summary.observations
    assert set(summary.thresholds) == {"SHOCK", "DRAWDOWN_DEPTH", "VOLATILITY_CLUSTER", "TREND_ABS"}
    assert summary.source_files == ("A.csv", "B.csv")
