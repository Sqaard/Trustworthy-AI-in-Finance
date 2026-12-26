"""Observation-design audit for heterogeneous financial CSV panels."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AssetCoverage:
    asset: str
    source_file: str
    start_date: str
    end_date: str
    rows: int
    finite_returns: int
    missing_returns: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DataContractReport:
    source_directory: str
    assets: tuple[AssetCoverage, ...]
    union_start: str
    union_end: str
    union_dates: int
    strict_intersection_start: str
    strict_intersection_end: str
    strict_intersection_dates: int
    assets_with_2016_to_2020_history: int
    assets_with_2022_to_2023_history: int

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["assets"] = [item.to_dict() for item in self.assets]
        return result


def _read_dates_and_returns(path: Path) -> tuple[list[str], int, int]:
    dates: list[str] = []
    finite = 0
    missing = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        if not rows.fieldnames or "date" not in rows.fieldnames:
            raise ValueError(f"missing date column in {path}")
        for row in rows:
            date = (row.get("date") or "").strip()
            if not date:
                continue
            dates.append(date)
            value = row.get("ret")
            if value in (None, ""):
                missing += 1
            else:
                try:
                    number = float(value)
                except ValueError:
                    number = float("nan")
                if number == number and abs(number) != float("inf"):
                    finite += 1
                else:
                    missing += 1
    return sorted(set(dates)), finite, missing


def audit_directory(directory: str | Path, *, pattern: str = "*.csv") -> DataContractReport:
    source = Path(directory)
    paths = sorted(source.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no files found in {source}")
    records: list[AssetCoverage] = []
    date_sets: list[set[str]] = []
    for path in paths:
        dates, finite, missing = _read_dates_and_returns(path)
        if not dates:
            continue
        records.append(AssetCoverage(path.stem, path.name, dates[0], dates[-1], len(dates), finite, missing))
        date_sets.append(set(dates[1:] if missing and finite else dates))
    if not records:
        raise ValueError("no usable assets")
    union = set().union(*date_sets)
    intersection = set.intersection(*date_sets)
    return DataContractReport(
        str(source), tuple(records), min(union), max(union), len(union), min(intersection), max(intersection), len(intersection),
        sum(item.start_date <= "2020-12-31" for item in records),
        sum(item.start_date <= "2022-01-01" and item.end_date >= "2023-12-31" for item in records),
    )
