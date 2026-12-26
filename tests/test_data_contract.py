from pathlib import Path

from financial_xai.data_contract import audit_directory


def test_audit_reports_union_and_intersection(tmp_path: Path):
    (tmp_path / "A.csv").write_text("date,ret\n2020-01-01,\n2020-01-02,0.1\n2020-01-03,0.2\n", encoding="utf-8")
    (tmp_path / "B.csv").write_text("date,ret\n2020-01-02,\n2020-01-03,0.3\n2020-01-04,0.4\n", encoding="utf-8")
    report = audit_directory(tmp_path)
    assert len(report.assets) == 2
    assert report.union_dates == 3
    assert report.strict_intersection_dates == 1
