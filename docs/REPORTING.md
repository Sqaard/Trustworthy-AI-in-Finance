# Part 12 reporting

The report builder consumes only committed JSON artifacts and writes a Markdown summary plus a self-contained SVG chart. It preserves negative results and clearly distinguishes software checks, operational calibration, and empirical claims.

```powershell
python scripts/build_report.py --root reports
```

The generated report is a convenience view. The CSV rows and JSON manifests remain the machine-readable source of record.
