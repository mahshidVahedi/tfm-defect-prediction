"""Per-release summary of the PROMISE CK data: size, defect rate, duplicated rows."""
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent.parent
rows = []
for f in sorted((root / "data" / "ck").glob("*.csv")):
    d = pd.read_csv(f)
    metrics = list(d.columns[3:-1])
    rows.append({
        "release": f.stem,
        "n": len(d),
        "defect_pct": round(100 * (d["bug"] > 0).mean(), 1),
        "missing": int(d.isna().sum().sum()),
        "dup_metric_rows": int(d.duplicated(subset=metrics).sum()),
    })
out = pd.DataFrame(rows)
out.to_csv(root / "release_stats.csv", index=False)
print(out.to_string(index=False))