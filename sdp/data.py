"""Loading the PROMISE (Jureczko) CK releases and defining evaluation splits."""
from pathlib import Path
import pandas as pd

FEATURES = ["wmc", "dit", "noc", "cbo", "rfc", "lcom", "ca", "ce", "npm", "lcom3",
            "loc", "dam", "moa", "mfa", "cam", "ic", "cbm", "amc", "max_cc", "avg_cc"]

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "ck"


def _version_key(v: str):
    # xerces has an "init" release that comes before 1.2
    if v == "init":
        return (0,)
    return tuple(int(p) for p in v.split("."))


def load_release(name: str) -> pd.DataFrame:
    d = pd.read_csv(DATA_DIR / f"{name}.csv")
    d.columns = ["project", "version", "class_name"] + list(d.columns[3:])
    d["version"] = d["version"].astype(str)
    d["y"] = (d["bug"] > 0).astype(int)
    return d


def releases_by_project() -> dict:
    out = {}
    for f in DATA_DIR.glob("*.csv"):
        proj, ver = f.stem.rsplit("-", 1)
        out.setdefault(proj, []).append(ver)
    return {p: sorted(v, key=_version_key) for p, v in sorted(out.items())}


def cross_version_pairs() -> list:
    """Consecutive-release pairs: train on release i, test on release i+1."""
    pairs = []
    for proj, vers in releases_by_project().items():
        for a, b in zip(vers[:-1], vers[1:]):
            pairs.append((f"{proj}-{a}", f"{proj}-{b}"))
    return pairs


def all_releases() -> list:
    return [f"{p}-{v}" for p, vs in releases_by_project().items() for v in vs]


def xy(d: pd.DataFrame):
    return d[FEATURES].to_numpy(dtype=float), d["y"].to_numpy(), d["loc"].to_numpy(dtype=float), d["bug"].to_numpy()


# releases with more than 90% defective classes; left out of the cross-project setting
EXTREME = {"xalan-2.7", "log4j-1.2"}


def cross_project_splits() -> list:
    """Leave-one-project-out. Each project is represented by its latest release
    (skipping the extreme ones); the target is tested on that release and the
    model is trained on the pooled releases of the other ten projects."""
    latest = {}
    for proj, vers in releases_by_project().items():
        ok = [v for v in vers if f"{proj}-{v}" not in EXTREME]
        latest[proj] = f"{proj}-{ok[-1]}"
    return [(rel, [r for p, r in latest.items() if p != proj]) for proj, rel in latest.items()]