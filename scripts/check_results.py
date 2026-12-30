"""Verify the public tables and print the rolling 25% Transformer comparison.

Run with Python 3.10+ from any directory. No private inputs, network or packages.
"""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import csv
import math
import re
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "RQ3"


def rows(path):
    with (P / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def close(x, y, context, tol=1e-8):
    require(
        math.isclose(float(x), float(y), abs_tol=tol, rel_tol=0),
        f"{context}: {x} vs {y}",
    )


def check_links():
    files = [*ROOT.glob("*.md")]
    for folder in [ROOT / "docs", P]:
        files += list(folder.rglob("*.md"))
    for f in files:
        source = f.read_text(encoding="utf-8-sig")
        for dest in re.findall(r"\]\(([^)]+)\)", source):
            if dest.startswith(("http://", "https://", "#", "mailto:")):
                continue
            file = unquote(dest.split("#", 1)[0].strip("<>"))
            require((f.parent / file).exists(), f"{f.name} links to missing {file}")
    print(f"Documentation: relative file links checked in {len(files)} Markdown files.")


def totals():
    records = rows("discovery/assets.csv")
    require(len(records) == len({r["key"] for r in records}) == 3858, "asset registry")
    require(sum(int(a["n"]) for a in records) == 13681279, "return count")
    require(sum(int(a["windows"]) > 0 for a in records) == 3824, "eligible instruments")
    splits = rows("pilot/split.csv")
    require(
        sum(int(r["n"]) for r in splits)
        == sum(int(a["windows"]) for a in records)
        == 91006,
        "window count",
    )
    counts = Counter()
    for r in splits:
        name = "reserved" if r["hold"] == "True" and r["split"] == "dev" else r["split"]
        counts[name] += int(r["n"])
    require(
        counts == dict(dev=49833, reserved=12123, val=16233, test=12817), "split totals"
    )
    for a, b in [("dev", "val"), ("val", "test")]:
        require(
            max(r["last"] for r in splits if r["split"] == a)
            < min(r["first"] for r in splits if r["split"] == b),
            "overlapping periods",
        )
    jobs = [j for f in (P / "pilot").glob("runs_*.csv") for j in rows(f)]
    require(
        len(jobs) == 84 and len(rows("pilot/replay_seeds.csv")) == 3, "pilot run count"
    )
    require(
        all(
            int(j["real"]) + int(j["synthetic"]) == 51200 and j["steps"] == "400"
            for j in jobs
        ),
        "budget",
    )
    print("Panel: 3,824 eligible instruments, 91,006 windows. Pilot: 87 fits.")


def rankcorr(x, y):
    # The full-precision columns have no ties.
    def ranks(v):
        ordered = sorted(v)
        require(len(set(v)) == len(v), "use full precision for ranking")
        return [ordered.index(n) for n in v]

    n = len(x)
    return 1 - 6 * sum((a - b) ** 2 for a, b in zip(ranks(x), ranks(y))) / (
        n * (n * n - 1)
    )


def comparison():
    def keep(r):
        return (
            r["arch"] == "transformer"
            and r["experiment"] == "25"
            and r["schedule"] == "rolling"
        )

    perf = [r for r in rows("pilot/performance.csv") if keep(r)]
    domain = {
        r["group"]: int(r["n"])
        for r in perf
        if r["method"] == "real" and r["group"] in ("US", "CN", "ETF_US", "ETF_CN")
    }
    n = sum(domain.values())
    require(n == 86168, "rolling windows")
    feats = rows("capacity/weights22.csv")
    require(
        len(feats) == 22 and len({r["group"] for r in feats}) == 6, "descriptor count"
    )
    close(sum(float(f["weight"]) for f in feats), 1, "weights")
    D = defaultdict(float)
    for row in rows("pilot/properties.csv"):
        gap = sum(float(row[w["property"]]) * float(w["weight"]) for w in feats)
        D[row["method"]] += gap * domain[row["domain"]] / (3 * n)
    S = {k: 1 / (1 + d) for k, d in D.items()}
    for row in rows("pilot/quality_weighted.csv"):
        if row["schedule"] == "rolling":
            close(S[row["method"]], row["similarity"], row["method"])
    runs = defaultdict(list)
    for r in rows("pilot/paired.csv"):
        if keep(r):
            runs[r["method"]].append(r)
    require(
        len(runs) == 15 and all(len(r) == 3 for r in runs.values()), "matched seeds"
    )
    ref = {c: mean(float(r[c]) for r in runs["real"]) for c in ["CRPS_bp", "QLIKE"]}
    published = {r["method"]: r for r in rows("capacity/reported.csv")}
    require(set(published) == set(runs) - {"real"}, "capacity methods")
    summaries = {r["method"]: r for r in perf if r["group"] == "all"}
    print(
        f'Rolling real-only    CRPS {ref["CRPS_bp"]:.2f} bp    QLIKE {ref["QLIKE"]:.4f}'
    )
    print("Method             S        CRPS gain    QLIKE gain")
    for name in sorted(published, key=S.get, reverse=True):
        gains = []
        for col, key in [("CRPS_bp", "crps"), ("QLIKE", "qlike")]:
            avg = mean(float(r[col]) for r in runs[name])
            gain = 100 * (1 - avg / ref[col])
            close(gain, summaries[name]["gain_" + col], name)
            close(
                gain, published[name][key + "_18467"], name + " rounded " + key, 0.00501
            )
            gains.append(gain)
        print(f"{name:<16} {S[name]:.4f}     {gains[0]:+7.2f}%     {gains[1]:+7.2f}%")
    rho = rankcorr(
        [S[n] for n in published], [float(summaries[n]["CRPS_bp"]) for n in published]
    )
    close(rho, 0.2571428571428571, "Spearman rho")
    print(f"18,467 parameters: Spearman rho(S, CRPS) = {rho:+.3f}.")
    print("The two larger sizes are published as rounded study summaries only.")


if __name__ == "__main__":
    totals()
    comparison()
    check_links()
