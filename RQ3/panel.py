"""Coverage audit of local daily ETF/ETP panels. No network calls. Run under Python 3.13."""

from pathlib import Path
import os
import numpy as np, pandas as pd, json, hashlib, sys, tempfile

out = Path(__file__).resolve().parent
base = Path(os.environ.get("RQ3_WORKSPACE", out.parent / "private"))
bridge = base / "FA_methods_selection/lab/bridge"
repo = Path(os.environ.get("RQ3_LAB", base / "trustworthy_repo"))
audit = repo / "reports/primitive_lab/audit128"
rl = Path(os.environ.get("RQ3_DATA", base / "data"))
db = Path(os.environ.get("RQ3_PANELS", rl / "panels/data"))
ext = db / "_ext_2009_2026"


def collect():
    parts = []
    log = []

    def add(k, dates, v, name, price=True):
        s = pd.Series(
            np.asarray(v, dtype=float), index=pd.to_datetime(dates).to_numpy()
        ).sort_index()
        assert s.index.is_unique, (name, k)
        x = np.log(s.where(s > 0)).diff() if price else np.log1p(s.where(s > -1))
        x = x.replace([np.inf, -np.inf], np.nan).dropna()
        name = (
            str(name)
            .replace(str(base), "project")
            .replace(str(rl), "RL")
            .replace(chr(92), "/")
        )
        log.append(
            dict(
                asset=k,
                source=name,
                n=len(x),
                start=x.index.min(),
                end=x.index.max(),
                hash_returns=hashlib.sha256(
                    pd.util.hash_pandas_object(x).values.tobytes()
                ).hexdigest(),
            )
        )
        parts.append(
            pd.DataFrame(dict(asset=k, date=x.index, r=x.values, src=len(log) - 1))
        )

    def csv(f, field, k=None):
        d = pd.read_csv(f)
        add(k or f.stem, d.date, d[field], f, field != "ret")

    core = {f.stem for f in (bridge / "composition/data").glob("*.csv")}
    for t in ["composition", "validity", "pareto", "multiview", "calibration"]:
        for f in sorted((bridge / t / "data").glob("*.csv")):
            csv(f, "ret")
    for f in [audit / "prices.csv", audit / "replication_prices.csv"]:
        for k, d in pd.read_csv(f).groupby("asset"):
            add(k, d.date, d.adj, f)
    for tag, k in [("US", "SPY"), ("CN", "510300")]:
        csv(bridge / ("adaptive/" + tag + "_etf.csv"), "adjusted", k)
    raw = base / "txai-bench/private/raw"
    fs = [raw / (k + ".json") for k in "AGG EFA GLD HYG LQD SPY TLT".split()]
    fs += [bridge / "work/510300.json", bridge.parent / "private/raw/ETF.json"]
    for folder in [
        "adaptive",
        "composition",
        "validity",
        "calibration",
        "pareto",
        "multiview",
    ]:
        fs += sorted((bridge / folder / "raw").glob("*.json"))
    for f in fs:
        if f.stem.split(".")[0] not in core | {
            "510300",
            "510050",
            "SPY",
            "ETF",
            "AGG",
            "GLD",
            "LQD",
            "HYG",
            "EFA",
            "TLT",
            "MDY",
        }:
            continue
        t = json.loads(f.read_bytes()).get("chart", {}).get("result")
        if not t or "adjclose" not in t[0]["indicators"]:
            continue
        a = t[0]
        k = a["meta"]["symbol"].split(".")[0]
        add(
            k,
            pd.to_datetime(a["timestamp"], unit="s").normalize(),
            a["indicators"]["adjclose"][0]["adjclose"],
            f,
        )
    for folder in [
        "_dow_extended/full2000",
        "_dow_extended",
        "_mgwm/sectors",
        "_untouched_yahoo",
    ]:
        for f in sorted((db / folder).glob("*.csv")):
            k = f.stem.split(".")[0]
            if k in core | set("SPY TLT IEF TIP GLD HYG LQD EFA 510300".split()):
                csv(f, "adjclose", k)
    for name, keys in [
        (
            "prices_daily",
            "AGG DIA EEM EFA EWJ FXI GLD HYG IEF IJR IWM LQD MDY QQQ SHY SLV SPY TIP TLT USO UUP VNQ VXX XLB XLC XLE XLF XLI XLK XLRE XLU XLV XLY",
        ),
        ("prices_cn_daily", "510300.SS 510500.SS"),
    ]:
        f = ext / (name + ".parquet")
        d = pd.read_parquet(
            f,
            columns=["tic", "date", "adjclose"],
            filters=[("tic", "in", keys.split())],
        )
        for k, g in d.groupby("tic"):
            add(k.split(".")[0], g.date, g.adjclose, f)
    z = pd.concat(parts, ignore_index=True)
    use = z.drop_duplicates(["asset", "date"]).sort_values(["asset", "date"])
    q = z.join(
        use.set_index(["asset", "date"]).r.rename("reference"), on=["asset", "date"]
    )
    manifest = pd.DataFrame(log)
    manifest["used"] = use.src.value_counts().reindex(manifest.index, fill_value=0)
    manifest["diff_over_10bp"] = (abs(q.r - q.reference) > 0.001).groupby(q.src).sum()
    manifest.to_csv(out / "sources.csv", index_label="src")
    use = use.copy()
    use["venue"] = np.where(use.asset.str.isnumeric(), "CN", "US")
    use["panel"] = np.where(use.asset.isin(core), "core", "extra")
    cov = (
        use.groupby(["panel", "venue", "asset"])
        .agg(
            start=("date", "min"),
            end=("date", "max"),
            n=("date", "size"),
            max_abs_log=("r", lambda x: abs(x).max()),
            sources=("src", "nunique"),
        )
        .reset_index()
    )
    cov.to_csv(out / "instruments.csv", index=False)
    print(
        "rows",
        len(z),
        len(use),
        "core",
        len(core),
        "total",
        len(cov),
        use.date.min(),
        use.date.max(),
        flush=True,
    )
    print(cov.groupby(["panel", "venue"]).agg({"n": ["size", "sum"]}))
    print(cov.nlargest(7, "max_abs_log"))
    return use


if __name__ == "__main__":
    collect()
