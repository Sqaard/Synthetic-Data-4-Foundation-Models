"""Daily financial returns. Data sources are read only. Run with Python 3.13 from any cwd."""

import os, sys, tempfile, json, hashlib
from pathlib import Path

for k in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
import pandas as pd, numpy as np

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent))
import panel
from panel import rl, db, ext, repo

cache = panel.base / "cache" / "discovery"
cache.mkdir(parents=True, exist_ok=True)
pc = rl / "cn_tradegrad_data/processed"
pu = db.parent / "archive/firewall_track_2026H1/_twin_panels"


def out(a, name):
    pd.DataFrame(a).to_csv(D / (name + ".csv"), index=False)


def hold(k):
    return int(hashlib.sha256(k.encode()).hexdigest()[:8], 16) % 5 == 0


def ymd(s):
    return np.asarray(pd.to_datetime(s).dt.strftime("%Y%m%d"), np.int32)


def build():
    panel.out = cache
    et = panel.collect()
    assert pd.read_csv(cache / "instruments.csv").equals(
        pd.read_csv(D.parent / "instruments.csv")
    )
    u = pd.read_csv(pu / "sp1500_ever_members.csv", keep_default_na=False)
    usa = set(u.ticker) | {"BK", "T"}
    pit = {}

    def register(k, s, e):
        pit.setdefault(k, []).append(
            (int(str(s).replace("-", "")), int(str(e).replace("-", "")))
        )

    for row in pd.read_csv(
        pu / "sp1500_membership_intervals.csv", keep_default_na=False
    ).itertuples():
        register("US_" + row.ticker, row.start, row.end or 99991231)
    for row in pd.read_parquet(pc / "membership.parquet").itertuples():
        register("CN_" + row.code, row.start, row.end)
    ledger = []
    by = {}
    hist = {}
    banned = {}

    def add(key, dt, r, tag):
        dt = np.asarray(dt, dtype="int32")
        r = np.asarray(r, float)
        assert (np.diff(dt) > 0).all(), (tag, key)
        valid = np.isfinite(r)
        dt = dt[valid]
        r = r[valid]
        i = len(ledger)
        ledger.append([tag, key, len(r), 0, 0, 0, 0])
        by.setdefault(key, []).append((i, dt, r))

    for k, g in et.groupby("asset"):
        add(
            ("ETF_CN_" if k.isnumeric() else "ETF_US_") + k,
            ymd(g.date),
            g.r,
            "ETF_panel",
        )

    def price(d, name, col, cn=False):
        d = d.sort_values(["tic", "date"])
        d["ymd"] = ymd(d.date)
        for k, g in d.groupby("tic", observed=True):
            if cn:
                if not k.startswith(("60", "00", "30", "68")) or k in [
                    "000001.SS",
                    "000300.SS",
                    "000905.SS",
                ]:
                    continue
                key = "CN_" + ("sh." if k.endswith("SS") else "sz.") + k[:6]
            else:
                if k not in usa:
                    continue
                key = "US_" + k
            v = np.asarray(g[col], float)
            r = np.diff(np.log(np.where(v > 0, v, np.nan)))
            add(key, g.ymd.values[1:], r, name)

    d = pd.read_parquet(
        pc / "bars.parquet",
        columns=["date", "code", "ret", "tradestatus", "in_hs300", "in_zz500"],
    ).sort_values(["code", "date"])
    for k, g in d.groupby("code", observed=True):
        key = "CN_" + k
        good = g.tradestatus.values == 1
        banned[key] = g.date.values[~good]
        v = g.ret.values.astype(float)
        add(key, g.date, np.log1p(np.where(good & (v > -1), v, np.nan)), "CN_bars")
    del d
    for name in ["prices_daily", "prices_cn_daily"]:
        price(
            pd.read_parquet(
                ext / (name + ".parquet"), columns=["date", "tic", "adjclose"]
            ),
            name,
            "adjclose",
            "cn" in name,
        )
    for name in ["sp1500", "sp500", "broad_universe"]:
        price(
            pd.read_csv(
                pu / (name + "_raw.csv"),
                usecols=["date", "tic", "close"],
                keep_default_na=False,
            ),
            name,
            "close",
        )
    price(
        pd.read_csv(
            db / "_dow_extended/dow_extended_panel_v2.csv",
            usecols=["date", "tic", "adjclose"],
        ),
        "dow",
        "adjclose",
    )
    for path, col, tag in [
        (rl / "trustbench_external_data/tiingo/prices", "adjClose", "tiingo"),
        (db / "_dow_extended/full2000", "adjclose", "dow_long"),
        (db / "_untouched_yahoo", "adjclose", "yahoo"),
    ]:
        files = [
            pd.read_csv(f, usecols=["date", col]).assign(tic=f.stem)
            for f in sorted(path.glob("*.csv"))
            if f.stem in usa
        ]
        price(pd.concat(files, ignore_index=True), tag, col)
    print("Combining sources", len(by), flush=True)
    # Compare copies on the overlapping dates, retain first valid return.
    counts = {}
    for key, ls in sorted(by.items()):
        dt = np.concatenate([t for _, t, v in ls])
        v = np.concatenate([v for _, t, v in ls])
        uniq, idx, inv = np.unique(dt, return_index=True, return_inverse=True)
        r = v[idx]
        conf = np.zeros(len(r), bool)
        off = 0
        for i, a, b in ls:
            ids = inv[off : off + len(a)]
            diff = np.abs(r[ids] - b)
            pick = idx[ids] == np.arange(off, off + len(a))
            if key in banned:
                pick &= ~np.isin(a, banned[key])
            ledger[i][3:] = [
                pick.sum(),
                (diff > 0.001).sum(),
                (diff > 0.02).sum(),
                (diff > 0.10).sum(),
            ]
            conf[ids[diff > 0.02]] = True
            off += len(a)
        if key in banned:
            use = ~np.isin(uniq, banned[key])
            uniq, r, conf = uniq[use], r[use], conf[use]
        hist[key] = (uniq, r, conf)
        dom = key.rsplit("_", 1)[0]
        counts.setdefault(dom, []).append(uniq)
    del by
    cal = {}
    for dom, c in counts.items():
        a, n = np.unique(np.concatenate(c), return_counts=True)
        cal[dom] = a[n >= 2]
    rows = []
    series = {}
    meta = []
    xp = []
    xm = []
    for k, (t, r, conf) in hist.items():
        dom = k.rsplit("_", 1)[0]
        mem = np.zeros(len(t), bool)
        if k.startswith("ETF"):
            mem[:] = True
        for l, h in pit.get(k, []):
            mem |= (t >= l) & (t < h)
        dt = (
            pd.to_datetime(t.astype(str)).values.astype("datetime64[D]").astype("int32")
        )
        ok = (abs(r) <= 0.4) & np.isfinite(r)
        boundary = np.r_[
            True, (np.diff(dt) > 15) | (np.diff(np.searchsorted(cal[dom], t)) > 4)
        ]
        source_n = len(t)
        # Reject windows crossing flagged days or gaps. Keep the original series for audit.
        bad = ~ok | boundary
        if len(t):
            bad[0] = not ok[0]
        series[k] = np.rec.fromarrays(
            [t, r, mem, conf, bad], names="date,r,pit,conf,bad"
        )
        count = 0
        for left, right in zip(
            np.r_[0, np.where(bad)[0] + 1], np.r_[np.where(bad)[0], len(t)]
        ):
            # Separate segments at split dates, so the 63-day scale and the 128 returns stay in the same split.
            for lo, hi, split in [
                (0, 20210101, "dev"),
                (20210101, 20240101, "val"),
                (20240101, 99999999, "test"),
            ]:
                start = max(left, np.searchsorted(t, lo))
                end = min(right, np.searchsorted(t, hi))
                for j in range(start + 63, end - 127, 128):
                    x = r[j - 63 : j + 128]
                    sd = x[:63].std(ddof=1)
                    if sd < 1e-7 or x[63:].std() < 1e-7 or (x[63:] == 0).sum() > 32:
                        continue
                    fu = r[j + 128 : min(j + 148, end)]
                    meta.append(
                        [
                            k,
                            dom,
                            split,
                            hold(k),
                            t[j - 63],
                            t[j],
                            t[j + 127],
                            mem[j - 63 : j + 128].all(),
                            conf[j - 63 : j + 128].any(),
                            sd,
                            (fu**2).mean() if len(fu) == 20 else np.nan,
                            fu.sum() if len(fu) == 20 else np.nan,
                        ]
                    )
                    xp.append(x.copy())
                    count += 1
        rows.append(
            [
                k,
                dom,
                hold(k),
                source_n,
                t[0] if source_n else None,
                t[-1] if source_n else None,
                count,
                mem.sum(),
                conf.sum(),
                bad.sum(),
                hashlib.sha256(t.tobytes() + r.tobytes()).hexdigest(),
            ]
        )
    a = pd.DataFrame(
        rows,
        columns="key domain hold n start end windows pit conflicts flags sha256".split(),
    )
    b = pd.DataFrame(
        meta,
        columns="key domain split hold scale_start start end pit conflict sd future_var future_sum".split(),
    )
    c = pd.DataFrame(
        ledger,
        columns="source key available used conflict_10bp conflict_2pct conflict_10pct".split(),
    )
    assert a.n.sum() == c.used.sum()
    out(a, "assets")
    out(b, "windows")
    out(c, "sources")
    np.save(cache / "paths.npy", np.stack(xp))
    np.savez(cache / "daily.npz", **series)
    print(
        a.groupby("domain").agg(
            {
                "key": "size",
                "windows": "sum",
                "n": "sum",
                "conflicts": "sum",
                "flags": "sum",
            }
        )
    )
    print(
        b.groupby(["domain", "split"]).agg(
            {"key": "nunique", "end": "size", "pit": "mean", "conflict": "mean"}
        )
    )


if __name__ == "__main__":
    build()
