"""Independent full-panel daily diagnostics. No cross-source summation or point-in-time universe claim."""

from panel import *
from scipy.stats import kurtosis

p = db.parent / "archive/firewall_track_2026H1/_twin_panels"
res = []


def screen(tag, d, key, field, returns=False):
    d = d.drop_duplicates([key, "date"]).sort_values([key, "date"])
    print(tag, len(d), d[key].nunique(), flush=True)
    for k, g in d.groupby(key, observed=True):
        v = g[field].to_numpy(float)
        x = (
            np.log1p(np.where(v > -1, v, np.nan))
            if returns
            else np.diff(np.log(np.where(v > 0, v, np.nan)))
        )
        a = np.abs(x)
        mask = np.isfinite(a[:-1] + a[1:])
        corr = np.nan
        ek = np.nan
        if mask.sum() >= 126 and np.nanstd(a) > 0:
            corr = np.corrcoef(a[:-1][mask], a[1:][mask])[0, 1]
            ek = kurtosis(x[np.isfinite(x)])
        res.append(
            dict(
                source=tag,
                asset=k,
                start=g.date.min(),
                end=g.date.max(),
                rows=len(g),
                returns=np.isfinite(x).sum(),
                pairs=mask.sum(),
                absacf=corr,
                excess=ek,
            )
        )


for k in ["sp500", "sp1500", "broad_universe"]:
    screen(
        k,
        pd.read_csv(p / (k + "_raw.csv"), usecols=["tic", "date", "close"]),
        "tic",
        "close",
    )
screen(
    "dow",
    pd.read_csv(db / "_dow_extended/dow_extended_panel_v2.csv"),
    "tic",
    "adjclose",
)
for name in ["prices_daily", "prices_cn_daily"]:
    screen(
        name,
        pd.read_parquet(ext / (name + ".parquet"), columns=["tic", "date", "adjclose"]),
        "tic",
        "adjclose",
    )
d = pd.read_parquet(
    rl / "cn_tradegrad_data/processed/bars.parquet",
    columns=["date", "code", "ret", "tradestatus"],
)
d.loc[d.tradestatus.astype(str) != "1", "ret"] = np.nan
screen("CN_bars", d, "code", "ret", True)
del d
td = rl / "trustbench_external_data/tiingo/prices"
screen(
    "tiingo",
    pd.concat(
        [
            pd.read_csv(f, usecols=["date", "adjClose"]).assign(tic=f.stem)
            for f in sorted(td.glob("*.csv"))
        ]
    ),
    "tic",
    "adjClose",
)
df = pd.DataFrame(res)
df.to_csv(out / "context_assets.csv", index=False)
a = df.groupby("source").agg(
    assets=("asset", "size"),
    rows=("rows", "sum"),
    returns=("returns", "sum"),
    eligible=("absacf", "count"),
    median_absacf=("absacf", "median"),
    positive=("absacf", lambda z: (z.dropna() > 0).mean()),
    median_excess=("excess", "median"),
)
a.to_csv(out / "context.csv")
print(a.to_string())
