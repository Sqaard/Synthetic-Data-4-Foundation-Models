from data import *


def read(n):
    return pd.read_csv(D / (n + ".csv"), low_memory=False)


def summarize():
    for name in ["order", "order_negative", "interventions"]:
        a = read(name)
        if name == "interventions":
            t = read("p4_cases").merge(
                read("windows")[["key", "end", "pit", "conflict"]],
                on=["key", "end"],
                validate="one_to_one",
            )
            t["domain"] = t.key.str.rsplit("_", n=1).str[0]
            t["month"] = t.end // 100
            months = []
            for row in a.itertuples():
                g = (
                    t
                    if row.domain == "all"
                    else (
                        t[t.domain.str.startswith("ETF")]
                        if row.domain == "ETF"
                        else t[t.domain == row.domain]
                    )
                )
                if row.split != "all":
                    g = g[g.split == row.split.split("_")[0]]
                if row.split == "test_hold":
                    g = g[g.hold]
                if row.split == "test_members":
                    g = g[g.pit & ~g.conflict]
                if row.split == "test_clean":
                    g = g[~g.conflict]
                assert len(g) == row.N
                months.append(g.month.nunique())
            a["months"] = months
        a.loc[(a.n if name == "order_negative" else a.months) <= 6, ["lo", "hi"]] = (
            np.nan
        )
        out(a, name)
    m = read("assignments")
    assets = read("assets")
    src = read("sources")
    assert (
        m.groupby("key")
        .size()
        .eq(assets.set_index("key").windows.reindex(m.key.unique()))
        .all()
    )
    assert assets.n.sum() == src.used.sum()
    assert not m.duplicated(["key", "end"]).any()
    assert (m.groupby("key").end.shift(1).fillna(0) < m.start).all()
    for sp, l, h in [
        ("dev", 0, 20210101),
        ("val", 20210101, 20240101),
        ("test", 20240101, 99999999),
    ]:
        v = m[m.split == sp]
        assert (v.scale_start >= l).all() and (v.end < h).all()
    assert m.changed.min() > 0 and m.P.between(0, 5).all()
    assert read("p4_cases").restore.all()
    assert read("gjr_fits").success.all()
    print("Data checks", len(m), m.key.nunique(), assets.n.sum())
    t = m[m.split == "test"].copy()
    order = read("order_pairs")
    t = t.merge(
        order[order.split == "test"][["key", "end", "full", "cont", "local"]],
        on=["key", "end"],
        validate="one_to_one",
    )
    assert t.local.eq(0.5).all()
    dt = read("dated_windows")
    dt = dt[(dt.split == "test") & (dt["shift"] == 0)]
    t = t.merge(
        dt[["key", "end", "raw_peak", "raw_det", "residual_P"]],
        on=["key", "end"],
        validate="one_to_one",
    )
    assert len(t) == (m.split == "test").sum()
    for file, k in [
        ("forward_risk_test", "risk"),
        ("forward_return_test", "return"),
        ("utility_cases", "allP"),
    ]:
        x = read(file)
        x[k] = x.plus_P4 - x.base if k != "allP" else x.fullP - x.full
        t = t.merge(
            x[["key", "end", k]], on=["key", "end"], how="left", validate="one_to_one"
        )
    rows = []
    details = []
    for dom, sub in t.groupby("domain"):
        dates = (
            [20250407, 20241009]
            if dom.endswith("CN")
            else [20250403, 20250404, 20250409]
        )
        # calendar exclusion is post-hoc and includes every path containing the event dates
        away = ~np.logical_or.reduce(
            [(sub.start <= day) & (sub.end >= day) for day in dates]
        )
        for name, df in [
            ("all", sub),
            ("exclude", sub[away]),
            ("no_conflicts", sub[~sub.conflict]),
            ("members", sub[sub.pit & ~sub.conflict]),
            ("hold", sub[sub.hold]),
            ("in_radius", sub[sub.inside]),
        ]:
            v = df[df.P == 4]
            if not len(df):
                continue
            stats = dict(
                domain=dom,
                sample=name,
                n=len(df),
                n_assets=df.key.nunique(),
                P4=len(v),
                P4_share=len(v) / len(df),
                scan=df.raw_det.mean(),
                scan_in_P4=v.raw_det.mean(),
                residual_kept=(v.residual_P.dropna() == 4).mean(),
                order=df.full.mean(),
            )
            for key in ["full", "cont", "risk", "return", "allP"]:
                g = df.dropna(subset=[key]).groupby("month")[key].agg(["sum", "size"])
                n = len(g)
                if n == 0:
                    continue
                # Weighted resampling of entire consecutive, observed calendar months.
                L = min(6, max(1, n // 3))
                rng = np.random.default_rng(612)
                ix = (
                    (rng.integers(n, size=(4999, (n + L - 1) // L, 1)) + np.arange(L))
                    % n
                ).reshape(4999, -1)[:, :n]
                sim = g["sum"].values[ix].sum(1) / g["size"].values[ix].sum(1)
                lo, hi = np.quantile(sim, [0.025, 0.975])
                details.append(
                    dict(
                        domain=dom,
                        sample=name,
                        measure=key,
                        N=g["size"].sum(),
                        months=n,
                        mean=g["sum"].sum() / g["size"].sum(),
                        lo=lo if n >= 8 else np.nan,
                        hi=hi if n >= 8 else np.nan,
                    )
                )
            rows.append(stats)
    out(rows, "exclude_dates")
    out(details, "sensitivity")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    a = pd.DataFrame(details)
    print(
        a[a.domain.isin(["US", "CN"]) & a["sample"].isin(["all", "exclude"])]
        .round(4)
        .to_string(index=False)
    )
    for f in D.glob("*.py"):
        compile(f.read_text(encoding="utf-8-sig"), str(f), "exec")
    print("checks passed")


if __name__ == "__main__":
    summarize()
