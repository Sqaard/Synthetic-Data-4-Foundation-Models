from panel import *

sys.path[:0] = [str(repo / "scripts/primitive_lab")]
import wide as w
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from numpy.lib.stride_tricks import sliding_window_view


def rolling(m, raw):
    # Refit every January. No P labels, fixed centres, or full-sample transforms.
    y = m.y.to_numpy()
    v = m.v21.to_numpy()
    baseline = np.log(m[["v5", "v21", "v63", "v128"]].to_numpy().clip(1e-12))
    results = []
    for flag in ["filtered", "all"]:
        good = m.y > 0
        if flag == "filtered":
            good = good & ~m.flagged & (m.bad_y == 0)
        for year in range(2000, 2027):
            tr = good & (m.target_end < str(year))
            te = good & (m.end.dt.year == year)
            if tr.sum() < 100 or not te.any():
                continue
            z = np.clip((raw - raw[tr].mean(0)) / raw[tr].std(0).clip(1e-6), -5, 5)
            r = m.loc[te, ["venue", "panel", "asset", "end"]].copy()
            r["filter"] = flag
            r["year"] = year
            r["train"] = tr.sum()
            target = np.log(y[tr] / v[tr])
            for name, X in [
                ("history", baseline),
                ("local", np.c_[baseline, z[:, 56:]]),
                ("cont_local", np.c_[baseline, z[:, 39:]]),
                ("multiscale", np.c_[baseline, z[:, :39]]),
                ("full", np.c_[baseline, z]),
            ]:
                X = (X - X[tr].mean(0)) / X[tr].std(0).clip(1e-6)
                fit = Ridge(alpha=100.0).fit(X[tr], target)
                bias = np.exp(target - fit.predict(X[tr])).mean()
                ratio = y[te] / (v[te] * np.exp(fit.predict(X[te])) * bias)
                r[name] = ratio - np.log(ratio) - 1
            results.append(r)
    df = pd.concat(results)
    stats = []
    for flag, g in df.groupby("filter"):
        for name, sub in [
            ("pooled", g),
            *g.groupby("year"),
            *g.groupby("panel"),
            *g.groupby("venue"),
        ]:
            p = (
                sub.groupby([sub.end.dt.to_period("M"), "asset"])[
                    ["history", "local", "cont_local", "multiscale", "full"]
                ]
                .mean()
                .groupby(level=0)
                .mean()
            )
            n = len(p)
            rng = np.random.default_rng(122)
            ix = (
                (rng.integers(n, size=(5000, (n + 5) // 6, 1)) + np.arange(6)) % n
            ).reshape(5000, -1)[:, :n]
            for lab in p:
                delta = p[lab] - p.history
                lo, hi = np.quantile(delta.values[ix].mean(1), [0.025, 0.975])
                stats.append(
                    dict(
                        sample=flag,
                        group=name,
                        n=len(sub),
                        assets=sub.asset.nunique(),
                        months=n,
                        model=lab,
                        qlike=p[lab].mean(),
                        delta=delta.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    a = pd.DataFrame(stats)
    a.to_csv(out / "rolling.csv", index=False)
    print(a[a.group == "pooled"].to_string(index=False))
    df.to_csv(out / "rolling_losses.csv", index=False)


def features(x):
    return np.vstack(
        [
            w.cat(w.apply(w.blocks(v, 3, False), params), "MSCL")
            for v in np.array_split(x, 1 + len(x) // 512)
        ]
    )


def windows(d):
    rows = []
    X = []
    issues = []
    for k, g in d.groupby("asset"):
        a = g.r.to_numpy()
        t = g.date.to_numpy()
        bad = (np.abs(a) > 0.4) | np.r_[False, np.diff(t) > np.timedelta64(15, "D")]
        for i in np.flatnonzero(bad):
            issues.append(
                dict(
                    asset=k,
                    date=t[i],
                    gap_days=(
                        int((t[i] - t[i - 1]) / np.timedelta64(1, "D")) if i else 0
                    ),
                    log_return=a[i],
                )
            )
        e = np.arange(len(a) - 1, 189, -16)[::-1]
        past = sliding_window_view(a, 191)[e - 190]
        sd = past[:, :63].std(1, ddof=1)
        assert sd.min() > 1e-8 and past[:, 63:].std(1).min() > 1e-8
        X.append(past[:, 63:] / sd[:, None])
        r = pd.DataFrame(
            dict(
                asset=k,
                venue=g.venue.iloc[0],
                panel=g.panel.iloc[0],
                start=t[e - 190],
                end=t[e],
                sd=sd,
                flagged=sliding_window_view(bad, 191)[e - 190].any(1),
            )
        )
        j = e[e + 5 < len(t)]
        r.loc[: len(j) - 1, "target_end"] = t[j + 5]
        r.loc[: len(j) - 1, "y"] = np.mean(
            sliding_window_view(a, 5)[j + 1] ** 2, axis=1
        )
        r.loc[: len(j) - 1, "bad_y"] = (
            sliding_window_view(bad, 5)[j + 1].any(1).astype(int)
        )
        for h in (5, 21, 63, 128):
            r["v" + str(h)] = np.mean(past[:, -h:] ** 2, axis=1)
        rows.append(r)
    pd.DataFrame(issues).to_csv(out / "issues.csv", index=False)
    return pd.concat(rows, ignore_index=True), np.vstack(X)


def evaluate(m, x, z, centers, cut):
    d = cdist(z, centers)
    y = m["P"] = d.argmin(1)
    m["distance"] = d.min(1)
    m["inside"] = m.distance <= cut[y]
    m["net"] = x.sum(1)
    m["scale"] = x.std(1)
    m["absacf1"] = w.corr(abs(x[:, :-1]), abs(x[:, 1:]))
    m["late_early"] = x[:, -42:].std(1) / x[:, :42].std(1)
    rng = np.random.default_rng(233)
    u = features(rng.permuted(x, axis=1))
    a = cdist(u, centers)
    m["shuffle_P"] = a.argmin(1)
    m["shuffle_inside"] = a.min(1) <= cut[a.argmin(1)]
    m["same"] = m.shuffle_P == y
    groups = []
    for tag, mask in [
        ("all", m.asset.notna()),
        ("clean", ~m.flagged),
        ("core", ~m.flagged & (m.panel == "core")),
        ("extra", ~m.flagged & (m.panel == "extra")),
        ("CN", ~m.flagged & (m.venue == "CN")),
        ("US", ~m.flagged & (m.venue == "US")),
        ("post23", ~m.flagged & (m.start >= "2024")),
        ("pre16", ~m.flagged & (m.end < "2016")),
    ]:
        sub = m[mask]
        b = sub.groupby("P").agg(
            n=("asset", "size"),
            assets=("asset", "nunique"),
            within=("inside", "mean"),
            net=("net", "median"),
            scale=("scale", "median"),
            absacf1=("absacf1", "median"),
            late_early=("late_early", "median"),
            unchanged=("same", "mean"),
        )
        b["group"] = tag
        b["share"] = b.n / len(sub)
        b["share_shuffle"] = sub.shuffle_P.value_counts(normalize=True)
        groups.append(b)
        print(
            tag,
            len(sub),
            sub.asset.nunique(),
            sub.inside.mean(),
            sub.shuffle_inside.mean(),
            sub.same.mean(),
            flush=True,
        )
    pd.concat(groups).to_csv(out / "profiles.csv")
    m.to_csv(out / "windows.csv", index=False)
    # Refit on historical periods of other instruments. Same transform, K and trim rate.
    refits = []
    from scipy.spatial import cKDTree

    for a, b in [(1997, 2007), (2007, 2016), (2016, 2021), (2021, 2024)]:
        sel = (m.start >= str(a)) & (m.end < str(b)) & ~m.flagged & (m.panel == "extra")
        test = (m.start >= "2024") & ~m.flagged
        v = z[sel]
        dist = cKDTree(v).query(v, k=21)[0][:, -1]
        keep = v[dist <= np.quantile(dist, 0.85)]
        for seed in (44, 71, 93):
            model = KMeans(n_clusters=6, n_init=30, random_state=seed).fit(keep)
            q = model.predict(z[test])
            refits.append(
                dict(
                    first=a,
                    until=b,
                    n=len(v),
                    assets=m[sel].asset.nunique(),
                    test=test.sum(),
                    seed=seed,
                    ari=adjusted_rand_score(y[test], q),
                )
            )
    pd.DataFrame(refits).to_csv(out / "refits.csv", index=False)


def forecast(m, z):
    # No optimization on the evaluation slice. Positive variance forecast via log-link and train residual correction.
    m = m.copy()
    good = (m.y > 0) & (m.bad_y == 0) & ~m.flagged
    tr = good & (m.target_end < "2024-01-01")
    te = good & (m.start >= "2024-01-01")
    v = m.v21.values
    y = m.y.values
    b = np.log(m[["v5", "v21", "v63", "v128"]].to_numpy().clip(1e-12))
    features = {
        "history": b,
        "local": np.c_[b, z[:, 56:]],
        "cont_local": np.c_[b, z[:, 39:]],
        "multiscale": np.c_[b, z[:, :39]],
        "full": np.c_[b, z],
        "full_P": np.c_[b, z, np.eye(6)[m.P]],
    }
    r = m.loc[te, ["venue", "panel", "asset", "end", "target_end", "y"]].copy()
    print(
        "train/test",
        tr.sum(),
        te.sum(),
        m[tr].asset.nunique(),
        m[te].asset.nunique(),
        flush=True,
    )

    def loss(h):
        u = y[te] / h
        return u - np.log(u) - 1

    r["naive21"] = loss(v[te])
    for label, X in features.items():
        X = (X - X[tr].mean(0)) / X[tr].std(0).clip(1e-6)
        target = np.log(y[tr] / v[tr])
        fit = Ridge(alpha=100.0).fit(X[tr], target)
        bias = np.exp(target - fit.predict(X[tr])).mean()
        r[label] = loss(v[te] * np.exp(fit.predict(X[te])) * bias)
    r.to_csv(out / "forecast_losses.csv", index=False)
    stats = []
    for name, sub in [("all", r), *r.groupby("venue"), *r.groupby("panel")]:
        cols = ["naive21"] + list(features)
        p = (
            sub.groupby([sub.end.dt.to_period("M"), "asset"])[cols]
            .mean()
            .groupby(level=0)
            .mean()
        )
        n = len(p)
        rng = np.random.default_rng(332)
        ix = (
            (rng.integers(n, size=(5000, (n + 2) // 3, 1)) + np.arange(3)) % n
        ).reshape(5000, -1)[:, :n]
        for label in cols:
            for ref in ["history", "cont_local", "full"]:
                delta = p[label] - p[ref]
                lo, hi = np.quantile(delta.values[ix].mean(1), [0.025, 0.975])
                stats.append(
                    dict(
                        group=name,
                        n=len(sub),
                        assets=sub.asset.nunique(),
                        months=n,
                        model=label,
                        qlike=p[label].mean(),
                        ref=ref,
                        delta=delta.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    df = pd.DataFrame(stats)
    df.to_csv(out / "forecast.csv", index=False)
    print(df.query('group=="all" and ref=="full"').to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        params = dict(np.load(w.R / "model128.npz"))
        c = np.load(w.R / "supported.npz")["centers"]
        old = pd.read_csv(w.R / "members.csv")
        raw = np.load(w.R / "series.npz")["x128"]
        dist = cdist(features(raw), c)
        assert (dist.argmin(1) == old.P).all()
        cut = np.array(
            [
                np.quantile(dist[(old.P == j) & old.fit_center, j], 0.95)
                for j in range(6)
            ]
        )
        print("replay", len(old), "cut", cut, flush=True)
        panel = collect()
        frame, x = windows(panel)
        print(frame.shape, frame.flagged.sum(), flush=True)
        parts = [w.blocks(v, 3, False) for v in np.array_split(x, 1 + len(x) // 512)]
        raw = np.vstack([w.cat(b, "MSCL") for b in parts])
        z = np.vstack([w.cat(w.apply(b, params), "MSCL") for b in parts])
        rolling(frame, raw)
        evaluate(frame, x, z, c, cut)
        forecast(frame, z)
