"""Paired comparisons, common block resampling across all assets and methods."""

from rolling import *
from scipy.stats import spearmanr


def baselines(dx, x):
    _, ty, h = pack(x)
    y = ty.numpy().astype(float)
    z = x[:, 43:171] / h[:, None]
    p = np.zeros(len(z))
    vv = {"RMS128": np.ones(len(y)), "RMS21": (z[:, -21:] ** 2).mean(1).clip(1e-4)}
    fits = pd.read_csv(D / "gjr_fits.csv").set_index("domain")
    a, g, b = fits.loc[dx.domain, ["alpha", "gamma", "beta"]].values.T
    rho = a + g / 2 + b
    u = np.ones(len(y))
    e = u.copy()
    for q in z.T:
        u = 1 - rho + (a + g * (q < 0)) * q * q + b * u
        e = 0.94 * e + 0.06 * q * q
    vv["EWMA94"] = e.clip(1e-4)
    vv["GJRforecast"] = 1 + (u - 1) * np.mean(rho[:, None] ** np.arange(20), axis=1)
    return {k: evaluate(y, h, p, np.sqrt(v), v) for k, v in vv.items()}


def masks(ix):
    return {
        "all": np.ones(len(ix), bool),
        "hold": ix.hold.values,
        "clean_members": (ix.pit & ~ix.conflict).values,
        "no_conflict": ~ix.conflict.values,
        **{k: ix.domain.eq(k).values for k in G},
        **{str(t): ((ix.end // 10000) == t).values for t in [2024, 2025, 2026]},
    }


def mweights(ix, block, count=3000):
    yy = ix.end // 10000
    mm = (ix.end // 100) % 100
    mo = (yy * 12 + mm).to_numpy()
    mo -= mo.min()
    n = mo.max() + 1
    rng = np.random.default_rng(1729)
    draw = (
        rng.integers(n, size=(count, (n + block - 1) // block, 1)) + np.arange(block)
    ) % n
    draw = draw.reshape(count, -1)[:, :n]
    freq = np.zeros((count, n))
    np.add.at(freq, (np.arange(count)[:, None], draw), 1)
    sw = np.zeros((count, 3))
    np.add.at(sw, (np.arange(count)[:, None], rng.integers(3, size=(count, 3))), 1)
    return mo, (freq[:, :, None] * sw[:, None, :]).reshape(count, n * 3)


def panel(which, ix, x):
    rs = runs()
    masks0 = masks(ix)
    meta = []
    baseline = []
    intervals = []
    bydate = []
    paired = []
    for name, l in baselines(ix, x).items():
        assert np.isfinite(l).all()
        for g, b in masks0.items():
            baseline.append(
                dict(
                    schedule=which,
                    method=name,
                    group=g,
                    n=b.sum(),
                    **dict(zip(metrics, l[b].mean(0))),
                )
            )
    resample = {block: mweights(ix, block) for block in (3, 6)}
    mo = resample[6][0]
    for arch, share, subset in [
        ("transformer", 25, methods + extras),
        ("transformer", 50, methods),
        ("gru", 25, methods),
    ]:
        vals = {}
        agg = {}
        bs = {}
        for method in subset:
            dose = 0 if method == "real" else share
            if which == "rolling":
                l = np.stack(
                    [
                        np.load(C / f"roll_{arch}_{method}_{dose}_{s}.npy")
                        for s in SEEDS
                    ],
                    axis=1,
                ).astype(float)
            else:
                l = np.stack(
                    [np.load(namepath(arch, method, dose, s))["losses"] for s in SEEDS],
                    axis=1,
                )
                check = rs.loc[
                    (rs.arch == arch) & (rs.method == method) & (rs.share == dose)
                ].sort_values("seed")
                np.testing.assert_allclose(l.mean(0), check[metrics].values, rtol=1e-7)
            assert np.isfinite(l).all()
            id0 = dict(
                schedule=which, arch=arch, experiment=share, method=method, dose=dose
            )
            for g, b in masks0.items():
                s = l[b].mean(0)
                vals[method, g] = s
                base = vals["real", g]
                meta.append(
                    dict(
                        **id0,
                        group=g,
                        n=b.sum(),
                        assets=ix.key[b].nunique(),
                        **dict(zip(metrics, s.mean(0))),
                        **{
                            "gain_" + k: v
                            for k, v in zip(metrics, 100 * (1 - s.sum(0) / base.sum(0)))
                        },
                        **{"wins_" + k: v for k, v in zip(metrics, (s < base).sum(0))},
                    )
                )
            monthly = np.zeros((mo.max() + 1, 3, len(metrics)))
            np.add.at(monthly, mo, l)
            for month, b in ix.groupby(ix.end // 100).indices.items():
                bydate.append(
                    dict(
                        **id0,
                        month=month,
                        n=len(b),
                        **dict(zip(metrics, l[b].mean((0, 1)))),
                    )
                )
            agg[method] = monthly
            for block, (_, w) in resample.items():
                bs[method, block] = w @ monthly.reshape(-1, len(metrics))
            comps = ["real"] if method != "real" else []
            if method in ["calibrated", "local", "cont", "mra", "ss", "ms"]:
                comps += ["gjr"]
            if method == "independent":
                comps += ["composed"]
            if method in ["calibrated", "composed"]:
                comps += ["stationary"]
            for ref in comps:
                for block in resample:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        draws = 100 * (1 - bs[method, block] / bs[ref, block])
                    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
                    mean = 100 * (1 - monthly.sum((0, 1)) / agg[ref].sum((0, 1)))
                    for k, lv, hv, avg in zip(metrics, lo, hi, mean):
                        intervals.append(
                            dict(
                                **id0,
                                reference=ref,
                                block=block,
                                metric=k,
                                gain=avg,
                                lo=lv,
                                hi=hv,
                            )
                        )
            for j, seed in enumerate(SEEDS):
                paired.append(
                    dict(**id0, seed=seed, **dict(zip(metrics, l[:, j].mean(0))))
                )
    return dict(
        performance=pd.DataFrame(meta),
        baselines=pd.DataFrame(baseline),
        intervals=pd.DataFrame(intervals),
        months=pd.DataFrame(bydate),
        paired=pd.DataFrame(paired),
    )


def fidelity(m):
    a = pd.read_csv(P / "quality.csv")
    flds = [
        "tails",
        "temporal",
        "financial",
        "conditional",
        "scales",
        "events",
        "gap",
        "gap_hold",
        "copy16",
        "anycopy16",
        "spread",
        "near_corr",
        "duplicates",
    ]
    out = []
    for schedule, weights in [
        ("original", m.domain.value_counts(normalize=True)),
        ("rolling", pd.read_csv(C / "rolling.csv").domain.value_counts(normalize=True)),
        ("macro", pd.Series(0.25, index=G)),
    ]:
        for name, b in a.groupby("method"):
            score = b.groupby("domain")[flds].mean().mul(weights, axis=0).sum()
            out.append(
                dict(
                    schedule=schedule,
                    method=name,
                    similarity=1 / (1 + score.gap),
                    **score,
                )
            )
    ans = pd.DataFrame(out).sort_values(["schedule", "gap"])
    save(ans, "quality_weighted")
    return ans


def associations(df, fid):
    rows = []
    for (schedule, arch, ex), t in df[
        (df.group == "all") & (df.method != "real")
    ].groupby(["schedule", "arch", "experiment"]):
        for agg in [schedule, "macro"]:
            a = t.set_index("method").join(
                fid[fid.schedule == agg].set_index("method")[
                    ["similarity", "spread", "anycopy16"]
                ]
            )
            subsets = {
                "core6": methods[1:],
                "core4_no_GP": [k for k in methods[1:] if k not in ["kernel", "mixed"]],
            }
            if len(a) > 6:
                subsets.update(
                    {
                        "all14": list(a.index),
                        "all12_no_GP": list(a.index.difference(["mixed", "kernel"])),
                        "gjr_family": [
                            "gjr",
                            "local",
                            "cont",
                            "mra",
                            "ss",
                            "ms",
                            "calibrated",
                        ],
                    }
                )
            for label, names in subsets.items():
                b = a.loc[names]
                for metric in metrics:
                    corr = lambda v: spearmanr(v.similarity, v[metric]).statistic
                    loo = [corr(b.drop(k)) for k in names]
                    rows.append(
                        dict(
                            schedule=schedule,
                            arch=arch,
                            experiment=ex,
                            weighting=agg,
                            panel=label,
                            metric=metric,
                            n=len(names),
                            rho_similarity_error=corr(b),
                            min_leave_one_out=min(loo),
                            max_leave_one_out=max(loo),
                        )
                    )
    save(rows, "associations")


def main():
    m, x = source()
    orig = m[m["eval"]].reset_index(drop=True)
    a = panel("original", orig, x[m["eval"]])
    b = panel(
        "rolling",
        pd.read_csv(C / "rolling.csv"),
        np.load(C / "rolling.npy", mmap_mode="r"),
    )
    for k in a:
        a[k] = pd.concat([a[k], b[k]], ignore_index=True)
        save(a[k], k)
    f = fidelity(orig)
    associations(a["performance"], f)
    print("Done", len(a["performance"]))


if __name__ == "__main__":
    main()
