"""Resampling intervals simultaneous over the 14 x 2 main comparisons within each schedule."""

from evaluate import *


def main():
    rows = []
    rhos = []
    m, x = source()
    for schedule, dx in [
        ("original", m[m["eval"]].reset_index(drop=True)),
        ("rolling", pd.read_csv(C / "rolling.csv")),
    ]:
        for block in (3, 6):
            mo, w = mweights(dx, block)
            simulated = []
            est = []
            labels = []
            for k in methods + extras:
                dose = 0 if k == "real" else 25

                def load(s):
                    if schedule == "rolling":
                        return np.load(C / f"roll_transformer_{k}_{dose}_{s}.npy")
                    return np.load(namepath("transformer", k, dose, s))["losses"]

                l = np.stack([load(s)[:, [0, 2]] for s in SEEDS], axis=1).astype(float)
                a = np.zeros((mo.max() + 1, 3, 2))
                np.add.at(a, mo, l)
                agg = w @ a.reshape(-1, 2)
                if k == "real":
                    base = agg
                    ref = a.sum((0, 1))
                    continue
                simulated.append(100 * (1 - agg / base))
                est.extend(100 * (1 - a.sum((0, 1)) / ref))
                labels.extend([(k, "CRPS_bp"), (k, "QLIKE")])
            simulated = np.hstack(simulated)
            est = np.array(est)
            sd = simulated.std(0, ddof=1)
            lim = np.percentile(np.max(abs((simulated - est) / sd), axis=1), 95)
            for (k, col), z, v in zip(labels, est, sd):
                rows.append([schedule, block, k, col, z, z - lim * v, z + lim * v, lim])
        p = pd.read_csv(P / "performance.csv")
        q = pd.read_csv(P / "quality_weighted.csv")
        p = p[
            (p.schedule == schedule)
            & p.arch.eq("transformer")
            & p.experiment.eq(25)
            & p.group.eq("all")
            & p.method.ne("real")
        ].set_index("method")
        q = q[q.schedule == schedule].set_index("method").loc[p.index]
        for subset, ix in [
            ("all14", list(p.index)),
            ("core6", methods[1:]),
            ("all12_no_GP", list(p.index.difference(["kernel", "mixed"]))),
        ]:
            for v in [
                "gap",
                "tails",
                "temporal",
                "financial",
                "conditional",
                "scales",
                "events",
                "spread",
                "near_corr",
                "anycopy16",
            ]:
                z = q.loc[ix, v]
                oriented = (
                    1 / (1 + z) if v not in ("spread", "anycopy16", "near_corr") else z
                )
                for metric in ["CRPS_bp", "QLIKE", "MAE_bp", "risk_MAE_bp"]:
                    rhos.append(
                        [
                            schedule,
                            subset,
                            v,
                            metric,
                            len(ix),
                            spearmanr(oriented, p.loc[ix, metric]).statistic,
                        ]
                    )
    s = pd.DataFrame(
        rows, columns="schedule block method metric gain lo hi critical".split()
    )
    save(s, "simultaneous")
    y = pd.DataFrame(rhos, columns="schedule subset property metric n rho".split())
    save(y, "property_correlations")
    cross = []
    d = pd.read_csv(P / "performance.csv")
    f = (
        pd.read_csv(P / "quality.csv")
        .groupby(["domain", "method"])
        .mean(numeric_only=True)
    )
    weighted = pd.read_csv(P / "quality_weighted.csv")
    for (sch, arch, dose, g), v in d[
        (d.method != "real") & d.group.isin(G + ["all"])
    ].groupby(["schedule", "arch", "experiment", "group"]):
        q = weighted[weighted.schedule == sch].set_index("method")
        z = (q if g == "all" else f.loc[g]).loc[v.method]
        b = v.set_index("method")
        for prop in [
            "gap",
            "tails",
            "temporal",
            "financial",
            "conditional",
            "scales",
            "events",
        ]:
            for metric in ["CRPS_bp", "QLIKE"]:
                panels = [("available", list(z.index)), ("core6", methods[1:])]
                if len(z) > 6:
                    panels.append(
                        (
                            "gjr_family",
                            ["gjr", "mra", "ms", "local", "ss", "cont", "calibrated"],
                        )
                    )
                for label, idx in panels:
                    cross.append(
                        [
                            sch,
                            arch,
                            dose,
                            g,
                            label,
                            len(idx),
                            prop,
                            metric,
                            spearmanr(-z.loc[idx, prop], b.loc[idx, metric]).statistic,
                        ]
                    )
    save(
        pd.DataFrame(
            cross,
            columns="schedule arch experiment group panel n property metric rho".split(),
        ),
        "market_correlations",
    )
    print(s[(s.lo * s.hi) > 0].round(3).to_string(index=False))
    print(
        y.query("schedule=='rolling' and subset=='all14'")
        .pivot(index="property", columns="metric", values="rho")
        .round(3)
    )


if __name__ == "__main__":
    main()
