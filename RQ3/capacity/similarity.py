from pathlib import Path
import sys

S = Path(__file__).resolve().parent
sys.path.insert(0, str(S.parent / "pilot"))
from common import *

F = S.parents[1] / "outputs" / "audit"
from quality import feats, distances, scale
from scipy.stats import spearmanr, rankdata

groups = ["tails", "temporal", "financial", "conditional", "scales", "events"]
sizes = np.array([3, 3, 4, 3, 4, 5])
models = methods[1:] + extras


def weights():
    v = pd.read_csv(P / "performance.csv")
    v = v.query(
        "schedule=='rolling' and arch=='transformer' and experiment==25 and method=='real'"
    )
    n = v.set_index("group").loc[G, "n"]
    return n / n.sum()


def agg():
    F.mkdir(exist_ok=True, parents=True)
    raw = pd.read_csv(P / "properties.csv")
    reported = pd.read_csv(P / "quality.csv")
    cols = list(raw.columns[5:])
    assert len(cols) == sizes.sum() == 22
    audit = []
    for g, ix in zip(groups, np.split(np.arange(22), np.cumsum(sizes)[:-1])):
        arr = raw.iloc[:, ix + 5].mean(1)
        np.testing.assert_allclose(arr, reported[g])
        for j in ix:
            audit.append([cols[j], g, 1 / 6 / len(ix)])
    pd.DataFrame(audit, columns=["property", "group", "weight"]).to_csv(
        F / "weights22.csv", index=False
    )
    W = weights()
    c = reported.groupby(["method", "domain"])[groups].mean()
    a = c.mul(W, axis=0, level="domain").groupby(level="method").sum()
    q = (
        pd.read_csv(P / "quality_weighted.csv")
        .query("schedule=='rolling'")
        .set_index("method")
    )
    np.testing.assert_allclose(1 / (1 + a.mean(1)), q.loc[a.index, "similarity"])
    z = a.loc[models]
    cases = {
        "original": z.mean(1),
        "equal22": z @ sizes / 22,
        "equal_markets": c.groupby(level="method").mean().loc[models].mean(1),
        "holdout_tickers": q.loc[models, "gap_hold"],
    }
    for g in groups:
        cases["without_" + g] = z.drop(columns=g).mean(axis=1)
    for dom in G:
        cases[dom] = c.xs(dom, level="domain").loc[models].mean(1)
    D = pd.DataFrame(cases)
    scores = 1 / (1 + D)
    scores.to_csv(F / "sensitivity.csv", index_label="method")
    print(
        "References",
        q.loc[
            ["real_split", "real_train"], ["similarity", "gap", "gap_hold"]
        ].to_string(),
    )
    rng = np.random.default_rng(182)
    u = rng.dirichlet(np.ones(6), size=10000)
    rank = rankdata(u @ z.values.T, axis=1)
    df = pd.DataFrame(
        dict(
            score=scores.original,
            rank=scores.original.rank(ascending=False),
            equal22=scores.equal22.rank(ascending=False),
            equal_markets=scores.equal_markets.rank(ascending=False),
            winner=(rank == 1).mean(0),
            top3=(rank <= 3).mean(0),
            r05=np.percentile(rank, 5, axis=0),
            median=np.median(rank, axis=0),
            r95=np.percentile(rank, 95, axis=0),
        )
    ).sort_values("rank")
    df.to_csv(F / "rank_sensitivity.csv", index_label="method")
    rows = []
    for k in scores:
        col = scores[k]
        rows.append(
            [k, col.idxmax(), col.max(), spearmanr(col, scores.original).statistic]
        )
    pd.DataFrame(rows, columns=["scheme", "winner", "similarity", "rho_rank"]).to_csv(
        F / "schemes.csv", index=False
    )
    print(df.round(4))
    print(pd.DataFrame(rows).round(4))
    np.savez_compressed(
        F / "weight_draws.npz", weights=u, ranks=rank, models=np.array(models)
    )


def references():
    m, x = source()
    W = weights()
    rows = []
    for dom in G:
        tr = m.train & m.domain.eq(dom)
        va = m.quality & m.domain.eq(dom)
        val = m[va].reset_index(drop=True)
        ref = feats(x[va])
        sc = scale(feats(x[tr]))
        keys = val.key.unique()

        def subset(ix):
            return {g: {k: v[ix] for k, v in f.items()} for g, f in ref.items()}

        def test(kind, i, a, b):
            vals, _ = distances(subset(a), subset(b), sc)
            rows.append(
                [
                    dom,
                    kind,
                    i,
                    np.sum(a),
                    np.sum(b),
                    np.mean(list(vals.values())),
                    *vals.values(),
                ]
            )

        for i in range(40):
            rng = np.random.default_rng(839 + i)
            a = val.key.isin(rng.choice(keys, len(keys) // 2, replace=False)).values
            test("ticker_halves", i, a, ~a)
            early = val.end.values < 20220101
            late = val.scale_start.values >= 20230101
            assert (early & late).sum() == 0
            test("ticker_and_period", i, a & early, (~a) & late)
        test("time_2021_2023", 0, early, late)
        test("ticker_hold", 0, val.hold.values, ~val.hold.values)
    res = pd.DataFrame(
        rows, columns=["domain", "ref", "iteration", "n1", "n2", "D", *groups]
    )
    res.to_csv(F / "real_references.csv", index=False)
    res["weighted"] = res.D * res.domain.map(W)
    scores = 1 / (1 + res.groupby(["ref", "iteration"]).weighted.sum())
    r = scores.groupby("ref").agg(["mean", "min", "max"])
    print(r)
    r.to_csv(F / "reference_summary.csv")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Audit 22 descriptors and 10,000 alternative group weights."
    )
    parser.add_argument(
        "--real-windows",
        action="store_true",
        help="Also recompute split controls from privately supplied windows.",
    )
    args = parser.parse_args()
    agg()
    if args.real_windows:
        references()
