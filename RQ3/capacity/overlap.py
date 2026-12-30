"""Measure statistical dependence between the 22 diagnostics and the 62 calibration coordinates."""

from similarity import *
from features import w
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


def main():
    F.mkdir(exist_ok=True, parents=True)
    m, x = source()
    a = np.load(data.cache / "features.npz")["real"]
    t = m.train.to_numpy()
    val = m.quality.to_numpy()
    b = feats(x[t | val])
    y = np.array([v for row in b.values() for v in row.values()]).T
    zr = a[t | val]
    tr = t[t | val]
    cap = zr[tr].mean(0)
    scales = zr[tr].std(0).clip(1e-6)
    z = np.clip((zr - cap) / scales, -5, 5)
    r = w.views(normalize(x[:6]), 3, 32)
    labels = (
        list(r["mra"][1])
        + list(r["ss"][1])
        + list(w.cont(normalize(x[:6])).columns)
        + ["sum", "sd", "max", "min", "drawdown", "drawup"]
    )
    assert len(labels) == 62
    names = [k for row in b.values() for k in row]
    tab = pd.read_csv(S / "weights22.csv").set_index("property").loc[names]
    for name, idx in [
        ("MRA", slice(0, 16)),
        ("SS", slice(16, 39)),
        ("Cont", slice(39, 56)),
        ("Local", slice(56, 62)),
        ("all", slice(None)),
    ]:
        model = Ridge(alpha=1.0).fit(z[tr, idx], y[tr])
        pred = model.predict(z[~tr, idx])
        tab["R2_" + name] = r2_score(y[~tr], pred, multioutput="raw_values")
    a = z[~tr]
    v = y[~tr]
    corr = np.corrcoef(np.hstack([a, v]).T)[:62, 62:]
    cols = abs(corr).argmax(0)
    tab["strongest"] = [labels[i] for i in cols]
    tab["corr"] = corr[cols, np.arange(len(cols))]
    tab.to_csv(F / "overlap.csv")
    print(tab[["R2_all", "strongest", "corr"]].round(3).to_string())
    dep = tab.R2_all >= 0.5
    print("R2>=0.5", dep.sum())
    d = pd.read_csv(P / "properties.csv").groupby(["method", "domain"])[names].mean()
    d = (
        d.mul(weights(), axis=0, level="domain")
        .groupby(level="method")
        .sum()
        .loc[models]
    )
    kept = tab[~dep]
    alt = d[kept.index].T.groupby(kept.group).mean().mean(0)
    print("retained", kept.groupby("group").size())
    (1 / (1 + alt)).rename("reduced_similarity").sort_values(ascending=False).to_csv(
        F / "low_overlap.csv"
    )


if __name__ == "__main__":
    main()
