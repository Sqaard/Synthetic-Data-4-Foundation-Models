from event import *
from sklearn.ensemble import ExtraTreesClassifier


def check_order():
    from pattern import load

    m, z, a = load()
    tr = (m.split == "dev") & ~m.hold
    f = ExtraTreesClassifier(
        n_estimators=80, min_samples_leaf=6, random_state=73, n_jobs=3
    )
    f.fit(np.vstack([z[tr], a[tr]]), np.repeat([1, 0], tr.sum()))
    x = np.load(cache / "paths.npy", mmap_mode="r")[m.split.eq("test")]
    x = x[:, 63:] / x[:, :63].std(1, ddof=1)[:, None]
    test = m[m.split == "test"].copy()
    test["month"] = test.end // 100
    r = []
    for variant in ["iid", "real"]:
        for seed in [241, 335, 819]:
            v = (
                x
                if variant == "real"
                else np.random.default_rng(seed + 19).permuted(x, axis=1)
            )
            p, b = raw(v), raw(perm(v, seed))
            b[:, 56:] = p[:, 56:]
            b[:, 39:46] = p[:, 39:46]
            y, u = [f.predict_proba(q)[:, 1] for q in [p, b]]
            score = (y > u) + 0.5 * (y == u)
            for dom, g in groups(test):
                mean, lo, hi, n = ci(test[g].assign(value=score[g]))
                r.append(
                    dict(
                        domain=dom,
                        variant=variant,
                        seed=seed,
                        score=mean,
                        lo=lo,
                        hi=hi,
                        n=n,
                        unweighted=score[g].mean(),
                    )
                )
        out(r, "order_negative")


if __name__ == "__main__":
    check_order()
