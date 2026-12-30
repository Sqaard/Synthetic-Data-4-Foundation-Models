from features import *
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import Ridge
from itertools import combinations


def load():
    m = pd.read_csv(D / "windows.csv")
    a = np.load(cache / "features.npz")
    return m, a["real"], a["matched"]


def ci(x, block=6):
    a = x.groupby(["month", "key"]).value.mean().groupby(level=0).mean().to_numpy()
    n = len(a)
    if not n:
        return np.nan, np.nan, np.nan, 0
    if n <= block:
        return a.mean(), np.nan, np.nan, n
    rng = np.random.default_rng(762)
    ix = (
        (rng.integers(n, size=(2500, (n + block - 1) // block, 1)) + np.arange(block))
        % n
    ).reshape(2500, -1)[:, :n]
    return a.mean(), *np.quantile(a[ix].mean(1), [0.025, 0.975]), n


def groups(m):
    for tag, s in [
        ("all", m.key.notna()),
        ("US", m.domain == "US"),
        ("CN", m.domain == "CN"),
        ("ETF", m.domain.str.startswith("ETF")),
        ("ETF_US", m.domain == "ETF_US"),
        ("ETF_CN", m.domain == "ETF_CN"),
    ]:
        if s.any():
            yield tag, s.to_numpy()


def masks(m):
    for tag, s in [
        ("val", m.split == "val"),
        ("test", m.split == "test"),
        ("test_hold", (m.split == "test") & m.hold),
        ("test_members", (m.split == "test") & m.pit & ~m.conflict),
        ("test_clean", (m.split == "test") & ~m.conflict),
    ]:
        if s.any():
            yield tag, s.to_numpy()


def profiles(m, z, a):
    orig = pd.read_csv(w.R / "members.csv")
    cdist0 = cdist(old(raw(np.load(w.R / "series.npz")["x128"])), C)
    assert np.equal(cdist0.argmin(1), orig.P).all()
    cut = np.array(
        [
            np.quantile(cdist0[(orig.P == j) & orig.fit_center, j], 0.95)
            for j in range(6)
        ]
    )
    d = cdist(old(z), C)
    m["P"] = d.argmin(1)
    m["distance"] = d.min(1)
    m["inside"] = m.distance <= cut[m.P]
    m["matched"] = labels(a)
    m["changed"] = np.load(cache / "features.npz")["changed"]
    te = m.split != "dev"
    ids = np.flatnonzero(te)
    for name in ["iid", "block", "gjr"]:
        r = np.load(cache / (name + ".npy"))
        m.loc[ids, name] = labels(r)
        p = cdist(old(r), C)
        m.loc[ids, name + "_inside"] = p.min(1) <= cut[p.argmin(1)]
    p = cdist(old(a), C)
    m["matched_inside"] = p.min(1) <= cut[p.argmin(1)]
    paths = np.load(cache / "paths.npy", mmap_mode="r")[:, 63:]
    m["ratio"] = paths[:, -42:].std(1) / paths[:, :42].std(1).clip(1e-9)
    m["net"] = z[:, 56]
    m["vol"] = z[:, 57]
    m["abs_acf"] = z[:, 47]
    m["month"] = m.end // 100
    out(m, "assignments")
    res = []
    for split, s in [("all", np.ones(len(m), bool)), *masks(m)]:
        for dom, g in groups(m):
            df = m[s & g]
            if not len(df):
                continue
            for j in range(6):
                r = df[df.P == j]
                rec = dict(
                    split=split,
                    domain=dom,
                    P=j,
                    N=len(df),
                    n=len(r),
                    assets=r.key.nunique(),
                    share=len(r) / len(df),
                    inside=r.inside.mean(),
                    preserved=(r.matched == j).mean(),
                    net=r.net.median(),
                    scale=r.vol.median(),
                    absacf=r.abs_acf.median(),
                    ratio=r.ratio.median(),
                )
                for field in (
                    ["matched"]
                    if split == "all"
                    else ["iid", "matched", "block", "gjr"]
                ):
                    rec[field] = (df[field] == j).mean()
                res.append(rec)
    out(res, "profiles")
    rs = []
    for split, s in masks(m):
        for dom, g in groups(m):
            df = m[s & g]
            if not len(df):
                continue
            for name in ["iid", "matched", "block", "gjr"]:
                p = np.bincount(df.P, minlength=6) / len(df)
                q = np.bincount(df[name].astype(int), minlength=6) / len(df)
                rs.append(
                    dict(
                        split=split,
                        domain=dom,
                        control=name,
                        tv=0.5 * abs(p - q).sum(),
                        real_inside=df.inside.mean(),
                        control_inside=df[name + "_inside"].mean(),
                        same=(df.P == df[name]).mean(),
                    )
                )
    out(rs, "nulls")


def fitting(m, z):
    tr = ((m.split == "dev") & ~m.hold).to_numpy()
    te = (m.split == "test").to_numpy()
    origin = m.P.values[te]
    results = []
    pairs = []
    aligned = []
    for tag, group in groups(m):
        if tag.startswith("ETF_"):
            continue
        tr0 = tr & group
        x = z[tr0]
        u = np.clip((z - x.mean(0)) / x.std(0).clip(1e-6), -5, 5) / np.sqrt(
            np.repeat([16, 23, 17, 6], [16, 23, 17, 6])
        )
        x = np.ascontiguousarray(u[tr0])
        print("fit", tag, len(x), flush=True)
        nn = NearestNeighbors(n_neighbors=21, algorithm="brute").fit(x)
        rad = np.concatenate(
            [nn.kneighbors(v)[0][:, -1] for v in np.array_split(x, 1 + len(x) // 1500)]
        )
        train_u = u[te]
        for trim in [0, 0.15]:
            keep = rad <= np.quantile(rad, 1 - trim)
            for k in [4, 6, 8, 10]:
                fits = []
                for seed in [44, 71, 93]:
                    f = KMeans(
                        n_clusters=k, n_init=5, max_iter=100, random_state=seed
                    ).fit(x[keep])
                    q = f.predict(train_u)
                    ds = f.transform(x[keep]).min(1)
                    cut = np.array(
                        [np.quantile(ds[f.labels_ == j], 0.95) for j in range(k)]
                    )
                    ins = f.transform(train_u).min(1) <= cut[q]
                    fits.append(q)
                    for target, mask in groups(m[te]):
                        if target.startswith("ETF_"):
                            continue
                        a = origin[mask]
                        b = q[mask]
                        rec = dict(
                            train=tag,
                            test=target,
                            K=k,
                            trim=trim,
                            seed=seed,
                            n_train=keep.sum(),
                            n_test=len(a),
                        )
                        results.append(
                            dict(
                                **rec,
                                ARI=adjusted_rand_score(a, b),
                                NMI=normalized_mutual_info_score(a, b),
                                coverage=ins[mask].mean(),
                                min_share=np.bincount(b, minlength=k).min() / len(b),
                            )
                        )
                        if k == 6:
                            h = np.bincount(a * 6 + b, minlength=36).reshape(6, 6)
                            rows, cols = linear_sum_assignment(-h)
                            for j, i in zip(rows, cols):
                                aligned.append(
                                    dict(
                                        **rec,
                                        P=j,
                                        aligned=i,
                                        jaccard=h[j, i]
                                        / max(1, h[j].sum() + h[:, i].sum() - h[j, i]),
                                    )
                                )
                for i, j in combinations(range(3), 2):
                    pairs.append(
                        dict(
                            train=tag,
                            K=k,
                            trim=trim,
                            s1=i,
                            s2=j,
                            ARI=adjusted_rand_score(fits[i], fits[j]),
                        )
                    )
        out(results, "refits")
        out(pairs, "seed_stability")
        out(aligned, "alignment")


def score(m, z, a):
    rs = []
    tests = []
    preds = []
    q = m.split.ne("dev").to_numpy()
    tr = ((m.split == "dev") & ~m.hold).to_numpy()
    keys = {
        "local": slice(56, None),
        "cont": slice(39, 56),
        "MS": slice(0, 39),
        "MSL": np.r_[0:39, 56:62],
        "full": slice(None),
    }
    for group, g in groups(m):
        if group not in ["all", "US", "CN", "ETF"]:
            continue
        train = tr & g
        test = m[q].copy()
        views = keys if group == "all" else {"full": slice(None)}
        for name, ix in views.items():
            x = z[:, ix]
            y = a[:, ix]
            f = ExtraTreesClassifier(
                n_estimators=80, min_samples_leaf=6, random_state=73, n_jobs=3
            )
            f.fit(np.vstack([x[train], y[train]]), np.repeat([1, 0], train.sum()))
            p, b = [f.predict_proba(v[q])[:, 1] for v in [x, y]]
            test[name] = (p > b) + 0.5 * (p == b)
        if group == "all":
            test["add_C"] = test.full - test.MSL
            test["add_MSL"] = test.full - test.cont
            test["add_CL"] = test.full - test.MS
            out(
                test[
                    [
                        "key",
                        "start",
                        "end",
                        "split",
                        "hold",
                        *keys,
                        "add_C",
                        "add_MSL",
                        "add_CL",
                    ]
                ],
                "order_pairs",
            )
        for split, s in masks(test):
            for dom, h in groups(test):
                tmp = test[s & h]
                if tmp.empty:
                    continue
                for name in list(views) + (
                    ["add_C", "add_MSL", "add_CL"] if group == "all" else []
                ):
                    mean, lo, hi, n = ci(tmp.assign(value=tmp[name]))
                    rs.append(
                        dict(
                            train=group,
                            test=dom,
                            split=split,
                            block=name,
                            n=len(tmp),
                            months=n,
                            mean=mean,
                            lo=lo,
                            hi=hi,
                            unweighted=tmp[name].mean(),
                        )
                    )
        print("order", group, flush=True)
        out(rs, "order")


def utility(m, z):
    x = np.load(cache / "paths.npy", mmap_mode="r")[:, 63:]
    base = np.column_stack(
        [np.log((x[:, -j:] ** 2).mean(1).clip(1e-12)) for j in [5, 21, 63, 128]]
    )
    y = m.future_var.values
    tr = ((m.split == "dev") & ~m.hold & (y > 0)).values
    te = ((m.split == "test") & (y > 0)).values
    scale = np.exp(base[:, 1])
    train = np.log(y[tr] / scale[tr])
    u = np.clip((z - z[tr].mean(0)) / z[tr].std(0).clip(1e-6), -5, 5)
    tab = m[te].copy()
    cols = {
        "history": base,
        "MS": np.c_[base, u[:, :39]],
        "full": np.c_[base, u],
        "fullP": np.c_[base, u, np.eye(6)[m.P]],
    }
    for k, v in cols.items():
        v = (v - v[tr].mean(0)) / v[tr].std(0).clip(1e-6)
        f = Ridge(alpha=100.0).fit(v[tr], train)
        h = (
            scale[te]
            * np.exp(f.predict(v[te]))
            * np.exp(train - f.predict(v[tr])).mean()
        )
        r = y[te] / h
        tab[k] = r - np.log(r) - 1
    rs = []
    for split, s in masks(tab):
        for dom, g in groups(tab):
            sub = tab[s & g]
            if sub.empty:
                continue
            for k in cols:
                ref = "full" if k == "fullP" else "history"
                mean, lo, hi, n = ci(sub.assign(value=sub[k] - sub[ref]))
                rs.append(
                    dict(
                        split=split,
                        domain=dom,
                        n=len(sub),
                        model=k,
                        ref=ref,
                        QLIKE=ci(sub.assign(value=sub[k]))[0],
                        delta=mean,
                        lo=lo,
                        hi=hi,
                    )
                )
    out(rs, "utility")
    out(tab[["key", "end", "hold", "pit", *cols]], "utility_cases")


if __name__ == "__main__":
    m, z, a = load()
    if sys.argv[-1] == "cluster":
        m["P"] = labels(z)
        with threadpool_limits(limits=3):
            fitting(m, z)
    else:
        profiles(m, z, a)
        utility(m, z)
        score(m, z, a)
