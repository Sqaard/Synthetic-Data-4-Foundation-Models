from event import *
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import Ridge
from pattern import load


def main():
    m, x = paths()
    # How much of the profile is represented by simple descriptors?
    a = np.abs(x)
    t = a.argmax(1)
    v = np.column_stack([x[:, j : j + 32].std(1) for j in range(0, 128, 32)])
    peak = np.column_stack([a.max(1), t, a.max(1) / a.mean(1), x[np.arange(len(x)), t]])
    u = np.column_stack([v, x.sum(1), x.std(1), m.abs_acf])
    tr = (m.split == "dev") & ~m.hold
    te = m.split == "test"
    q = m[te].copy()
    rs = []
    for name, arr in [
        ("peak", peak),
        ("scale_net_acf", u),
        ("combined", np.c_[u, peak]),
    ]:
        f = ExtraTreesClassifier(
            n_estimators=80, min_samples_leaf=8, random_state=84, n_jobs=3
        )
        f.fit(arr[tr], m.P[tr])
        pr = f.predict_proba(arr[te])
        for split, s in masks(q):
            for dom, g in groups(q):
                ok = s & g
                for j in range(6):
                    y = q.P.values[ok] == j
                    if min(y.sum(), (~y).sum()) < 2:
                        continue
                    rs.append(
                        dict(
                            split=split,
                            domain=dom,
                            features=name,
                            P=j,
                            n=len(y),
                            share=y.mean(),
                            AUROC=roc_auc_score(y, pr[ok, j]),
                            AP=average_precision_score(y, pr[ok, j]),
                        )
                    )
        print(name, flush=True)
    out(rs, "explain")
    # Compare numerical screens with simple historical controls for future risk and return.
    e = pd.read_csv(D / "events.csv")
    w = pd.read_csv(D / "screen_cases.csv")
    assert e[["key", "end"]].equals(w[["key", "end"]]) and m[["key", "end"]].equals(
        e[["key", "end"]]
    )
    scores = w[
        ["direction", "reversal", "memory", "shock", "drawdown", "leverage", "variance"]
    ].values
    baseline = np.column_stack(
        [
            np.log((x[:, -h:] ** 2).mean(1).clip(1e-10) * m.sd**2)
            for h in [5, 21, 63, 128]
        ]
    )
    base = np.c_[baseline, np.clip(x.sum(1), -40, 40), np.clip(peak[:, 2], 0, 40)]
    model = {
        "base": base,
        "plus_scan": np.c_[base, e.contrast, e.event.values * 1.0],
        "plus_seven": np.c_[base, scores],
        "plus_P4": np.c_[base, 1.0 * m.P.eq(4)],
        "joint": np.c_[base, e.contrast, scores, np.eye(6)[m.P]],
    }
    rows = []
    for task in ["risk", "return"]:
        target = m.future_var.values if task == "risk" else m.future_sum.values
        valid = np.isfinite(target) & (m.future_var.values > 0)
        tr0 = tr & valid
        scale = np.exp(baseline[:, 1])
        y = (
            np.log(target[tr0] / scale[tr0])
            if task == "risk"
            else target[tr0] / np.sqrt(20 * scale[tr0])
        )
        for split0 in ["val", "test"]:
            test = (m.split == split0) & valid
            val = m[test].copy()
            for name, features in model.items():
                a = (features - features[tr0].mean(0)) / features[tr0].std(0).clip(1e-6)
                fit = Ridge(alpha=100).fit(a[tr0], y)
                pred = fit.predict(a[test])
                if task == "risk":
                    pred = (
                        np.exp(pred)
                        * np.exp(y - fit.predict(a[tr0])).mean()
                        * scale[test]
                    )
                    r = target[test] / pred
                    val[name] = r - np.log(r) - 1
                else:
                    val[name] = (target[test] / np.sqrt(20 * scale[test]) - pred) ** 2
                    val["zero"] = (target[test] / np.sqrt(20 * scale[test])) ** 2
            out(
                val[
                    ["key", "end", "hold", "pit", *model]
                    + (["zero"] if task == "return" else [])
                ],
                "forward_" + task + "_" + split0,
            )
            for split, s in masks(val):
                for dom, g in groups(val):
                    b = val[s & g]
                    if len(b) < 2:
                        continue
                    for name in [*model] + (["zero"] if task == "return" else []):
                        v, l, h, n = ci(b.assign(value=b[name] - b.base))
                        rows.append(
                            dict(
                                task=task,
                                split=split,
                                domain=dom,
                                n=len(b),
                                model=name,
                                loss=ci(b.assign(value=b[name]))[0],
                                delta=v,
                                lo=l,
                                hi=h,
                            )
                        )
    out(rows, "consequences")


if __name__ == "__main__":
    main()
