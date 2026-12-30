from common import *
from features import raw
from controls import draw
from sklearn.ensemble import ExtraTreesClassifier
from scipy.special import expit
from time import time

views = {
    "Local": np.arange(56, 62),
    "Cont": np.arange(39, 56),
    "MRA": np.arange(16),
    "SS": np.arange(16, 39),
    "MS": np.arange(39),
    "Full": np.arange(62),
}


def pair(x, task, rng, unseen=False):
    n = len(x)
    r = np.arange(n)
    p = np.arange(128)[None, :]
    start = rng.integers(23, 82, n)

    def sin(q):
        return np.sin(2 * np.pi * p / q[:, None] + rng.uniform(0, 2 * np.pi, (n, 1)))

    def norm(v):
        return (v - v.mean(1)[:, None]) / v.std(1).clip(1e-8)[:, None]

    s = x.std(1)[:, None]
    if task == "Shock":
        y = x.copy()
        a = rng.choice([-1, 1], n) * rng.uniform(3, 6, n) * s[:, 0]
        if not unseen:
            y[r, start] += a
        else:
            for k, w in enumerate([0.8, -0.5, 0.332]):
                y[r, start + k] += w * a
        return y, x
    if task == "Transition":
        h = p - start[:, None]
        level = rng.uniform(1.6, 2.6, (n, 1))
        a = x * (
            1
            + (level - 1)
            * (np.maximum(0, 1 - abs(h - 16) / 28) if unseen else ((h >= 0) & (h < 32)))
        )
        # Same mean and variance, no contrast in unconditional scale
        return norm(a) * s + x.mean(1)[:, None], x
    if task == "Scale":
        freq = [(3.0, 7.0), (24.0, 56.0)] if not unseen else [(7.0, 10.0), (14.0, 23.0)]
        signals = [sin(rng.uniform(lo, hi, n)) for lo, hi in freq]
        if unseen:
            signals = [np.tanh(2 * v) for v in signals]
        return tuple(norm(x + 0.65 * s * norm(v)) * s for v in signals)
    if task == "Interaction":
        period = rng.integers(18, 43, n)
        slow = sin(period)
        high = (
            sin(rng.uniform(3, 6, n))
            if not unseen
            else np.diff(rng.normal(size=(n, 129)), axis=1)
        )
        # Compare phase-coupled versus uncoupled high-frequency amplitude at the same slow period.
        shift = np.array([np.roll(v, int(k / 4)) for v, k in zip(slow, period)])
        return tuple(
            norm(x + s * (0.8 * norm(slow) + 0.85 * norm(high * (1 + 0.85 * env)))) * s
            for env in [slow, shift]
        )
    raise KeyError(task)


def paired(f, a, b):
    p = f.predict_proba(a)[:, 1]
    q = f.predict_proba(b)[:, 1]
    return (p > q) + 0.5 * (p == q)


def main():
    m, x = source()
    t = time()
    fits = pd.read_csv(D / "gjr_fits.csv").set_index("domain")
    test = m["eval"].values
    idx = m[test].reset_index(drop=True)
    tr = m.train
    rng = np.random.default_rng(130)
    bg = []
    labels = []
    for dom in G:
        sel = m.index[tr & m.domain.eq(dom)].to_numpy()
        real = normalize(x[rng.choice(sel, 1024, replace=len(sel) < 1024)])
        theta = fits.loc[dom, ["alpha", "gamma", "beta", "df"]].values.astype(float)
        bg.extend([real, normalize(draw(theta, 1024, rng))])
    bg = np.vstack(bg)
    # Same train/test pairs across the six views. Reuse the full original discovery order task.
    a = np.load(data.cache / "features.npz")
    trainord = a["real"][tr]
    otherord = a["matched"][tr]
    realord = a["real"][test]
    controlord = a["matched"][test]
    scores = []
    pcases = {}
    for task in ["Shock", "Transition", "Scale", "Interaction", "Order"]:
        if task == "Order":
            v0, v1 = trainord, otherord
            tests = {"ordered": (realord, controlord)}
        else:
            v0, v1 = [raw(v) for v in pair(bg, task, rng)]
            tests = {}
            for kind in ["seen", "unseen"]:
                tests[kind] = tuple(
                    raw(v)
                    for v in pair(normalize(x[test]), task, rng, kind == "unseen")
                )
                if task == "Transition":
                    for arr in tests[kind]:
                        arr[:, 57] = tests[kind][1][:, 57]
            if task == "Transition":
                v0[:, 57] = v1[:, 57]
        for name, sl in views.items():
            clf = ExtraTreesClassifier(
                n_estimators=80, min_samples_leaf=6, random_state=73, n_jobs=2
            )
            clf.fit(np.vstack([v0[:, sl], v1[:, sl]]), np.repeat([1, 0], len(v0)))
            for kind, (a, b) in tests.items():
                s = paired(clf, a[:, sl], b[:, sl])
                pcases[task + "_" + kind + "_" + name] = s
                for group, ids in [
                    ("all", np.arange(len(s))),
                    ("hold", np.where(idx.hold)[0]),
                    *idx.groupby("domain").indices.items(),
                ]:
                    scores.append(
                        dict(
                            task=task,
                            mechanism=kind,
                            view=name,
                            domain=group,
                            n=len(ids),
                            score=s[ids].mean(),
                        )
                    )
        save(scores, "ablation")
        print(task, round(time() - t, 1), flush=True)
    np.savez_compressed(C / "pairs.npz", **pcases)


if __name__ == "__main__":
    main()
