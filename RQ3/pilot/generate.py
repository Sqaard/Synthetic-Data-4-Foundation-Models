"""Generate train-only banks, 3 independent subbanks per domain and recipe."""

from common import *
from controls import draw
from features import raw, w
from sklearn.cluster import KMeans
from scipy.special import softmax
from scipy.linalg import cholesky
from time import time
from functools import lru_cache


@lru_cache
def kernels():
    # Marginal distribution of first differences on a 192-point subgrid of Chronos' 1024 positions.
    t = np.arange(192) / 1023
    h = t[:, None] - t[None, :]
    ks = [
        np.exp(-2 * np.sin(np.pi * h * 1024 / q) ** 2)
        for q in [
            24,
            48,
            96,
            168,
            336,
            672,
            7,
            14,
            30,
            60,
            365,
            730,
            4,
            26,
            52,
            4,
            6,
            12,
            4,
            40,
            10,
        ]
    ]
    ks += [np.outer(t, t) + s * s for s in [0.0, 1.0, 10.0]]
    ks += [np.exp(-0.5 * (h / s) ** 2) for s in [0.1, 1.0, 10.0]]
    ks += [(1 + h * h / (2 * s)) ** (-s) for s in [0.1, 1.0, 10.0]]
    return ks + [np.eye(192) * s for s in [0.1, 1.0]] + [np.ones((192, 192))]


def kernel(n, rng):
    bank = kernels()
    paths = []
    rejected = 0
    while len(paths) < n:
        ix = rng.integers(len(bank), size=rng.integers(1, 6))
        k = bank[ix[0]]
        for j in ix[1:]:
            k = k + bank[j] if rng.integers(2) else k * bank[j]
        # cholesky of the level covariance with relative diagonal jitter.
        s = k.diagonal().mean()
        if s < 1e-12 or np.var(k) < 1e-22:
            rejected += 1
            continue
        l = cholesky(k / s + np.eye(192) * 1e-10, lower=True, check_finite=False)
        v = np.diff(l @ rng.normal(size=192))
        if v.std() < 5e-5:
            rejected += 1
            continue
        paths.append(v)
    return np.array(paths), rejected


def sample(pool, n, rng, prob):
    k = rng.integers(len(pool), size=n)
    i = rng.integers(191, size=n)
    paths = np.empty((n, 191))
    for t in range(191):
        reset = rng.random(n) < prob
        k[reset] = rng.integers(len(pool), size=reset.sum())
        i[reset] = rng.integers(191, size=reset.sum())
        paths[:, t] = pool[k, i]
        i = (i + 1) % 191
    return paths


def calibrate(y, x, idx, rng):
    # Entropy-regularized approximate kernel mean matching via random Fourier features.
    # w is a distribution over all proposed paths. Cap the inclusion probability N*w_i at one.
    z = np.vstack([x[:, idx], y[:, idx]])
    w = rng.normal(size=(z.shape[1], 192)) / np.sqrt(z.shape[1])
    phi = np.cos(z @ w + rng.uniform(0, 2 * np.pi, 192)) * np.sqrt(2 / 192)
    tgt = phi[: len(x)].mean(0)
    f = phi[len(x) :]
    w0 = np.ones(len(f)) / len(f)
    p = w0.copy()
    loss = lambda q: np.linalg.norm(q @ f - tgt)
    for i in range(70):
        g = f @ (p @ f - tgt) + 0.001 * np.log(np.maximum(p * len(f), 1e-12))
        p = softmax(np.log(p.clip(1e-16)) - 2 * g)
        for _ in range(20):
            if p.max() <= 0.999 / N:
                break
            p = np.minimum(p, 0.998 / N)
            p /= p.sum()
    if p.max() > 1 / N or loss(p) > loss(w0):
        p = w0
    # systematic PPS sampling without replacement after random permutation
    order = rng.permutation(len(p))
    ix = order[np.searchsorted(p[order].cumsum(), (np.arange(N) + rng.random()) / N)]
    assert len(set(ix)) == N
    return ix, [
        loss(w0),
        loss(p),
        np.linalg.norm(f[ix].mean(0) - tgt),
        1 / (p @ p),
        p.max() * N,
    ]


def compose(parts, labels, anchor, rng):
    # D1, D2+D3, S3. Select three other source windows and retain relative scale amplitudes from the anchor.
    donors = np.zeros((N, 3), int)
    for k in np.unique(labels):
        pool = np.flatnonzero(labels == k)
        if len(pool) < 5:
            pool = np.arange(len(labels))
        for i in np.flatnonzero(labels[anchor] == k):
            a = rng.choice(pool, size=4, replace=False)
            donors[i] = a[a != anchor[i]][:3]
    z = parts[donors, np.arange(3)[None, :]]
    v = parts[anchor].std(2, keepdims=True) / z.std(2, keepdims=True).clip(1e-9)
    return (z * v).sum(1), donors


def main():
    start = time()
    m, x = source()
    fits = pd.read_csv(D / "gjr_fits.csv").set_index("domain")
    z = np.load(data.cache / "features.npz")["real"]
    slices = {
        "local": np.arange(56, 62),
        "cont": np.arange(39, 56),
        "mra": np.arange(16),
        "ss": np.arange(16, 39),
        "ms": np.arange(39),
        "calibrated": np.arange(62),
    }
    records = []
    comps = []
    gp = []
    for d, dom in enumerate(G):
        ids = m.index[m.train & (m.domain == dom)].values
        ref = x[ids]
        scale = np.sqrt(
            pd.Series((ref**2).mean(1), index=ids).groupby(m.key).transform("mean")
        ).values
        ref = ref / scale[:, None]
        train = z[ids]
        mu = train.mean(0)
        sd = train.std(0).clip(1e-6)
        train = np.clip((train - mu) / sd, -5, 5)
        profile = KMeans(n_clusters=6, random_state=52, n_init=8).fit_predict(
            train / np.sqrt(np.repeat([16, 23, 17, 6], [16, 23, 17, 6]))
        )
        parts = []
        for a in np.array_split(ref, len(ref) // 500 + 1):
            v = w.modwt_mra(a, 3).parts
            np.testing.assert_allclose(v.sum(1), a, atol=1e-8)
            parts.append(np.stack([v[:, 0], v[:, 1] + v[:, 2], v[:, 3]], axis=1))
        parts = np.vstack(parts)
        theta = fits.loc[dom, ["alpha", "gamma", "beta", "df"]].values.astype(float)
        for j in range(3):
            rng = np.random.default_rng(8200 + 100 * d + j)
            proposal = draw(theta, 4 * N, rng)
            f = (raw(normalize(proposal)) - mu) / sd
            put("gjr", dom, j, proposal[:N])
            for name, sl in slices.items():
                chosen, stats = calibrate(
                    np.clip(f, -5, 5),
                    train,
                    sl,
                    np.random.default_rng(7317 + 100 * d + j),
                )
                put(name, dom, j, proposal[chosen])
                records.append([dom, j, name, *stats])
            put("iid", dom, j, sample(ref, N, rng, 1.0))
            put("stationary", dom, j, sample(ref, N, rng, 0.1))
            anchor = rng.integers(len(ids), size=N)
            for name, lab in [("composed", profile), ("independent", profile * 0)]:
                paths, donor = compose(parts, lab, anchor, rng)
                put(name, dom, j, paths)
                comps.extend(
                    [[dom, j, name, *r] for r in np.c_[ids[anchor], ids[donor]]]
                )
            v, rejected = kernel(N, rng)
            put("kernel", dom, j, v)
            gp.append(dict(domain=dom, bank=j, rejected=rejected))
            print(dom, j, "elapsed", round(time() - start, 1), flush=True)
        save(
            pd.DataFrame(
                records,
                columns="domain bank method start weighted selected ESS max_inclusion".split(),
            ),
            "fit",
        )
        save(gp, "gp_checks")
        save(
            pd.DataFrame(
                comps, columns="domain bank method anchor fast middle slow".split()
            ),
            "donors",
        )


def mix():
    for dom in G:
        for j in range(3):
            rng = np.random.default_rng(171 + j)
            v = np.vstack(
                [
                    read(k, dom, j)[rng.choice(N, N // 4, replace=False)]
                    for k in ["kernel", "stationary", "gjr", "morel"]
                ]
            )
            put("mixed", dom, j, rng.permutation(v, axis=0))


if __name__ == "__main__":
    if "--mix" not in sys.argv:
        main()
    mix()
