from features import *
from scipy.optimize import minimize
from scipy.special import gammaln


@njit
def quasi(a, g, b, df, x):
    out = 0.0
    for path in x:
        h = 1.0
        for i, r in enumerate(path):
            if i >= 20:
                out += np.log(h) + (df + 1) * np.log1p(r * r / (h * (df - 2)))
            h = (1 - a - g / 2 - b) + (a + g * (r < 0)) * r * r + b * h
    return out / (len(x) * (x.shape[1] - 20) * 2)


def loss(theta, x):
    a, g, b, d = theta
    if a + g / 2 + b >= 1:
        return 1000.0
    return (
        quasi(a, g, b, d, x)
        + 0.5 * np.log(np.pi * (d - 2))
        + gammaln(d / 2)
        - gammaln((d + 1) / 2)
    )


def draw(theta, n, rng):
    a, g, b, d = theta
    h = np.ones(n)
    res = []
    for i in range(500 + 191):
        v = rng.standard_t(d, n) * np.sqrt((d - 2) / d * h)
        if i >= 500:
            res.append(v)
        h = 1 - a - g / 2 - b + (a + g * (v < 0)) * v * v + b * h
    return np.stack(res, axis=1)


def boot(x, avg, rng):
    n = len(x)
    ix = rng.integers(0, 128, (n, 128))
    resets = rng.random((n, 128)) < 1 / avg
    for j in range(1, 128):
        ix[:, j] = np.where(resets[:, j], ix[:, j], (1 + ix[:, j - 1]) % 128)
    return np.take_along_axis(x, ix, axis=1)


def controls():
    m = pd.read_csv(D / "windows.csv")
    x = np.load(cache / "paths.npy", mmap_mode="r")
    rng = np.random.default_rng(794)
    rs = []
    te = m.split.ne("dev").values
    ids = np.flatnonzero(te)
    gj = np.empty((te.sum(), 128))
    for group in sorted(m.domain.unique()):
        tr = (m.domain == group) & ~m.hold & m.split.eq("dev")
        q = m[tr]
        sub = x[tr, 63:]
        scales = (
            pd.Series((sub**2).mean(1), index=q.index)
            .groupby(q.key)
            .transform("mean")
            .values
        )
        sub = sub / np.sqrt(scales[:, None])
        fit = minimize(
            loss,
            [0.06, 0.07, 0.87, 7.0],
            args=(sub,),
            method="SLSQP",
            bounds=[(0.0001, 0.45), (0, 0.55), (0.1, 0.997), (2.2, 50.0)],
            constraints={
                "type": "ineq",
                "fun": lambda p: 0.998 - p[0] - p[1] / 2 - p[2],
            },
            options={"maxiter": 100, "ftol": 1e-8},
        )
        assert fit.success, fit.message
        rs.append([group, len(sub), *fit.x, fit.fun, fit.success])
        print(rs[-1], flush=True)
        take = m.domain.values[te] == group
        a = draw(fit.x, take.sum(), rng)
        gj[take] = a[:, 63:] / a[:, :63].std(1, ddof=1)[:, None]
    out(
        pd.DataFrame(rs, columns="domain n alpha gamma beta df loss success".split()),
        "gjr_fits",
    )
    real = x[te, 63:] / x[te, :63].std(1, ddof=1)[:, None]
    nulls = {"gjr": gj, "block": boot(real, 10, rng), "iid": rng.permuted(real, axis=1)}
    np.savez(cache / "controls.npz", ids=ids, **nulls)
    for name, t in nulls.items():
        print(name, len(t), flush=True)
        np.save(cache / (name + ".npy"), raw(t))


if __name__ == "__main__":
    controls()
