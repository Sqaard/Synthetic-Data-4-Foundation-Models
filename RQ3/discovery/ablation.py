from screen import *


def main():
    m, x = paths()
    tab = pd.read_csv(D / "screen_cases.csv")
    cut = pd.read_csv(D / "screen_recovery.csv").pivot(
        index="domain", columns="case", values="threshold"
    )
    assert (tab.key == m.key).all()
    tab["conflict"] = m.conflict
    r = []
    rng = np.random.default_rng(373)
    for j, name in enumerate(names):
        ii = tab[name + "_flag"].values
        p = tab[ii].copy()
        v = x[ii]
        start = p[name + "_start"].values
        row = np.arange(len(p))[:, None]
        perm = rng.random((len(p), 32)).argsort(1)
        signs = rng.choice([-1, 1], size=perm.shape)
        for tag, shift in [("direct", 0), ("placebo", 64)]:
            idx = (start[:, None] + np.arange(32) + shift) % 128
            a = v[row, idx].copy()
            if name in ("direction", "drawdown"):
                b = a - a.mean(1)[:, None]
            elif name in ("memory", "reversal"):
                b = a[row, perm]
            elif name == "leverage":
                b = a * signs
            elif name == "shock":
                b = a.copy()
                b[np.arange(len(b)), abs(a).argmax(1)] = np.median(a, 1)
            else:
                b = a.copy()
                b[:, 16:] *= (a[:, :16].std(1) / a[:, 16:].std(1).clip(1e-8)).clip(
                    0.05, 1
                )[:, None]
            h = v.copy()
            h[row, idx] = b
            values = scores(h)[0][:, j]
            p[tag] = values > p.domain.map(cut[name])
            h[row, idx] = a
            assert np.array_equal(v, h)
        for split, s in [("all", np.ones(len(p), bool)), *masks(p)]:
            for dom, g in groups(p):
                q = p[s & g]
                if len(q):
                    r.append(
                        dict(
                            split=split,
                            domain=dom,
                            name=name,
                            n=len(q),
                            retained=q.direct.mean(),
                            placebo=q.placebo.mean(),
                            restored=1,
                        )
                    )
    out(r, "ablation")
    # market-wide sign agreement before and after subtracting the return of all other stocks
    a = np.load(cache / "daily.npz")
    rows = []
    for dom in ["US", "CN"]:
        series = [a[k] for k in a.files if k.startswith(dom + "_")]
        for sp, l, h in [
            ("dev", 0, 20210101),
            ("val", 20210101, 20240101),
            ("test", 20240101, 99999999),
        ]:
            paths0 = []
            for v in series:
                sel = (v["date"] >= l) & (v["date"] < h) & ~v["bad"]
                if sel.any():
                    paths0.append(pd.Series(v["r"][sel], index=v["date"][sel]))
            data = pd.concat(paths0, axis=1).sort_index()
            data = data[data.count(axis=1) >= 50]
            x = data.to_numpy()
            n = np.isfinite(x).sum(1)

            def rate(x):
                return np.maximum((x > 0).sum(1), (x < 0).sum(1)) / n >= 0.85

            active = rate(x)
            resid = rate(x - (np.nansum(x, axis=1)[:, None] - x) / (n[:, None] - 1))
            # Circular shifts on the observed dates of each stock, without shifting missing trading days.
            ix, jx = np.where(np.isfinite(x.T))
            vv = x.T[ix, jx]
            k = np.bincount(ix)
            begin = np.cumsum(k) - k
            pos = np.arange(len(vv)) - begin[ix]
            null = []
            for _ in range(49):
                w = vv[begin[ix] + (pos + rng.integers(k)[ix]) % k[ix]]
                z = np.maximum(
                    np.bincount(jx, weights=w > 0), np.bincount(jx, weights=w < 0)
                )
                null.append((z / n >= 0.85).sum())
            rows.append(
                dict(
                    domain=dom,
                    split=sp,
                    N=len(n),
                    synchronized=active.sum(),
                    after=resid.sum(),
                    retained=(active & resid).sum(),
                    null_mean=np.mean(null),
                    null_max=max(null),
                )
            )
    out(rows, "breadth_checks")


if __name__ == "__main__":
    main()
