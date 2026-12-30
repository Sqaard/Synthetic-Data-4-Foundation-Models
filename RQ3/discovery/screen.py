from event import *
from scipy.stats import binom

names = ["direction", "reversal", "memory", "shock", "drawdown", "leverage", "variance"]


@njit
def correlation(sx, sy, sxx, syy, sxy, n):
    return (sxy - sx * sy / n) / np.sqrt(
        max(1e-15, (sxx - sx * sx / n) * (syy - sy * sy / n))
    )


@njit
def scores(x):
    n = len(x)
    a = np.zeros((n, 7))
    loc = np.zeros((n, 7), np.int64)
    for i, v in enumerate(x):
        best = np.full(7, -1e10)
        den = np.mean(np.abs(v)) + 1e-10
        for start in range(0, 97, 2):
            y = v[start : start + 32]
            s = np.sum(y)
            ss = np.sum(y * y)
            m = np.sum(np.abs(y))
            peak = np.max(np.abs(y))
            ar = np.sum(y[1:] * y[:-1])
            vr = np.sum(np.abs(y[1:] * y[:-1]))
            lev = np.sum(y[:-1] * np.abs(y[1:]))
            l = s - y[-1]
            r = s - y[0]
            xx = ss - y[-1] ** 2
            yy = ss - y[0] ** 2
            d, u = extrema(y)
            val = (
                np.abs(s) / np.sqrt(ss + 1e-12),
                -correlation(l, r, xx, yy, ar, 31),
                correlation(m - np.abs(y[-1]), m - np.abs(y[0]), xx, yy, vr, 31),
                peak / den,
                d / den,
                -correlation(l, m - np.abs(y[0]), xx, yy, lev, 31),
                (np.sum(np.abs(y[16:])) - np.sum(np.abs(y[:16]))) / (den * 16),
            )
            for j in range(7):
                if val[j] > best[j]:
                    best[j] = val[j]
                    loc[i, j] = start
        a[i] = best
    return a, loc


def implanted(x, j, rng):
    n = len(x)
    pos = rng.integers(12, 85, n)
    ix = pos[:, None] + np.arange(32)
    row = np.arange(n)[:, None]
    a = x[row, ix].copy()
    if j == 0:
        a += 0.8
    if j == 1:
        for k in range(1, 32):
            a[:, k] -= 0.7 * a[:, k - 1]
    if j == 2:
        a[:, ::2] *= 0.16
        a[:, 1::2] *= 0.16
        for k in [4, 12, 20, 28]:
            a[:, k - 4 : k] *= 14
    if j == 3:
        a[:, 16] += 8
    if j == 4:
        a -= 0.8
    if j == 5:
        for k in range(1, 32):
            a[:, k] *= np.where(a[:, k - 1] < 0, 2.0, 0.2)
    if j == 6:
        a[:, 16:] *= 3.0
    b = x.copy()
    b[row, ix] = a
    return b, pos


def main():
    rng = np.random.default_rng(771)
    m, x = paths()
    fits = pd.read_csv(D / "gjr_fits.csv").set_index("domain")
    stats = []
    recovery = []
    cut = {}
    cases = []
    for dom, f in fits.iterrows():
        theta = f[["alpha", "gamma", "beta", "df"]].values.astype(float)
        a = draw(theta, 7000, rng)
        a = a[:, 63:] / a[:, :63].std(1, ddof=1)[:, None]
        z, _ = scores(a)
        cut[dom] = np.quantile(z[:5000], 0.95, axis=0)
        for j, name in enumerate(names):
            b, pos = implanted(a[5000:], j, rng)
            s, l = scores(b)
            ok = s > cut[dom]
            diff = np.abs(l[:, j] - pos)
            hit = diff <= 10
            if j == 3:
                hit = (l[:, j] <= pos + 16) & (l[:, j] + 32 > pos + 16)
            recovery.append(
                dict(
                    domain=dom,
                    case=name,
                    threshold=cut[dom][j],
                    fp=(z[5000:, j] > cut[dom][j]).mean(),
                    power=ok[:, j].mean(),
                    localized=(ok[:, j] & hit).mean(),
                    **{k: ok[:, h].mean() for h, k in enumerate(names)}
                )
            )
    out(recovery, "screen_recovery")
    ctrl = np.load(cache / "controls.npz")
    for tag in ["real", "iid", "block", "gjr"]:
        t = m.copy() if tag == "real" else m[m.split != "dev"].copy()
        u = x if tag == "real" else ctrl[tag]
        z, l = scores(u)
        cc = np.array([cut[k] for k in t.domain])
        ok = z > cc
        if tag == "real":
            frame = t[["key", "domain", "split", "end", "P", "hold", "pit"]].copy()
            for j, k in enumerate(names):
                frame[k] = z[:, j]
                frame[k + "_start"] = l[:, j]
                frame[k + "_flag"] = ok[:, j]
            out(frame, "screen_cases")
        for split, sl in [("all_real", np.ones(len(t), bool)), *masks(t)]:
            if split == "all_real" and tag != "real":
                continue
            for dom, g in groups(t):
                sel = g & sl
                if not sel.any():
                    continue
                for j, name in enumerate(names):
                    stats.append(
                        dict(
                            split=split,
                            domain=dom,
                            data=tag,
                            case=name,
                            n=sel.sum(),
                            rate=ok[sel, j].mean(),
                            cofire=(
                                (ok[sel].sum(1)[ok[sel, j]] > 1).mean()
                                if ok[sel, j].any()
                                else np.nan
                            ),
                        )
                    )
    out(stats, "screen_rates")
    # Trading days with strongly synchronized signs, compared with conditional sign randomization.
    b = pd.read_csv(D / "breadth.csv")
    rs = []
    for dom, q in b.groupby("domain"):
        for period, df in q.groupby(
            np.select(
                [q.date < 20210101, q.date < 20240101], ["dev", "val"], default="test"
            )
        ):
            z = df.episode.values
            starts = np.flatnonzero(np.diff(np.r_[0, z, 0].astype(int)) == 1)
            ends = np.flatnonzero(np.diff(np.r_[0, z, 0].astype(int)) == -1)
            n = df.n.to_numpy()
            signed = np.rint(n * (df.positive + df.negative).values).astype(int)
            p = 2 * binom.sf(np.ceil(0.85 * n) - 1, signed, 0.5)
            rs.append(
                dict(
                    domain=dom,
                    split=period,
                    days=len(df),
                    synchronized=z.sum(),
                    episodes=len(starts),
                    longest=max(ends - starts, default=0),
                    expected_iid=p.sum(),
                    peak_date=df.iloc[df.coincident.values.argmax()].date,
                )
            )
    out(rs, "synchrony")


if __name__ == "__main__":
    main()
