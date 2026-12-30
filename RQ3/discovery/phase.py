from event import *


def phase():
    m, x = paths()
    p = pd.read_csv(D / "known_world.csv").groupby("domain").cut.first()
    a = np.load(cache / "daily.npz")
    # Equal-weight trading-day return of other sampled stocks in the same market.
    allseries = {k: a[k] for k in a.files}
    sums = {}
    cnts = {}
    breadth = []
    for dom in ["CN", "US"]:
        s = np.zeros(3000000)
        c = np.zeros(len(s))
        q = np.zeros(len(s))
        neg = np.zeros(len(s))
        for key, g in allseries.items():
            if not key.startswith(dom + "_"):
                continue
            t = g["date"] - 19000000
            ok = ~g["bad"]
            s[t] += g["r"] * ok
            c[t] += ok
            q[t] += (g["r"] > 0) & ok
            neg[t] += (g["r"] < 0) & ok
        sums[dom] = s
        cnts[dom] = c
        t = np.flatnonzero(c >= 50)
        for j in t:
            breadth.append(
                (dom, j + 19000000, int(c[j]), s[j] / c[j], q[j] / c[j], neg[j] / c[j])
            )
    b = pd.DataFrame(
        breadth, columns=["domain", "date", "n", "mean", "positive", "negative"]
    )
    b["coincident"] = np.maximum(b.positive, b.negative)
    b["episode"] = b.coincident >= 0.85
    out(b, "breadth")
    arr = []
    results = []
    peaks = []
    for key, g in allseries.items():
        dom = key.rsplit("_", 1)[0]
        mk = dom[-2:]
        is_stock = dom == mk
        t = g["date"]
        v = g["r"]
        ix = t - 19000000
        peer = (sums[mk][ix] - is_stock * v) / np.maximum(1, cnts[mk][ix] - is_stock)
        for s, h, split in [(20210101, 20240101, "val"), (20240101, 99999999, "test")]:
            eligible = (t >= s) & (t < h) & ~g["bad"]
            border = np.diff(np.r_[0, eligible, 0].astype(int))
            for start, stop in zip(
                np.flatnonzero(border == 1), np.flatnonzero(border == -1)
            ):
                for shift in [0, 32, 64, 96]:
                    for j in range(start + 63 + shift, stop - 127, 128):
                        sl = slice(j - 63, j + 128)
                        r = v[sl]
                        if (
                            min(r[:63].std(ddof=1), r[63:].std()) < 1e-7
                            or (r[63:] == 0).sum() > 32
                        ):
                            continue
                        arr.append(
                            (
                                dom,
                                split,
                                key,
                                shift,
                                t[j],
                                t[j + 127],
                                r,
                                r - peer[sl],
                                t[j : j + 128],
                                cnts[mk][ix[sl]].min(),
                            )
                        )
    tab = pd.DataFrame(
        [r[:6] for r in arr], columns="domain split key shift start end".split()
    )
    dates = np.stack([r[8] for r in arr])
    rows = np.arange(len(tab))
    peer_n = np.array([r[9] for r in arr])
    for j, kind in [(6, "raw"), (7, "residual")]:
        a = np.stack([r[j] for r in arr])
        tab["peer_n"] = peer_n
        xx = a[:, 63:] / a[:, :63].std(1, ddof=1).clip(1e-8)[:, None]
        y = detect(xx)
        q = labels(raw(xx))
        if j == 6:
            o = tab[tab["shift"] == 0].copy()
            o["P"] = q[tab["shift"] == 0]
            old = m[m.split != "dev"]
            assert len(o) == len(old)
            assert (
                o.merge(old, on=["key", "start", "end"], validate="one_to_one").eval(
                    "P_x==P_y"
                )
            ).all()
        tab[kind + "_P"] = q
        tab[kind + "_peak"] = dates[rows, abs(xx).argmax(1)]
        tab[kind + "_det"] = y[:, 0] > tab.domain.map(p)
        tab[kind + "_left"] = dates[rows, y[:, 1].astype(int)]
        tab[kind + "_right"] = dates[rows, y[:, 2].astype(int) - 1]
        if j == 7:
            tab["residual_det"] = tab.residual_det.astype("boolean")
            tab.loc[
                peer_n < 20, [c for c in tab.columns if c.startswith("residual_")]
            ] = np.nan
        for (dom, split, off), u in tab[tab[kind + "_P"].notna()].groupby(
            ["domain", "split", "shift"]
        ):
            v = u[u[kind + "_P"] == 4]
            h = v[kind + "_peak"].value_counts()
            results.append(
                dict(
                    domain=dom,
                    split=split,
                    shift=off,
                    kind=kind,
                    n=len(u),
                    P4=len(v) / len(u),
                    det=u[kind + "_det"].mean(),
                    inP4=v[kind + "_det"].mean(),
                    top=h.index[0] if len(h) else None,
                    top1=h.head(1).sum() / max(len(v), 1),
                    top5=h.head(5).sum() / max(len(v), 1),
                    retained=(u.loc[u.raw_P == 4, kind + "_P"] == 4).mean(),
                )
            )
        print(kind, len(tab), flush=True)
    out(results, "phase")
    out(tab, "dated_windows")


if __name__ == "__main__":
    phase()
