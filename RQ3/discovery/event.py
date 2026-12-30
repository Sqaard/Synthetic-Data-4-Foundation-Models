from controls import *
from pattern import groups, masks, ci


# retrospective interval scan, robust to a unique extreme return
@njit
def scan(y):
    n = len(y)
    result = np.zeros((n, 4))
    for j in range(n):
        x = y[j]
        z = np.empty(129)
        z[0] = 0.0
        for k in range(128):
            z[k + 1] = z[k] + abs(x[k])
        s = 0.0
        l = -1
        r = -1
        for i in range(12, 117, 2):
            for b in range(i + 12, min(129, i + 65), 2):
                a = b - i
                u = (z[b] - z[i]) / a
                w = (z[-1] - z[b] + z[i]) / (128 - a)
                v = (u - w) * np.sqrt(a * (128 - a) / 128) / (z[-1] / 128 + 1e-9)
                if v > s:
                    s = v
                    l = i
                    r = b
        result[j, 0] = s
        result[j, 1] = l
        result[j, 2] = r
        result[j, 3] = np.argmax(np.abs(x))
    return result


def detect(x):
    # winsorize one point, use all data for the likelihood-free contrast
    a = x.copy()
    j = np.arange(len(a))
    k = abs(a).argmax(1)
    a[j, k] = np.sign(a[j, k]) * np.partition(abs(a), -2, axis=1)[:, -2]
    return scan(a)


def inject(x, seed):
    rng = np.random.default_rng(seed)
    n = len(x)
    loc = rng.integers(40, 95, n)
    t = np.arange(128)[None, :]
    on = (t >= loc[:, None]) & (t < loc[:, None] + 32)
    j = np.arange(n)
    shock = x.copy()
    shock[j, loc + 16] += rng.choice([-1, 1], n) * 8
    ramp = np.maximum(0, 1 - abs(t - loc[:, None] - 16) / 32)
    return {
        "background": x,
        "jump": shock,
        "gradual": x * (1 + 2 * ramp),
        "step2": x * (1 + on),
        "step3": x * (1 + 2 * on),
        "step3_jump": shock * (1 + 2 * on),
    }, loc


def synthetic(fits):
    records = []
    thresholds = {}
    rng = np.random.default_rng(742)
    for group, row in fits.iterrows():
        theta = row[["alpha", "gamma", "beta", "df"]].values.astype(float)

        def batch(n):
            a = draw(theta, n, rng)
            return a[:, 63:] / a[:, :63].std(1, ddof=1)[:, None]

        train = detect(batch(5000))
        cut = np.quantile(train[:, 0], 0.95)
        thresholds[group] = cut
        cases, loc = inject(batch(2000), 871)
        for label, x in cases.items():
            ans = detect(x)
            ok = ans[:, 0] > cut
            start = ans[:, 1]
            end = ans[:, 2]
            iou = np.maximum(
                0, np.minimum(end, loc + 32) - np.maximum(start, loc)
            ) / np.maximum(1, np.maximum(end, loc + 32) - np.minimum(start, loc))
            pred = labels(raw(x))
            records.append(
                dict(
                    domain=group,
                    case=label,
                    cut=cut,
                    n=len(x),
                    fired=ok.mean(),
                    P4=(pred == 4).mean(),
                    localized=(ok & (iou >= 0.5)).mean() if "step" in label else np.nan,
                    onset_med=(
                        np.median(abs(start[ok] - loc[ok]))
                        if "step" in label
                        else np.nan
                    ),
                    end_med=(
                        np.median(abs(end[ok] - loc[ok] - 32))
                        if "step" in label
                        else np.nan
                    ),
                )
            )
        print(group, cut, flush=True)
    out(records, "known_world")
    return thresholds


def paths():
    m = pd.read_csv(D / "assignments.csv")
    x = np.load(cache / "paths.npy", mmap_mode="r")
    v = x[:, 63:] / m.sd.values[:, None]
    return m, v


def interventions(x, ans):
    row = np.arange(len(x))
    y = x.copy()
    k = abs(x).argmax(1)
    y[row, k] = np.median(x, 1)
    yield "drop_peak", y
    # Remove the dispersion contrast of the detected interval while keeping the local mean, signs of deviations and time order.
    a = ans[:, 1].astype(int)
    b = ans[:, 2].astype(int)
    t = np.arange(128)[None, :]
    event = (t >= a[:, None]) & (t < b[:, None])
    for name, mask in [("equalize", event), ("placebo", np.roll(event, 64, axis=1))]:
        mean = (x * mask).sum(1) / mask.sum(1).clip(1)
        baseline = np.nanstd(np.where(mask, np.nan, x), axis=1)
        sd = np.nanstd(np.where(mask, x, np.nan), axis=1).clip(1e-9)
        u = np.where(
            mask, (x - mean[:, None]) * (baseline / sd)[:, None] + mean[:, None], x
        )
        yield name, u
        if name == "equalize":
            restored = np.where(
                mask,
                (u - mean[:, None]) * (sd / baseline.clip(1e-12))[:, None]
                + mean[:, None],
                u,
            )
            np.testing.assert_allclose(restored, x, atol=1e-8)
            yield "restore", restored
            shifted = np.where(
                np.roll(mask, 64, axis=1),
                np.roll(x, 64, axis=1),
                np.where(mask, np.roll(x, 64, axis=1), x),
            )
            np.testing.assert_allclose(np.sort(shifted, 1), np.sort(x, 1))
            yield "move64", shifted
            yield "scale_only", np.where(mask, x * (baseline / sd)[:, None], x)
            yield "mean_only", np.where(mask, x - mean[:, None], x)


def main():
    fits = pd.read_csv(D / "gjr_fits.csv").set_index("domain")
    cuts = synthetic(fits)
    m, x = paths()
    a = detect(x)
    m["contrast"] = a[:, 0]
    m["left"] = a[:, 1].astype(int)
    m["right"] = a[:, 2].astype(int)
    m["fired"] = m.contrast > m.domain.map(cuts)
    m["late"] = m.right >= 106
    m["event"] = m.late & m.fired
    m["risk20"] = np.log((m.future_var / m.sd**2).clip(1e-10))
    m["persistence"] = np.log(
        (m.future_var / (x[:, -20:] ** 2).mean(1).clip(1e-10) / m.sd**2).clip(1e-10)
    )
    m["direction20"] = m.future_sum / m.sd
    out(
        m[
            [
                "key",
                "start",
                "end",
                "split",
                "P",
                "contrast",
                "left",
                "right",
                "fired",
                "late",
                "event",
                "risk20",
                "persistence",
            ]
        ],
        "events",
    )
    rows = []
    for split, s in [("all", np.ones(len(m), bool)), *masks(m)]:
        for dom, g in groups(m):
            v = m[s & g]
            for j in [-1, 0, 1, 2, 3, 4, 5]:
                t = v[v.P == j] if j >= 0 else v
                if len(t):
                    rows.append(
                        dict(
                            domain=dom,
                            split=split,
                            P=j,
                            n=len(t),
                            detected=t.fired.mean(),
                            late=t.event.mean(),
                            duration=(t[t.fired].right - t[t.fired].left).median(),
                            risk=t.risk20.median(),
                            persistence=t.persistence.median(),
                        )
                    )
    out(rows, "event_rates")
    # Intervene on all original P4 examples, not only those that passed the independent scan.
    sel = m.P.eq(4).values
    t = m[sel].copy()
    for name, u in interventions(x[sel], a[sel]):
        t[name] = labels(raw(u)) == 4
        t[name + "_det"] = detect(u)[:, 0] > t.domain.map(cuts)
    assert t.restore.all()
    stats = []
    for split, s in [("all", np.ones(len(t), bool)), *masks(t)]:
        for dom, g in groups(t):
            sub = t[s & g]
            if not len(sub):
                continue
            for name in [
                "drop_peak",
                "equalize",
                "placebo",
                "restore",
                "move64",
                "mean_only",
                "scale_only",
            ]:
                diff, lo, hi, n = ci(
                    sub.assign(
                        value=sub[name].astype(float) - sub.placebo.astype(float)
                    )
                )
                stats.append(
                    dict(
                        split=split,
                        domain=dom,
                        intervention=name,
                        N=len(sub),
                        retained=sub[name].mean(),
                        detected=sub[name + "_det"].mean(),
                        difference_vs_placebo=diff,
                        lo=lo,
                        hi=hi,
                    )
                )
    out(stats, "interventions")
    out(
        t[
            [
                "key",
                "end",
                "split",
                "hold",
                "fired",
                "equalize",
                "drop_peak",
                "placebo",
                "restore",
                "move64",
                "mean_only",
                "scale_only",
            ]
        ],
        "p4_cases",
    )
    rows = []
    controls = np.load(cache / "controls.npz")
    mask = m.split.ne("dev")
    sub = m[mask].copy()
    for label in ["real", "iid", "block", "gjr"]:
        ans = detect(x[mask] if label == "real" else controls[label])
        sub["det"] = ans[:, 0] > sub.domain.map(cuts)
        sub["tail"] = sub.det & (ans[:, 2] >= 106)
        sub["prof"] = sub.P == 4 if label == "real" else sub[label] == 4
        for split, s in masks(sub):
            for dom, g in groups(sub):
                v = sub[s & g]
                if len(v):
                    rows.append(
                        dict(
                            split=split,
                            domain=dom,
                            data=label,
                            N=len(v),
                            detected=v.det.mean(),
                            late=v["tail"].mean(),
                            P4=v.prof.mean(),
                            both=(v["tail"] & v.prof).mean(),
                        )
                    )
    out(rows, "event_nulls")


if __name__ == "__main__":
    main()
