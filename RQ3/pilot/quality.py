from common import *
from scipy.stats import wasserstein_distance
from numpy.lib.stride_tricks import sliding_window_view
from time import time


def corr(x, y):
    a = x - x.mean(1)[:, None]
    b = y - y.mean(1)[:, None]
    return np.sum(a * b, 1) / np.sqrt(np.sum(a * a, 1) * np.sum(b * b, 1)).clip(1e-12)


def feats(x):
    z = normalize(x)
    a = np.abs(z)
    r = z / z.std(1).clip(1e-8)[:, None]
    h = (z**2).reshape(-1, 16, 8).mean(2)
    # Independent diagnostics outside the fitted 62 statistics
    f = {
        "tails": {
            "q01": np.quantile(z, 0.01, axis=1),
            "q99": np.quantile(z, 0.99, axis=1),
            "worst4": np.partition(z, 3, axis=1)[:, :4].mean(1),
        },
        "temporal": {
            "r10": corr(z[:, :-10], z[:, 10:]),
            "r20": corr(z[:, :-20], z[:, 20:]),
            "signflip": np.mean(z[:, 1:] * z[:, :-1] < 0, 1),
        },
        "financial": {
            "abs10": corr(a[:, :-10], a[:, 10:]),
            "abs20": corr(a[:, :-20], a[:, 20:]),
            "lev10": corr(z[:, :-10], z[:, 10:] ** 2),
            "lev20": corr(z[:, :-20], z[:, 20:] ** 2),
        },
        "conditional": {
            "persistence8": corr(h[:, :-1], h[:, 1:]),
            "risk_after": np.log(
                (h[:, -2:].mean(1) + 1e-6) / (h[:, -6:-2].mean(1) + 1e-6)
            ),
            "negative_followup": corr(
                z[:, :-8].clip(max=0), sliding_window_view(a[:, 1:], 8, axis=1).mean(-1)
            ),
        },
    }
    # Energy in longer Fourier bands and lagged dependence of magnitudes at different horizons
    ps = abs(np.fft.rfft(r, axis=1)) ** 2
    s = ps[:, 1:].sum(1).clip(1e-9)
    f["scales"] = {
        "period16plus": ps[:, 1:9].sum(1) / s,
        "period8to16": ps[:, 9:17].sum(1) / s,
        "period2to4": ps[:, 33:].sum(1) / s,
        "coarse_fine": corr(
            abs(z.reshape(-1, 16, 8).sum(2))[:, :-1], np.sqrt(h[:, 1:])
        ),
    }
    path = np.c_[np.zeros(len(z)), z.cumsum(1)]
    dd = np.maximum.accumulate(path, axis=1) - path
    underwater = dd > 1e-6
    last_peak = np.maximum.accumulate(np.where(~underwater, np.arange(129), 0), axis=1)
    shock = abs(r) > 2.5
    high = np.sqrt(h) > 1.4
    f["events"] = {
        "duration": (np.arange(129) - last_peak).max(1),
        "stress8": high.mean(1),
        "adjacent": (shock[:, 1:] & shock[:, :-1]).sum(1),
        "bursts": ((~high[:, :-1]) & high[:, 1:]).sum(1),
        "worst8": np.sqrt(h.max(1)),
    }
    return f


def fingerprints(x, step):
    # Candidate search for scaled 16-session replays. All possible donor starts, 11 query starts.
    pieces = []
    for a in np.array_split(x, len(x) // 400 + 1):
        win = sliding_window_view(a, 16, axis=1)[:, ::step, :]
        den = np.max(abs(win), 2, keepdims=True).clip(1e-10)
        q = np.rint(win / den * 10000).astype("<i2")
        pieces.append(np.ascontiguousarray(q).view("V32").reshape(len(a), -1))
    return np.vstack(pieces)


def check_copy(donors, v):
    q = fingerprints(v, 16)
    ids = np.searchsorted(donors, q).clip(max=len(donors) - 1)
    match = donors[ids] == q
    return match.mean(), match.any(1).mean()


def scale(f):
    scales = {}
    for group, items in f.items():
        for field, a in items.items():
            # Training scale, not validation-derived. Floor enables comparison of sparse counts.
            scales[field] = max(np.std(a), 0.01)
    return scales


def distances(f1, f2, s):
    rows = {}
    scores = {}
    for g, items in f1.items():
        for k, v in items.items():
            rows[k] = wasserstein_distance(v, f2[g][k]) / s[k]
        scores[g] = np.mean([rows[k] for k in items])
    return scores, rows


def main():
    t = time()
    m, x = source()
    quality = []
    details = []
    for dom in G:
        tr = x[m.train & m.domain.eq(dom)]
        valid = x[m.quality & m.domain.eq(dom)]
        hold = x[m.quality & m.hold & m.domain.eq(dom)]
        donors = np.sort(fingerprints(tr, 1).ravel())
        sc = scale(feats(tr))
        ref = feats(valid)
        unseen = feats(hold)
        for j in range(3):
            rng = np.random.default_rng(920 + j)
            # baseline: train-only independent comparison and a within-validation reference
            ii = rng.permutation(len(valid))
            mid = len(ii) // 2
            for name in ["real_train", "real_split", *methods[1:], *extras]:
                if name == "real_train":
                    v = tr[rng.choice(len(tr), N, replace=len(tr) < N)]
                elif name == "real_split":
                    v = valid[ii[:mid]]
                else:
                    v = read(name, dom, j)
                a = feats(v)
                b = ref if name != "real_split" else feats(valid[ii[mid:]])
                scores, di = distances(a, b, sc)
                hold_scores, _ = distances(a, unseen, sc)
                copy, anycopy = check_copy(donors, v)
                # Diversity of path descriptors normalized to the validation sample
                width = np.mean(
                    [
                        np.std(a[g][k]) / max(0.01, np.std(b[g][k]))
                        for g in a
                        for k in a[g]
                    ]
                )
                n = len(v)
                h = np.corrcoef(v) if n < 1200 else np.corrcoef(v[:1024])
                np.fill_diagonal(h, 0)
                rec = dict(
                    domain=dom,
                    bank=j,
                    method=name,
                    n=n,
                    reference=len(b["temporal"]["r10"]),
                )
                quality.append(
                    dict(
                        **rec,
                        **scores,
                        gap=np.mean(list(scores.values())),
                        gap_hold=np.mean(list(hold_scores.values())),
                        copy16=copy,
                        anycopy16=anycopy,
                        spread=width,
                        near_corr=np.abs(h).max(1).mean(),
                        duplicates=1 - len(np.unique(v, axis=0)) / n
                    )
                )
                details.append(dict(**rec, **di))
            print(dom, j, round(time() - t, 1), flush=True)
        save(quality, "quality")
        save(details, "properties")
    a = pd.DataFrame(quality)
    avg = a.groupby("method")[
        [
            "tails",
            "temporal",
            "financial",
            "scales",
            "events",
            "conditional",
            "gap",
            "gap_hold",
            "copy16",
            "anycopy16",
            "spread",
            "near_corr",
            "duplicates",
        ]
    ].mean()
    save(avg.sort_values("gap").reset_index(), "quality_macro")
    print(avg[["gap", "gap_hold", "anycopy16", "spread"]].sort_values("gap").round(4))


if __name__ == "__main__":
    main()
