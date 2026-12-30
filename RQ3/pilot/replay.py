"""Matched repeat control. Train on 100% real data using the same replacement pattern as synthetic augmentation."""

from evaluate import *


def replay():
    m, x = source()
    tr = pack(x[m.train])
    test = pack(x[m["eval"]])
    ids, sid = plan(m)
    ids = torch.from_numpy(ids)
    sid = torch.from_numpy(sid)
    positions = []
    indexes = np.flatnonzero(m.train)
    for i, dom in enumerate(G):
        ix = np.where(m[m.train].domain.eq(dom))[0]
        for b in range(3):
            rng = np.random.default_rng(9122 + i * 100 + b)
            positions.extend(rng.choice(ix, N, replace=len(ix) < N))
    replace = np.array(positions)
    syn = pack(x[indexes[replace]])
    used = replace[sid[:, -32:].numpy()]
    print(
        "Replay actual unique windows",
        len(np.unique(np.hstack([ids[:, :96].numpy(), used]))),
        flush=True,
    )
    rr = []
    for seed in SEEDS:
        row = train("transformer", "replay", 25, seed, tr, syn, test, ids, sid)
        rr.append([seed, *row[-5:]])
        print(seed, row[-5:], flush=True)
    save(pd.DataFrame(rr, columns=["seed", *metrics]), "replay_seeds")
    roll = pd.read_csv(C / "rolling.csv")
    vx, y, h = pack(np.load(C / "rolling.npy", mmap_mode="r"))
    for seed in SEEDS:
        model = Transformer()
        model.load_state_dict(
            torch.load(C / f"model_transformer_replay_25_{seed}.pt", weights_only=True)
        )
        v = evaluate(y.numpy().astype(float), h, *preds(model, vx))
        np.save(C / f"roll_transformer_replay_25_{seed}.npy", v.astype("float32"))
    results = []
    for schedule, dx in [
        ("original", m[m["eval"]].reset_index(drop=True)),
        ("rolling", roll),
    ]:
        for block in [6, 3]:
            mo, w = mweights(dx, block)
            for method in ["replay", *methods, *extras]:
                dose = 25 if method != "real" else 0

                def losses(seed):
                    if schedule == "rolling":
                        return np.load(
                            C / f"roll_transformer_{method}_{dose}_{seed}.npy"
                        )
                    return np.load(namepath("transformer", method, dose, seed))[
                        "losses"
                    ]

                l = np.stack([losses(s) for s in SEEDS], axis=1).astype(float)
                totals = np.zeros((mo.max() + 1, 3, len(metrics)))
                np.add.at(totals, mo, l)
                v = w @ totals.reshape(-1, len(metrics))
                avg = l.mean((0, 1))
                if method == "replay":
                    den = v
                    base = avg
                lo, hi = np.nanpercentile(100 * (1 - v / den), [2.5, 97.5], axis=0)
                for col, point, est, low, high in zip(
                    metrics, avg, 100 * (1 - avg / base), lo, hi
                ):
                    results.append(
                        [schedule, block, method, col, point, est, low, high]
                    )
    save(
        pd.DataFrame(
            results,
            columns="schedule block method metric mean gain_over_replay lo hi".split(),
        ),
        "replay",
    )


if __name__ == "__main__":
    replay()
