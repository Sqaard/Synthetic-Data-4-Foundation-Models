"""Rolling real-market sensitivity. No optimizer steps or model selection."""

from train import *


def daily():
    frames = []
    rows = []
    with np.load(data.cache / "daily.npz") as file:
        for key in file.files:
            a = file[key]
            a = a[a["date"] >= 20240101]
            dom = key.rsplit("_", 1)[0]
            if len(a) < 148:
                continue
            exclude = np.where(a["bad"])[0]
            for l, r in zip(np.r_[0, exclude + 1], np.r_[exclude, len(a)]):
                for i in range(l, r - 147, 20):
                    z = a[i : i + 148]
                    if z["r"][:128].std() < 1e-7 or np.sum(z["r"][:128] == 0) > 32:
                        continue
                    frames.append(z["r"])
                    rows.append(
                        [
                            key,
                            dom,
                            data.hold(key),
                            z["date"][0],
                            z["date"][127],
                            z["date"][128],
                            z["date"][-1],
                            z["pit"].all(),
                            z["conf"].any(),
                        ]
                    )
    dx = pd.DataFrame(
        rows,
        columns="key domain hold start origin first_target end pit conflict".split(),
    )
    assert (dx.first_target > dx.groupby("key").end.shift().fillna(0)).all()
    return dx, np.pad(np.array(frames), [(0, 0), (43, 0)])


def runs():
    r = pd.concat(
        [pd.read_csv(f) for f in sorted(P.glob("runs_*.csv"))], ignore_index=True
    )
    assert len(r) == 84 and not r.duplicated(["arch", "method", "share", "seed"]).any()
    return r


def rolling():
    started = time.time()
    dx, x = daily()
    print(dx.groupby("domain").size(), flush=True)
    dx.to_csv(C / "rolling.csv", index=False)
    np.save(C / "rolling.npy", x)
    vx, vy, h = pack(x)
    y = vy.numpy().astype(float)
    m, a = source()
    tx = pack(a[m["eval"]])[0]
    for i, r in enumerate(runs().itertuples()):
        model = {"transformer": Transformer, "gru": GRU}[r.arch]()
        model.load_state_dict(
            torch.load(
                C / f"model_{r.arch}_{r.method}_{r.share}_{r.seed}.pt",
                weights_only=True,
            )
        )
        with np.load(namepath(r.arch, r.method, r.share, r.seed)) as z:
            for k, val in zip(["mu", "sd", "var"], preds(model, tx[:512])):
                np.testing.assert_allclose(z[k][:512], val, atol=1e-5)
        mu, s, v = preds(model, vx)
        l = evaluate(y, h, mu, s, v)
        assert np.isfinite(l).all()
        np.save(
            C / f"roll_{r.arch}_{r.method}_{r.share}_{r.seed}.npy", l.astype("float32")
        )
        if i % 3 == 2:
            print(
                i + 1,
                r.arch,
                r.method,
                r.share,
                round(time.time() - started, 2),
                flush=True,
            )


if __name__ == "__main__":
    rolling()
