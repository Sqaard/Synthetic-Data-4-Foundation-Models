from rolling import *
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED


def verify():
    m, x = source()
    dx = pd.read_csv(C / "rolling.csv")
    assert (dx.start >= 20240101).all() and (dx.origin < dx.first_target).all()
    print(
        "Rolling schedule",
        dx.groupby("domain")
        .agg(
            n=("key", "size"),
            assets=("key", "nunique"),
            hold=("hold", "sum"),
            first=("first_target", "min"),
            last=("end", "max"),
        )
        .to_string(),
    )
    assert set(dx[dx.hold].key).isdisjoint(m[m.train].key)
    for col in ["train", "quality", "eval"]:
        sub = m[m[col]]
        print(
            col,
            len(sub),
            sub.key.nunique(),
            sub.hold.sum(),
            sub.end.min(),
            sub.end.max(),
        )
    a = m[m["eval"]].end // 100
    print("Top six calendar months", a.value_counts().head(6).sum() / len(a))
    assert np.allclose(
        pd.read_csv(D / "gjr_fits.csv").set_index("domain").n,
        m[m.train].groupby("domain").size(),
    )
    ledger = pd.read_csv(P / "donors.csv")
    ids = ledger[["anchor", "fast", "middle", "slow"]].values
    assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all() and m.train.values[
        ids
    ].all()
    assert (m.domain.values[ids] == ledger.domain.values[:, None]).all()
    assert len(ids) == 2 * len(G) * N * 3
    print("Distinct within-row train-only donors", len(ids))
    print("Exact model exposure counts")
    a, b = plan(m)
    assert np.array_equal(
        pd.Categorical(m[m.train].domain, categories=G).codes[a], b // (3 * N)
    )
    for k in (0, 32, 64):
        print(
            k,
            "per batch",
            len(np.unique(a[:, : 128 - k])),
            "unique real",
            len(np.unique(b[:, 128 - k :])),
            "unique synthetic",
        )
    jobs = runs()
    assert (jobs.steps == 400).all() and (jobs.synthetic + jobs.real == 51200).all()
    assert (jobs.synthetic == 512 * jobs.share).all()
    assert jobs.groupby("arch").params.nunique().eq(1).all()
    assert (
        jobs.groupby(["arch", "method", "share"])
        .seed.apply(lambda s: sorted(s.tolist()) == SEEDS)
        .all()
    )
    print("Runs", jobs.groupby(["arch", "share"]).size())
    for d in G:
        for j in range(3):
            for k in methods[1:] + extras:
                v = read(k, d, j)
                assert v.shape == (N, 191) and np.isfinite(v).all()
            rng = np.random.default_rng(171 + j)
            t = np.vstack(
                [
                    read(k, d, j)[rng.choice(N, N // 4, replace=False)]
                    for k in ["kernel", "stationary", "gjr", "morel"]
                ]
            )
            np.testing.assert_array_equal(
                read("mixed", d, j), rng.permutation(t, axis=0)
            )
    print("12 equal mixes checked and all 168 banks verified")
    ab = pd.read_csv(P / "ablation.csv")
    assert len(ab) == 324
    u = ab[ab.domain == "all"].pivot(
        index=["task", "mechanism"], columns="view", values="score"
    )
    u.loc[("Transfer", "average"), :] = u.xs("unseen", level=1).mean()
    u.to_csv(P / "representation.csv")
    print(u.round(4))
    f = pd.read_csv(P / "fit.csv")
    print("Improved after selection", sum(f.selected < f.start), "of", len(f))
    l = pd.read_csv(P / "morel_loss.csv")
    assert len(l) == 96 and (l.final < l.initial).all()
    replay = pd.read_csv(P / "replay.csv")
    assert len(replay) == 320
    assert (replay.loc[replay.method == "replay", "gain_over_replay"] == 0).all()
    assert sorted(pd.read_csv(P / "replay_seeds.csv").seed) == SEEDS
    print("3 additional real replay runs checked")
    for name in [
        "quality_weighted",
        "associations",
        "intervals",
        "performance",
        "paired",
        "months",
        "baselines",
        "replay",
    ]:
        t = pd.read_csv(P / (name + ".csv"))
        assert not t.isna().any().any(), name
        assert np.isfinite(t.select_dtypes(include=np.number).values).all()
    print("All checks passed", flush=True)


def archive():
    # Only model artifacts, generated paths and predictions. Rebuild rolling inputs from discovery data.
    files = [
        v
        for v in C.iterdir()
        if v.suffix in (".npy", ".pt", ".npz", ".csv") and v.name != "rolling.npy"
    ]
    assert len(files) == 168 + 87 * 3 + 2
    with ZipFile(
        P / "artifacts.zip", "w", compression=ZIP_DEFLATED, compresslevel=2
    ) as z:
        manifest = []
        for f in sorted(files):
            b = f.read_bytes()
            manifest.append([f.name, len(b), sha256(b).hexdigest()])
            z.writestr(f.name, b)
    save(pd.DataFrame(manifest, columns=["file", "size", "sha256"]), "manifest")
    with ZipFile(P / "artifacts.zip") as z:
        assert z.testzip() is None
    print("Archived and CRC checked", len(files), "artifacts")


if __name__ == "__main__":
    verify()
    if "--archive" in sys.argv:
        archive()
