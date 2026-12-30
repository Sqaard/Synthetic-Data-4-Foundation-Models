"""Same calendar comparison and independent numerical checks."""

from panel import *

d = pd.read_csv(out / "rolling_losses.csv", dtype={"asset": str})
d = d[d["filter"] == "filtered"].copy()
d["month"] = d.end.str[:7]
d["category"] = np.where(
    d.asset.isin("AGG GLD HYG IEF LQD SHY SLV TIP TLT USO UUP VXX".split()),
    "non_equity",
    "equity",
)
d["delta"] = d.full - d.history
p = (
    d.groupby(["month", "panel", "category", "asset"])
    .delta.mean()
    .groupby(level=[0, 1, 2])
    .mean()
    .unstack([1, 2])
)
p.columns = ["_".join(c) for c in p.columns]
rows = []
for label, a in [
    ("equity", p[["core_equity", "extra_equity"]].dropna()),
    ("together", p.dropna()),
]:
    a = a.copy()
    a["gap"] = a.extra_equity - a.core_equity
    n = len(a)
    rng = np.random.default_rng(154)
    ix = ((rng.integers(n, size=(5000, (n + 5) // 6, 1)) + np.arange(6)) % n).reshape(
        5000, -1
    )[:, :n]
    for key in a:
        lo, hi = np.quantile(a[key].values[ix].mean(1), [0.025, 0.975])
        rows.append(
            dict(sample=label, months=n, series=key, mean=a[key].mean(), lo=lo, hi=hi)
        )
s = pd.DataFrame(rows)
print(s.to_string(index=False))
s.to_csv(out / "matched.csv", index=False)
w = pd.read_csv(out / "windows.csv")
f = pd.read_csv(out / "forecast_losses.csv")
t = pd.read_csv(out / "instruments.csv")
m = pd.read_csv(out / "sources.csv")
assert (
    t.n.sum() == m.used.sum()
    and t.asset.is_unique
    and set(t.asset) == set(w.asset) == set(d.asset)
)
assert not w.duplicated(["asset", "end"]).any()
assert (w.start < w.end).all()
assert (w.dropna().end < w.dropna().target_end).all()
assert (f.target_end > f.end).all()
assert set(t[t.panel == "core"].asset) == set(f[f.panel == "core"].asset)
for z in [d, f]:
    assert (
        z[["history", "local", "multiscale", "full", "cont_local"]].to_numpy() >= 0
    ).all()
q = f.merge(w, on=["end", "asset"], validate="one_to_one")
assert (q.start >= "2024-01-01").all() and not q.flagged.any()
np.testing.assert_allclose(
    q.naive21, q.y_x / q.v21 - np.log(q.y_x / q.v21) - 1, atol=1e-10
)
print("checks passed")
