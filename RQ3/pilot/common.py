import os, sys, tempfile
from pathlib import Path

for k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[k] = "1"
P = Path(__file__).resolve().parent
D = P.parent / "discovery"
sys.path[:0] = [str(D)]
import numpy as np, pandas as pd
import data

C = data.panel.base / "cache" / "pilot"
C.mkdir(parents=True, exist_ok=True)
G = ["US", "CN", "ETF_US", "ETF_CN"]
SEEDS = [43, 71, 109]
N = 1024
methods = ["real", "kernel", "stationary", "gjr", "mixed", "calibrated", "composed"]
extras = ["iid", "morel", "local", "cont", "mra", "ss", "ms", "independent"]


def save(a, file):
    pd.DataFrame(a).to_csv(P / (file + ".csv"), index=False)


def source():
    m = pd.read_csv(D / "windows.csv")
    x = np.load(data.cache / "paths.npy", mmap_mode="r")
    assert len(m) == len(x) == 91006 and np.allclose(m.sd, x[:, :63].std(1, ddof=1))
    m["train"] = (m.split == "dev") & ~m.hold
    m["quality"] = m.split == "val"
    m["eval"] = m.split == "test"
    assert (
        m[m.train].end.max() < m[m.quality].scale_start.min()
        and m[m.quality].end.max() < m[m["eval"]].scale_start.min()
    )
    assert set(m[m.train].key).isdisjoint(m[m.hold].key)
    return m, x


def normalize(x):
    return x[:, 63:] / x[:, :63].std(1, ddof=1).clip(1e-8)[:, None]


def bank(method, dom, j):
    return C / f"{method}_{dom}_{j}.npy"


def put(method, dom, j, v):
    assert v.shape == (N, 191) and np.isfinite(v).all() and np.min(v.std(1)) > 1e-7, (
        method,
        dom,
        j,
    )
    np.save(bank(method, dom, j), v.astype("float32"))


def read(method, dom, j):
    return np.load(bank(method, dom, j)).astype(float)


def inputs():
    m, x = source()
    a = (
        m.groupby(["domain", "split", "hold"])
        .agg(
            n=("key", "size"),
            assets=("key", "nunique"),
            first=("scale_start", "min"),
            last=("end", "max"),
        )
        .reset_index()
    )
    print(a.to_string(index=False))
    save(a, "split")


if __name__ == "__main__":
    inputs()
