from data import *

sys.path[:0] = [str(repo / "scripts/primitive_lab")]
import wide as w
from numba import njit
from scipy.spatial.distance import cdist
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import time


@njit
def extrema(a):
    s = low = high = dd = du = 0.0
    for y in a:
        s += y
        high = max(high, s)
        low = min(low, s)
        dd = max(dd, high - s)
        du = max(du, s - low)
    return dd, du


@njit
def perm(x, seed):
    np.random.seed(seed)
    a = x.copy()
    for v in a:
        d, u = extrema(v)
        for t in range(256):
            i = np.random.randint(128)
            j = (i + np.random.randint(1, 128)) % 128
            v[i], v[j] = v[j], v[i]
            e, f = extrema(v)
            if abs(d - e) > 1e-10 or abs(u - f) > 1e-10:
                v[i], v[j] = v[j], v[i]
    return a


def raw(x):
    return np.vstack(
        [
            w.cat(w.blocks(t, 3, False), "MSCL")
            for t in np.array_split(x, 1 + len(x) // 320)
        ]
    )


def old(z):
    p = dict(np.load(w.R / "model128.npz"))
    return np.clip(
        (z - np.hstack([p[k] for k in "MSCL"])[0])
        / np.hstack([p[k] for k in "MSCL"])[1],
        -5,
        5,
    ) / np.sqrt(np.repeat([16, 23, 17, 6], [16, 23, 17, 6]))


C = np.load(w.R / "supported.npz")["centers"]


def labels(z):
    return cdist(old(z), C).argmin(1)


def run(i):
    x = np.load(cache / "paths.npy", mmap_mode="r")[i : i + 1200]
    x = x[:, 63:] / x[:, :63].std(1, ddof=1)[:, None]
    z = raw(x)
    y = perm(x, 93 + i)
    a = raw(y)
    np.testing.assert_allclose(a[:, 56:], z[:, 56:], atol=1e-8)
    np.testing.assert_allclose(a[:, 39:46], z[:, 39:46], atol=1e-8)
    a[:, 56:] = z[:, 56:]
    a[:, 39:46] = z[:, 39:46]
    return z, a, (x != y).sum(1)


if __name__ == "__main__":
    n = len(np.load(cache / "paths.npy", mmap_mode="r"))
    print(n, flush=True)
    start = time.time()
    with ProcessPoolExecutor(4) as pool:
        batches = []
        for i, b in enumerate(pool.map(run, range(0, n, 1200))):
            batches.append(b)
            if i % 8 == 0:
                print(i, round(time.time() - start, 1), flush=True)
    z, a, m = [np.concatenate(v) for v in zip(*batches)]
    np.savez(cache / "features.npz", real=z, matched=a, changed=m)
    print("Done", m.mean(), (m == 0).sum())
