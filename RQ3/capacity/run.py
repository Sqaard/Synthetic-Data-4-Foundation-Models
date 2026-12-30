"""Run a public synthetic smoke test or repeat the size sweep with prepared private banks."""

from pathlib import Path
import argparse
import sys
import csv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pilot"))
from common import C, G, N, SEEDS, extras, methods, np, read, source
from train import (
    B,
    STEPS,
    Transformer,
    evaluate,
    fit,
    metrics,
    pack,
    plan,
    preds,
    torch,
)

SIZES = {"18k": (32, 2, 18467), "100k": (64, 3, 103171), "1m": (176, 4, 1006547)}
SEPARATE = ("kernel", "mixed", "composed", "calibrated", "replay")


def jobs():
    """Yield (label, bank, seed). Each real baseline is shared across banks."""
    for label in [*methods, *extras, "replay"]:
        for b in [-1, 0, 1, 2] if label in SEPARATE else [-1]:
            for seed in SEEDS:
                yield label, b, seed


def select_bank(idx, b, n=N):
    if b == -1:
        return idx
    if b not in (0, 1, 2):
        raise ValueError("Expected a bank index from 0 to 2")
    return idx // (3 * n) * (3 * n) + b * n + idx % n


def train_one(size, seed, real, synthetic, ids, sid, steps=STEPS):
    width, depth, expected = SIZES[size]
    torch.manual_seed(seed)
    net = Transformer(width, depth)
    assert sum(p.numel() for p in net.parameters()) == expected
    share = 25 if synthetic is not None else 0
    fit(net, share, real, synthetic, ids, sid, steps)
    return net


def score(net, test):
    x, y, h = test
    losses = evaluate(y.numpy().astype(float), h, *preds(net, x))
    if not np.isfinite(losses).all():
        raise ValueError("Non-finite losses")
    return losses


def demo():
    """Only exercise the code path. This toy process is unrelated to the historical results."""
    rng = np.random.default_rng(832)

    def sample(n):
        innovations = rng.standard_t(6, size=(n, 191)) * 0.01
        scale = np.exp(0.18 * rng.normal(size=(n, 1)))
        return pack(innovations * scale)

    train, bank, test = sample(512), sample(256), sample(96)
    steps = 3
    ids = torch.tensor(rng.integers(512, size=(steps, B)))
    sid = torch.tensor(rng.integers(256, size=(steps, B)))
    print("Smoke test only. Both training pools and the test set are simulated.")
    for size, (_, _, count) in SIZES.items():
        for label, syn in [("reference", None), ("25% replaced", bank)]:
            net = train_one(size, 43, train, syn, ids, sid, steps)
            crps, _, qlike, *_ = score(net, test).mean(0)
            print(
                f"{count:>9,} parameters | {label:<12} | CRPS {crps:7.2f} bp | QLIKE {qlike:.4f}"
            )


def replay(x, dom):
    rows = []
    for i, market in enumerate(G):
        positions = np.flatnonzero(dom == market)
        for j in range(3):
            rng = np.random.default_rng(9122 + i * 100 + j)
            rows.extend(rng.choice(positions, N, replace=len(positions) < N))
    return x[rows]


def experiment(sizes):
    if not (C / "rolling.npy").exists():
        raise SystemExit(
            "The historical study requires private windows and banks. See docs/reproduction.md, or use --demo."
        )
    m, x = source()
    raw = x[m.train]
    train = pack(raw)
    tests = {
        "original": pack(x[m["eval"]]),
        "rolling": pack(np.load(C / "rolling.npy", mmap_mode="r")),
    }
    ids, sid = map(torch.from_numpy, plan(m))
    dest = HERE.parents[1] / "outputs" / "capacity"
    dest.mkdir(parents=True, exist_ok=True)
    for size in sizes:
        current = None
        for method, b, seed in jobs():
            out = dest / f"{size}_{method}_{b}_{seed}.csv"
            if out.exists():
                continue
            if current != method:
                if method == "real":
                    syn = None
                elif method == "replay":
                    syn = pack(replay(raw, m[m.train].domain.values))
                else:
                    syn = pack(
                        np.vstack([read(method, d, j) for d in G for j in range(3)])
                    )
                current = method
            net = train_one(size, seed, train, syn, ids, select_bank(sid, b))
            rows = []
            for label, test in tests.items():
                l = score(net, test)
                rows.append([size, method, b, seed, label, len(l), *l.mean(0)])
            tmp = out.with_suffix(".tmp")
            with tmp.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    ["size", "method", "bank", "seed", "schedule", "n", *metrics]
                )
                w.writerows(rows)
            tmp.replace(out)
            print(out.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--demo",
        action="store_true",
        help="Use generated toy data and three steps per run.",
    )
    mode.add_argument(
        "--historical",
        action="store_true",
        help="Use privately prepared data and the full 400-step schedule.",
    )
    parser.add_argument(
        "--size",
        choices=list(SIZES),
        action="append",
        help="Historical mode only. By default all three sizes run.",
    )
    args = parser.parse_args()
    if args.demo:
        demo()
    else:
        experiment(args.size or list(SIZES))
