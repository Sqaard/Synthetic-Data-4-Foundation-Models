from common import *
import torch, math, time
from torch import nn
from scipy.special import ndtr

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
B = 128
STEPS = 400


def pack(x):
    # All statistics of scale available before the forecast origin. Last 20 observations are hidden from input.
    v = x[:, 43:171]
    h = np.sqrt((v * v).mean(1)).clip(1e-8)
    z = v / h[:, None]
    features = np.concatenate(
        (z.reshape(-1, 16, 8), np.log(0.1 + np.abs(z)).reshape(-1, 16, 8)), 2
    )
    y = x[:, 171:] / h[:, None]
    return (
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(
            np.column_stack([y.sum(1) / np.sqrt(20), (y * y).mean(1)]),
            dtype=torch.float32,
        ),
        h,
    )


class Transformer(nn.Module):
    def __init__(self, width=32, depth=2):
        super().__init__()
        self.proj = nn.Linear(16, width)
        self.pos = nn.Parameter(torch.randn(1, 16, width) * 0.02)
        self.layers = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    width,
                    4,
                    2 * width,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, 3))

    def forward(self, x):
        h = self.layers(self.proj(x) + self.pos)
        return self.head(torch.cat([h.mean(1), h[:, -1]], 1))


class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.r = nn.GRU(16, 68, batch_first=True)
        self.head = nn.Linear(68, 3)

    def forward(self, x):
        return self.head(self.r(x)[0][:, -1])


def unpack(o):
    mu, logs, logv = o.unbind(-1)
    return mu, logs.clamp(-3, 3).exp(), logv.clamp(-6, 6).exp()


def loss(o, y):
    mu, sig, v = unpack(o)
    z = (y[:, 0] - mu) / sig
    crps = sig * (
        z * torch.erf(z / math.sqrt(2))
        + math.sqrt(2 / math.pi) * torch.exp(-0.5 * z**2)
        - 1 / math.sqrt(math.pi)
    )
    return (crps + 0.25 * (v.log() + y[:, 1] / v)).mean()


def crps(y, mu, s):
    z = (y - mu) / s
    return s * (
        z * (2 * ndtr(z) - 1)
        + np.sqrt(2 / np.pi) * np.exp(-z * z / 2)
        - 1 / np.sqrt(np.pi)
    )


def evaluate(y, h, mu, s, v):
    # Return and volatility are evaluated in basis points, risk as daily RMS.
    target = y[:, 0] * h * np.sqrt(20) * 1e4
    a = h * np.sqrt(20) * 1e4
    ratio = y[:, 1].clip(1e-10) / v
    return np.stack(
        [
            crps(target, mu * a, s * a),
            abs(target - mu * a),
            ratio - np.log(ratio) - 1,
            abs(np.sqrt(y[:, 1]) - np.sqrt(v)) * h * 1e4,
            crps(y[:, 0], mu, s),
        ],
        axis=1,
    )


metrics = ["CRPS_bp", "MAE_bp", "QLIKE", "risk_MAE_bp", "CRPS_norm"]


def plan(m):
    tr = m[m.train]
    rng = np.random.default_rng(2502)
    ids = np.concatenate([rng.permutation(len(tr)) for _ in range(2)])[
        : B * STEPS
    ].reshape(STEPS, B)
    dom = pd.Categorical(tr.domain, categories=G).codes.astype(int)
    # matched replacement by market, identical positions across generators and model seeds
    synth = rng.integers(3 * N, size=ids.shape) + dom[ids] * (3 * N)
    return ids, synth


def preds(model, x):
    model.eval()
    with torch.no_grad():
        u = torch.cat([model(z) for z in x.split(512)])
        return [z.numpy().astype(float) for z in unpack(u)]


def namepath(arch, method, share, seed):
    return C / f"pred_{arch}_{method}_{share}_{seed}.npz"


def fit(model, share, real, syn, ids, sid, steps=STEPS):
    """Train one initialized model with a fixed, paired replacement schedule."""
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    r = round(share / 100 * B)
    tx, ty = real[:2]
    if r:
        sx, sy = syn[:2]
    losses = []
    for i in range(steps):
        xx = tx[ids[i]]
        yy = ty[ids[i]]
        if r:
            xx[-r:] = sx[sid[i, -r:]]
            yy[-r:] = sy[sid[i, -r:]]
        opt.param_groups[0]["lr"] = (
            0.001
            * min(1, (i + 1) / 25)
            * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * i / steps)))
        )
        opt.zero_grad(set_to_none=True)
        obj = loss(model(xx), yy)
        obj.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(obj.detach()))
    assert np.isfinite(losses).all()
    return losses


def train(arch, method, share, seed, real, syn, test, ids, sid, steps=STEPS):
    torch.manual_seed(seed)
    model = {"transformer": Transformer, "gru": GRU}[arch]()
    npar = sum(u.numel() for u in model.parameters())
    losses = fit(model, share, real, syn, ids, sid, steps)
    vx, vy, h = test
    r = round(share / 100 * B)
    mu, s, v = preds(model, vx)
    l = evaluate(vy.numpy().astype(float), h, mu, s, v)
    assert np.isfinite(l).all()
    if steps == STEPS:
        np.savez(
            namepath(arch, method, share, seed),
            mu=mu,
            sd=s,
            var=v,
            losses=l,
            train=losses,
        )
        torch.save(model.state_dict(), C / f"model_{arch}_{method}_{share}_{seed}.pt")
    return [
        arch,
        method,
        share,
        seed,
        npar,
        steps,
        r * steps,
        steps * (B - r),
        np.mean(losses[-40:]),
        *l.mean(0),
    ]


def jobs(arch="transformer", share=25, mode="base"):
    start = time.time()
    m, x = source()
    test = pack(x[m["eval"]])
    real = pack(x[m.train])
    ids, sid = plan(m)
    ids = torch.from_numpy(ids)
    sid = torch.from_numpy(sid)
    if mode == "test":
        print(
            train(arch, "real", 0, 43, real, None, test, ids, sid, 50),
            time.time() - start,
            flush=True,
        )
        return
    rows = []
    choices = (methods if share == 25 else methods[1:]) if mode == "base" else extras
    for method in choices:
        dose = share if method != "real" else 0
        if method == "mixed" and not bank(method, G[-1], 2).exists():
            raise FileNotFoundError(
                "Build the Morel and other banks first, then run generate.py --mix"
            )
        syn = (
            pack(np.vstack([read(method, d, j) for d in G for j in range(3)]))
            if dose
            else None
        )
        for seed in SEEDS:
            row = train(arch, method, dose, seed, real, syn, test, ids, sid)
            print(
                method,
                seed,
                round(time.time() - start, 1),
                np.round(row[-5:], 5),
                flush=True,
            )
            rows.append(row)
            save(
                pd.DataFrame(
                    rows,
                    columns=[
                        "arch",
                        "method",
                        "share",
                        "seed",
                        "params",
                        "steps",
                        "synthetic",
                        "real",
                        "final_loss",
                        *metrics,
                    ],
                ),
                f"runs_{arch}_{share}_{mode}",
            )


if __name__ == "__main__":
    jobs(
        *sys.argv[1:2],
        **({"share": int(sys.argv[2])} if len(sys.argv) > 2 else {}),
        **({"mode": sys.argv[3]} if len(sys.argv) > 3 else {}),
    )
