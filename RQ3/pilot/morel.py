from common import *
import time, types, torch

torch.set_num_threads(2)
sys.path.insert(
    0,
    str(
        os.environ.get("RQ3_SCATTERING", data.panel.bridge / "work/scattering_spectra")
    ),
)
# Skip optional example price files. The model and the scattering loss are loaded from the local author package.
dummy = types.ModuleType("scatspectra.data")
dummy.snp_data = dummy.snp_vix_data = None
sys.modules["scatspectra.data"] = dummy
from scatspectra.frontend import Model, compute_sigma2


def synth(ref, seed, n=1024):
    torch.manual_seed(seed)
    x = torch.from_numpy(ref[:, None, :].astype("float32"))
    with torch.no_grad():
        power = compute_sigma2(
            x[:512], 3, 1, "battle_lemarie", 0.425, True, False, 128, False
        ).mean(0, keepdims=True)
        model = Model(
            T=191,
            N=1,
            norm_on_the_fly=False,
            gen_log_returns=True,
            model_type="scat_spectra",
            sigma2=power,
            estim_operator=None,
            A=None,
            r=2,
            J=3,
            Q=1,
            wav_type="battle_lemarie",
            wav_norm="l1",
            high_freq=0.425,
            rpad=True,
            multivariate_model=False,
            qs=None,
            coeff_types=None,
            dtype=x.dtype,
            histogram_moments=False,
            histogram_norm=None,
            skew_redundance=True,
            nchunks=128,
        )
        target = torch.stack([model(t).y.mean(0) for t in x.split(128)]).mean(0)

    def obj(u):
        return (
            model(u).y.mean(0) - target
        ).abs().square().mean() / target.abs().square().mean()

    paths = []
    diag = []
    for j in range(n // 128):
        u = torch.randn(128, 1, 191, requires_grad=True)
        opt = torch.optim.LBFGS(
            [u],
            max_iter=32,
            history_size=10,
            line_search_fn="strong_wolfe",
            tolerance_change=1e-12,
            tolerance_grad=1e-10,
        )

        def fn():
            opt.zero_grad()
            v = obj(u)
            v.backward()
            return v

        ini = opt.step(fn).item()
        with torch.no_grad():
            end = obj(u).item()
        diag.append([np.sqrt(ini), np.sqrt(end)])
        paths.append(u.detach().numpy()[:, 0, :191])
    return np.vstack(paths), np.array(diag)


def main(smoke=False):
    t = time.time()
    m, x = source()
    results = []
    for dom in G:
        ids = m.index[m.train & (m.domain == dom)].values
        train = x[ids]
        rms = np.sqrt(
            pd.Series((train**2).mean(1), index=ids).groupby(m.key).transform("mean")
        ).values
        pool = train / rms[:, None]
        for j in range(3):
            rng = np.random.default_rng(711 + j)
            ref = pool[rng.choice(len(pool), 1024, replace=len(pool) < 1024)]
            v, d = synth(ref, 720 + j, 128 if smoke else N)
            print(dom, j, d.mean(0), v.std(), time.time() - t, flush=True)
            if smoke:
                return
            put("morel", dom, j, v)
            for b, (pre, post) in enumerate(d):
                results.append(
                    dict(domain=dom, bank=j, batch=b, initial=pre, final=post)
                )
            save(results, "morel_loss")


if __name__ == "__main__":
    main("--test" in sys.argv)
