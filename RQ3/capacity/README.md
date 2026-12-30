# Scaling the forecasting model

[Русский отчёт](README_RU.md) · [Similarity audit](../../docs/similarity.md) · [Public evidence](../../docs/reproduction.md)

The table gives the percentage reduction in error relative to the real-only Transformer of the same size. The protocol holds the number of training examples and optimizer updates fixed. Compute per update grows with width and depth. The model uses four attention heads, 16 patches of eight days and separate outputs for a Gaussian 20-day return distribution and the daily second moment.

| Parameters | Width | Layers | Real-only CRPS, bp | Lowest mean CRPS, bp | Recipe |
|---:|---:|---:|---:|---:|---|
| 18,467 | 32 | 2 | 622.55 | 619.02 | Morel adaptation |
| 103,171 | 64 | 3 | 621.14 | 618.35 | Morel adaptation |
| 1,006,547 | 176 | 4 | 623.59 | 618.04 | Stationary bootstrap |

![All 14 generator comparisons](../../assets/forecast-gains.png)

## Why two sets of results?

**Fixed pool, 144 fits.** Fourteen generator recipes and two real controls × three sizes × three initialization seeds. Each recipe combines three independently sampled banks per market. A batch uses 96 real windows and 32 substituted examples for 400 updates. The main real-only control keeps all 128 real examples. The second real control replaces 32 positions with resampled real data.

**Separate banks, 135 fits.** Four generator recipes and the matched real resampling control × three sizes × three bank indices × three seeds. The same baseline is reused within each size and seed. The number of distinct synthetic indices seen per run falls from 5,753 to 2,487. The second series therefore probes both bank composition and diversity. Both series reuse source data and generator fits.

| CRPS gain with profile-matched composition | 18,467 | 103,171 | 1,006,547 |
|---|---:|---:|---:|
| Fixed pool | +0.14% | +0.10% | +0.37% |
| Separate banks | +0.23% | −0.08% | −0.13% |

For the largest model on the fixed pool, the paired 95% interval for the +0.37% gain was +0.01% to +0.85%. The interval adjusted across 84 comparisons was −0.34% to +1.07%. The observed gain did not survive this adjustment. Six-month calendar blocks and initialization resampling were used in the reported analysis.

## Reading the files

- [reported.csv](reported.csv) and [separate_banks.csv](separate_banks.csv) transcribe rounded study results. Each column gives percentage error reduction and names the exact parameter count. A value of 0.37 means a reduction of 0.37%. The individual large-model forecasts and run archives are outside this release.
- [run.py](run.py) runs the three sizes using the [pilot training loop](../pilot/train.py). Its demo uses a fixed artificial dataset. Historical mode needs the original input panels and synthetic banks.
- [similarity.py](similarity.py) rebuilds the ranking from the published pilot tables. [overlap.py](overlap.py) requires the underlying features and returns.
- [rank_sensitivity.csv](rank_sensitivity.csv) reports rank changes under alternative weights. [overlap.csv](overlap.csv) reports out-of-period predictability of the diagnostics.

The same historical forecast period was used throughout. A stronger test would vary the generated data independently while holding unique path counts constant and evaluate on a fresh period.
