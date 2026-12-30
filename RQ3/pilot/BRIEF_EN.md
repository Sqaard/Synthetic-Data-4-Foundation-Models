# Does financial realism predict forecast quality?

**Pilot finding.** We can make synthetic paths closer to real returns on held-out statistics. That improvement did not reliably translate into lower forecast error. The best statistical match and the lowest mean forecast error came from different generators.

## What this adds

[Mix, Don’t Pick](https://arxiv.org/abs/2606.09912) compares 11 generator families across two time-series foundation models. [SFAG](https://arxiv.org/abs/2601.12990) incorporates stylized facts into generation, and [SBBTS](https://arxiv.org/abs/2604.07159) evaluates financial data augmentation. Our question is narrower. If we hold the underlying generator fixed and change which financial structure it preserves, what changes in held-out fidelity and forecasting? We also test whether combining components from similar market windows is useful.

## Design

The local panel contains 13.68 million daily returns and 3,824 eligible US and Chinese equities and exchange-traded products. We used 49,833 training windows before 2021 and 16,233 windows in 2021–2023 for external fidelity checks. We evaluated 12,817 windows in 2024–2026 and added a rolling sensitivity analysis because six calendar months accounted for 97% of the original forecast endpoints. The latter gives 86,168 forecasts with non-overlapping 20-day targets per asset, including 16,925 forecasts on 643 reserved symbols.

The main comparison uses a small Transformer trained from scratch for 400 steps, with 128 days of context and a 20-day horizon. Each generator replaces the same 25% of examples within market. Three initializations share one fixed corpus. We trained 87 models including extra calibration variants, a 50% dose, GRU and a real-data resampling control. This is a single-stage forecasting pilot. It does not measure transfer after large-scale foundation-model pretraining.

## Three findings

1. **Representation depends on the task.** Cont and all 62 features scored 74.7% and 74.9% on matched order recognition. For a new three-day shock, MRA plus scattering scored 83.9% versus 54.2% for Cont. These are paired discrimination rates on controlled interventions. No elementary financial mechanism has been established.
2. **Fidelity can improve without a forecast gain.** Calibrating GJR-GARCH-t on MRA reduced the independent statistical distance from 0.239 to 0.187. Combining market components within similar profiles reduced distance from 0.210 to 0.195 relative to unconstrained composition, while rolling CRPS rose from 620.74 to 621.67 basis points.
3. **Rankings change with the evaluation schedule.** Across 14 related recipes, Spearman correlation between similarity and CRPS was −0.31 on the original grid and +0.26 on the rolling grid. For the six core generators, rolling correlation was −0.09. Similarity in temporal statistics tracked QLIKE in Chinese equities (−0.82) but had a different association in US equities (+0.22). These are exploratory, dependent comparisons.

![Measured similarity and rolling forecast errors](similarity_EN.png)

## How large were the gains?

| Training data | Rolling CRPS in bp | Relative CRPS gain | Paired 95% interval for gain | QLIKE |
|---|---:|---:|---:|---:|
| Real only | 622.55 | — | — | 0.3571 |
| Real with repeated sampling | 621.19 | 0.22% | — | 0.3560 |
| 25% Morel adaptation | 619.02 | 0.57% | −0.14 to 1.24% | 0.3560 |
| 25% stationary bootstrap | 619.75 | 0.45% | −0.12 to 0.92% | 0.3524 |
| 25% GJR-GARCH-t | 619.97 | 0.41% | −0.45 to 1.18% | 0.3560 |
| 25% GJR calibrated on 62 features | 620.87 | 0.27% | −0.21 to 0.70% | 0.3563 |
| 25% profile-based composition | 621.67 | 0.14% | −0.09 to 0.36% | 0.3564 |

Lower losses are better. Against repeated real sampling, the last two CRPS gains were +0.05% and −0.08%. The corresponding intervals included zero. A simple zero-mean Gaussian forecast with trailing 128-day RMS gave CRPS 621.20 and MAE 849.16 bp. Its MAE was lower than that of every 25% Transformer variant.

![Paired pointwise intervals](uncertainty_EN.png)

Intervals use calendar blocks of six months and paired initialization resampling. Simultaneous intervals across 28 comparisons were sensitive to block length. All included zero with three-month blocks. The historical panel has been used in earlier research. The effective number of independent time periods is small.

**Decision for the next study.** Keep MRA and scattering for targeted shock tests. Freeze a market-specific hypothesis before collecting a fresh time period. Regenerate corpora independently and compare against both plain GJR and repeated real sampling before scaling up. The current results do not establish superiority of the proposed generators.

[Full results](performance.csv) · [Paired estimates](intervals.csv) · [Simultaneous intervals](simultaneous.csv) · [Protocol in Russian](METHODS_RU.md)
