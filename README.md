# Synthetic Data for Foundation Models

[По-русски](README.ru.md) · [Reproduction guide](docs/reproduction.md) · [Generator literature](RQ3/generators.md) · [Study design](RQ3/capacity/README.md)

**Does matching financial statistics make synthetic training data more useful?** We replace 25% of training windows with synthetic paths, train the same forecasting model from scratch and evaluate it on later real returns. The panel covers US and Chinese equities, ETFs and other exchange-traded products.

The closest statistical match did not give the lowest return forecast error. Calibrating GJR-GARCH on multiresolution features scored highest on similarity. The Morel adaptation had the lowest mean CRPS at the two smaller model sizes. Stationary bootstrap led at one million parameters. The latter gain was **0.89%** over real-only training.

![Similarity and forecast gains for 14 recipes across three Transformer sizes](assets/forecast-gains.png)

[View the numerical table](RQ3/capacity/reported.csv) · [Compare separate training pools](RQ3/capacity/separate_banks.csv) · [See the pilot uncertainty estimates](RQ3/pilot/uncertainty_EN.png)

Positive values mean lower error. CRPS measures the forecast distribution of the next 20 days of cumulative log returns. QLIKE measures the forecast of their mean squared daily return. A better QLIKE can coexist with a worse absolute volatility error.

## Try it without market data

From a clone, run the following command with Python 3.10 or newer. It uses only the standard library.

~~~bash
python scripts/check_results.py
~~~

It checks the panel totals, reconstructs similarity from the 22 published distances, calculates gains from the 18,467-parameter pilot runs and checks the Markdown file links. The two larger configurations are documented with rounded results. To exercise training on all three sizes using a small simulated dataset, run the [six-run demo](docs/reproduction.md#training-demo).

## Follow the research

| Question | What we learned | Where to look |
|---|---|---|
| Are the six profiles P0–P5 elementary financial events? | Profiles change under refitting. Multiple interventions can produce P4. | [Discovery report](RQ3/discovery/README_RU.md) · [Interventions](RQ3/discovery/interventions.csv) |
| Which representations help? | Cont nearly matched all 62 features on order recognition. MRA plus scattering performed better on an unfamiliar three-day shock. | [Paired recognition scores](RQ3/pilot/representation.csv) |
| How are synthetic paths built? | One method selects GJR paths under statistical constraints. Another recombines fast, medium and slow components of different market windows. | [Generation code](RQ3/pilot/generate.py) · [Pilot brief](RQ3/pilot/BRIEF_EN.md) |
| How much does the definition of similarity matter? | Nine of the 22 diagnostics were partly predictable from the calibration features. Removing them changed the leader. | [Formula and audit](docs/similarity.md) · [All 22 weights](RQ3/capacity/weights22.csv) |
| Does increasing capacity help? | The effect depends on the generator and the number of distinct paths available. | [Size study](RQ3/capacity/README.md) · [Training code](RQ3/capacity/run.py) |

MRA denotes multiresolution analysis. SS denotes scattering spectra. Cont is a set of 17 project-specific proxies for stylized facts. The full representation also includes six local statistics.

## Experimental design

| Stage | Data or budget |
|---|---|
| Coverage | 13,681,279 daily returns, 3,824 instruments with eligible windows |
| Model fitting | 49,833 pre-2021 windows. Another 12,123 windows belong to reserved instruments and are excluded. |
| Statistical comparison | 16,233 windows in 2021–2023, scored separately by market |
| Forecast evaluation | 12,817 original test windows and 86,168 rolling forecasts in 2024–2026, including 16,925 forecasts on reserved instruments |
| Training | 128 observations of context, 20-day horizon, 400 updates × 128 windows, three initializations per condition |

The original 87-fit pilot includes GRU, different synthetic proportions and a real resampling control. The 279-fit size study repeats the small Transformer baseline. The two forecast grids also share history. Neither comparison provides two independent replications.

## Interpretation

Across the 14 recipes, the rank correlation of similarity with CRPS changed from +0.26 to −0.17 to −0.27 as model size increased. Removing KernelSynth and the mixture containing it changed the last two signs. Several recipes draw from the same GJR paths. These are descriptive results on related generators and a short historical test period.

The project investigates a question relevant to time-series foundation models through controlled, single-stage forecasting experiments. The largest model has 1,006,547 parameters. The study does not establish transfer after foundation-model pretraining or trading profitability.

## Project map

- [Original 125-product study](RQ3/README_RU.md) and [initial experimental proposal](RQ3/protocol.md)
- [Expanded panel and financial pattern discovery](RQ3/discovery/)
- [Generator benchmark, validation and 87-fit pilot](RQ3/pilot/)
- [Similarity audit and model size comparison](RQ3/capacity/)
- [Input requirements, public checks and limitations](docs/reproduction.md)

The public release contains research code, aggregate evidence and figures. Market histories, donor-level paths, model weights and run archives are excluded. The [evidence guide](docs/reproduction.md) separates what can be checked from this clone from the inputs required for a full rerun.

## Related work

[Chronos and KernelSynth](https://arxiv.org/abs/2403.07815) · [Scattering spectra](https://arxiv.org/abs/2204.10177) · [Mix, Don’t Pick](https://arxiv.org/abs/2606.09912) · [SFAG](https://arxiv.org/abs/2601.12990) · [SBBTS](https://arxiv.org/abs/2604.07159)

KernelSynth and Morel are adapted for returns. Mix4 contains four generators. The [literature table](RQ3/generators.md) distinguishes other candidate methods from the ones tested here.
