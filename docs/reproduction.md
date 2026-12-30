# Reproduction guide

All commands below start at the repository root. The public checks run offline once the required Python packages are installed.

| Level | Available from a clean clone | Additional inputs |
|---|---|---|
| Published evidence | Check sample sizes, per-seed pilot gains, 22-feature similarity and links | Python 3.10+ |
| Weight sensitivity | Rebuild rankings and 10,000 group-weight draws | NumPy, pandas and SciPy |
| Training demo | Exercise all three networks and the paired replacement scheme | PyTorch and the numerical stack |
| Historical study | Source for panel preparation, discovery, generation, fitting and evaluation | Compatible market data, feature library, historical profiles and generated banks |

## Check the published evidence

~~~bash
python scripts/check_results.py
~~~

This reads the public CSV tables without modifying them. It checks the 18,467-parameter column against aggregate seed losses. The rounded 103,171- and 1,006,547-parameter summaries document the previous study. Their per-window forecasts and checkpoints are excluded. Results in these columns cannot be independently recomputed from the release alone.

For the remaining public commands use an isolated Python environment. The tested research environment used Python 3.13.5. The following command installs only the dependencies for the public examples and charts.

~~~bash
python -m pip install numpy pandas scipy matplotlib torch
python RQ3/capacity/similarity.py
python scripts/plot_results.py
~~~

The audit writes recomputed tables under outputs/audit/. The figure script regenerates [the README chart](../assets/forecast-gains.png) from [rounded gains](../RQ3/capacity/reported.csv) and [similarity ranks](../RQ3/capacity/rank_sensitivity.csv). It does not retrain the networks.

## Training demo

~~~bash
python RQ3/capacity/run.py --demo
python -m unittest discover -s tests -v
~~~

This executes three updates on each of six runs using simulated heavy-tailed returns. It checks both the reference branch and the 25% replacement branch without reading price data. Its scores have no empirical interpretation. Tests cover the forecast boundary, scale invariance, parameter counts, market-preserving bank selection and run counts.

## Historical rerun

The scripts retain the original panel layout and sample-size checks. They are research code for the registered panel. A fresh market universe requires revisiting the registry, cutoffs, filters, benchmark counts and leakage checks. For historical package versions see [the environment snapshot](../RQ3/requirements.txt). Use a separate working copy when rebuilding because several research scripts write their output CSVs next to the code.

| Variable | Default under the repository | Content |
|---|---|---|
| RQ3_WORKSPACE | private/ | Base directory for the external study inputs and cached arrays |
| RQ3_DATA | private/data/ | Processed Chinese bars, index memberships and supplementary price histories |
| RQ3_PANELS | private/data/panels/data/ | US and Chinese panel archives, extended prices and auxiliary universes |
| RQ3_LAB | private/trustworthy_repo/ | Original feature library under scripts/primitive_lab and fitted reference artifacts in reports/primitive_lab |
| RQ3_SCATTERING | private/FA_methods_selection/lab/bridge/work/scattering_spectra/ | Local checkout of the [scattering spectra implementation](https://github.com/RudyMorel/scattering_spectra) |

Changing the workspace changes the derived defaults. The legacy [ETF collector](../RQ3/panel.py) and [equity collector](../RQ3/discovery/data.py) specify the file names, columns, source precedence and discontinuity filters. The fitted wide reference artifacts include model128.npz, supported.npz, series.npz and members.csv. Raw inputs, this external feature library and its historical fitted artifacts are not redistributed.

1. Rebuild the ETF study and registry as in [the original study](../RQ3/README_RU.md). The [proposal](../RQ3/protocol.md) is an earlier research plan. The later methods documents specify the experiments actually performed.
2. Rebuild the return windows, features, controls and discovery analyses in [the discovery protocol](../RQ3/discovery/METHODS_RU.md). The cache defaults to private/cache/discovery/.
3. Rebuild the banks, diagnostic tables and pilot forecasts using [the pilot protocol](../RQ3/pilot/METHODS_RU.md). The cache defaults to private/cache/pilot/. The script restore.py is for users who already have a matching private archive and manifest.
4. With the original inputs ready, the following commands rebuild additional real-split checks, fit the diagnostic overlap models and run the model size experiment.

~~~bash
python RQ3/capacity/similarity.py --real-windows
python RQ3/capacity/overlap.py
python RQ3/capacity/run.py --historical --size 100k
~~~

Omit the size flag to schedule all 279 fits. The portable runner saves the two sets of average forecast losses per run under outputs/capacity/. It skips completed files there. Use an empty output directory when changing inputs. It does not regenerate the earlier study’s per-window archives or simultaneous uncertainty estimates.

## Interpreting the public files

- [Pilot split](../RQ3/pilot/split.csv) records the market, period and reserved-symbol flag. The label dev includes both used and reserved early windows.
- [Pilot outcomes](../RQ3/pilot/performance.csv) include experiment (synthetic share in the comparison), dose (actual share in the row), calendar, market and error. The real control has dose zero.
- [Paired seed results](../RQ3/pilot/paired.csv) and [monthly aggregates](../RQ3/pilot/months.csv) are different views of the same predictions. Avoid counting them as independent samples.
- [Calibration](../RQ3/pilot/fit.csv) concerns the 62 training features. [Diagnostic distances](../RQ3/pilot/properties.csv) describe later real windows. The [overlap audit](../RQ3/capacity/overlap.csv) explains why they can still share information.
- The discovery and pilot check transcripts describe the original private runs. The public check command validates the released aggregates. Neither substitutes for a new prospective holdout.
