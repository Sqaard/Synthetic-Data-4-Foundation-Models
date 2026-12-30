# Measuring statistical similarity

[Detailed definitions of all 22 descriptors in Russian](../RQ3/capacity/SIMILARITY_RU.md) · [Implementation](../RQ3/pilot/quality.py) · [Published distances](../RQ3/pilot/properties.csv)

Similarity is a project-defined index. It compares distributions of window summaries. The value 0.837 is a position on this scale, with no probability interpretation.

## From returns to one number

Normalize the last 128 log returns of a 191-day window by the sample standard deviation of its preceding 63 returns. For each market, generator bank and diagnostic, compute the one-dimensional Wasserstein distance between its distribution over generated windows and its distribution over real 2021–2023 windows. Divide by the diagnostic’s standard deviation over training windows in that market, floored at 0.01.

$$
d_{mbj}=\frac{W_1(P_{mj}^{real}, P_{mbj}^{synthetic})}{\max(0.01,\sigma_{mj}^{train})}
$$

Average within each group, then equally across the six groups and the three banks. Market weights are the shares of rolling test windows. Combine distances before transforming them.

$$
D=\sum_m\pi_m\frac{1}{3}\sum_b\frac{1}{6}\sum_g\frac{1}{|g|}\sum_{j\in g}d_{mbj},
\qquad S=\frac{1}{1+D}.
$$

| Group | Count | Window statistics |
|---|---:|---|
| Tails | 3 | 1st and 99th percentiles, mean of four worst days |
| Temporal | 3 | Lag-10 and lag-20 autocorrelations, fraction of sign changes |
| Financial | 4 | Absolute-return autocorrelation and return versus future squared return at both lags |
| Conditional risk | 3 | Eight-day energy persistence, recent energy change, negative returns versus subsequent magnitudes |
| Scales | 4 | Three Fourier power shares, coarse movement versus next-block risk |
| Events | 5 | Drawdown duration, stress frequency, adjacent shocks, stress onsets, worst eight-day RMS |

The [weight table](../RQ3/capacity/weights22.csv) maps each field to its contribution. For profile-matched composition, the six distances average to 0.19518 and give S = 0.83670. Replacing this transform with exp(−D) would change displayed values but preserve ranks.

## Checks against alternative definitions

- [Real references](../RQ3/capacity/reference_summary.csv) give a mean score of 0.972 for separate sets of symbols in the same period and 0.796 when both symbols and years differ. Market shocks may still create dependence across symbols.
- [Weight sensitivity](../RQ3/capacity/rank_sensitivity.csv) gave GJR + MRA first place in 51.2% of 10,000 random group weightings. Profile-matched composition led in 39.1%. Equal weights on all 22 descriptors preserved the original order.
- [Feature overlap](../RQ3/capacity/overlap.csv) found that linear ridge regression on the 62 calibration coordinates could predict nine of the 22 descriptors with validation R² of at least 0.5. With those nine omitted, stationary bootstrap ranked first in the [reduced score](../RQ3/capacity/low_overlap.csv). This is a sensitivity check. Low linear R² cannot establish independence.

The score cannot detect every form of copying or capture the full joint distribution. The [pilot quality table](../RQ3/pilot/quality.csv) reports separate diversity and fragment-reuse diagnostics.
