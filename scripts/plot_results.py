"""Draw the README figure from the public, rounded tables (matplotlib only)."""

from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parents[1]


def table(name):
    with (root / "RQ3/capacity" / name).open(encoding="utf-8-sig") as f:
        return {r["method"]: r for r in csv.DictReader(f)}


def plot():
    r = table("reported.csv")
    scores = table("rank_sensitivity.csv")
    labels = {
        "stationary": "Stationary bootstrap",
        "iid": "IID bootstrap",
        "kernel": "KernelSynth*",
        "independent": "Composition, unconditioned",
        "composed": "Composition, profile matched",
        "calibrated": "GJR + all 62 features",
        "mixed": "Mix4",
        "gjr": "GJR-GARCH-t",
        "morel": "Morel*",
        "mra": "GJR + MRA",
        "ms": "GJR + MRA + SS",
        "cont": "GJR + Cont",
        "local": "GJR + Local",
        "ss": "GJR + SS",
    }
    order = sorted(r, key=lambda name: -float(scores[name]["score"]))
    fg = "#152E41"
    muted = "#466276"
    fig = plt.figure(figsize=(12.4, 7.95), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 7.95)
    ax.axis("off")

    def txt(x, y, title, size=10.8, color=fg, align="left", bold=False):
        ax.text(
            x,
            y,
            title,
            fontsize=size,
            va="center",
            ha=align,
            color=color,
            fontweight="bold" if bold else "normal",
        )

    txt(
        0.4,
        7.49,
        "Does a closer match to financial data improve forecasts?",
        19.5,
        bold=True,
    )
    txt(
        0.4,
        7.055,
        "25% synthetic training windows   /   86,168 rolling forecasts   /   20 trading days ahead",
        12,
        muted,
    )
    txt(0.4, 6.26, "Generator", 11, bold=True)
    txt(3.6, 6.26, "Similarity", 10.3, muted, "center")
    shades = LinearSegmentedColormap.from_list(
        "gains", ["#A83E1D", "#F4CDBC", "#FAF9F6", "#9AD9CC", "#076854"]
    )
    norm = TwoSlopeNorm(0, -1.6, 2.5)
    for i, (key, name) in enumerate(
        [("crps", "Return CRPS gain (%)"), ("qlike", "Risk QLIKE gain (%)")]
    ):
        x = 4.18 + i * 4
        txt(x + 1.85, 6.53, name, 12, fg, "center", True)
        for j, col in enumerate(["18467", "103171", "1006547"]):
            txt(x + 0.62 + j * 1.24, 6.19, f"{int(col):,}", 10.1, muted, "center")
            vals = [float(r[m][key + "_" + col]) for m in order]
            for k, v in enumerate(vals):
                y = 5.835 - k * 0.351
                a = x + j * 1.24
                ax.add_patch(
                    Rectangle((a, y - 0.164), 1.213, 0.328, facecolor=shades(norm(v)))
                )
                txt(
                    a + 0.605,
                    y,
                    f"{v:+.2f}".replace("-", "−"),
                    10.8,
                    "white" if v > 2.00 or v < -1.3 else fg,
                    "center",
                    v == max(vals),
                )
    for k, m in enumerate(order):
        y = 5.835 - k * 0.351
        txt(0.4, y, labels[m], 10.75)
        txt(3.6, y, f"{float(scores[m]['score']):.3f}", 10.6, muted, "center", k == 0)
    txt(
        0.4,
        0.68,
        "Positive gains indicate lower error than real-only training at the same parameter count. Bold marks column leaders.",
        10.25,
        muted,
    )
    txt(
        0.4,
        0.36,
        "* Adaptations for returns. Each column averages three initializations on a fixed pool. The ranking is descriptive.",
        10.25,
        muted,
    )
    fig.savefig(root / "assets/forecast-gains.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
