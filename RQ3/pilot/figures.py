"""Plots of observed data only. No hypothetical regression line."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd, numpy as np
from scipy.stats import spearmanr

P = Path(__file__).resolve().parent
ink = "#10283A"
muted = "#435B6C"
accent = "#047D72"
orange = "#B65312"
blue = "#336CA4"
faint = "#DAE4EA"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": muted,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)


def color(m):
    if m in ("local", "mra", "ms", "ss", "cont", "calibrated"):
        return accent
    if m in ("composed", "independent"):
        return orange
    return blue


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=faint, lw=0.8)
    ax.tick_params(length=0, pad=7)


def save(fig, name):
    fig.savefig(P / (name + ".png"), dpi=150, facecolor="white")
    plt.close(fig)


def make(en):
    def tr(a, b):
        return b if en else a

    name = {
        "kernel": "KernelSynth*",
        "mixed": "Mix4",
        "morel": "Morel*",
        "gjr": "GJR–GARCH–t",
        "stationary": tr("Стац. бутстрэп", "Stationary"),
        "cont": "Cont",
        "ss": "SS",
        "ms": "MRA + SS",
        "mra": "MRA",
        "iid": "IID",
        "composed": tr("С профилем", "Profile matching"),
        "independent": tr("Без профиля", "No matching"),
        "calibrated": tr("Все 62", "All 62"),
        "local": "Local",
    }
    f = (
        pd.read_csv(P / "quality_weighted.csv")
        .query("schedule=='rolling'")
        .set_index("method")
    )
    a = (
        pd.read_csv(P / "performance.csv")
        .query(
            "schedule=='rolling' and arch=='transformer' and experiment==25 and group=='all'"
        )
        .set_index("method")
    )
    real = a.at["real", "CRPS_bp"]
    a = a.drop("real").join(f[["similarity"]]).sort_values("similarity")
    fig = plt.figure(figsize=(14, 7.6))
    fig.text(
        0.055,
        0.926,
        tr(
            "Сходство с рынком и ошибка прогноза",
            "Does statistical similarity predict forecast accuracy?",
        ),
        size=22,
        weight="bold",
    )
    fig.text(
        0.055,
        0.875,
        tr(
            "Transformer   /   25% синтетики   /   3 инициализации   /   86 168 прогнозов на 20 торговых дней",
            "Transformer   /   25% synthetic data   /   3 initializations   /   86,168 rolling 20-day forecasts",
        ),
        size=12,
        color=muted,
    )
    left = fig.add_axes([0.075, 0.246, 0.36, 0.496])
    right = fig.add_axes([0.518, 0.246, 0.433, 0.496])
    focus = a.drop(["kernel", "mixed"])
    for i, (ax, t, title) in enumerate(
        [
            (left, a, tr("Все 14 вариантов", "All 14 recipes")),
            (
                right,
                focus,
                tr("Увеличенный фрагмент", "Detail of 12 clustered recipes"),
            ),
        ]
    ):
        style(ax)
        coef = spearmanr(t.similarity, t.CRPS_bp).statistic
        ax.set_title(title, loc="left", pad=19, weight="bold", size=14)
        ax.set_title(f"ρ = {coef:+.2f}", loc="right", pad=19, size=13, color=muted)
        ax.set_xlabel(
            tr("Сходство с реальными рядами  →", "Statistical similarity  →"),
            labelpad=12,
        )
        for k, r in t.iterrows():
            ax.scatter(
                r.similarity,
                r.CRPS_bp,
                color=color(k),
                s=78,
                ec="white",
                lw=1,
                zorder=5,
            )
    left.set_ylabel(
        tr("CRPS, б.п.   ·   ниже лучше", "CRPS, bp   ·   lower is better"), labelpad=10
    )
    left.set(xlim=(0.27, 0.90), ylim=(617.9, 630.3))
    left.axhline(real, ls=(0, (5, 3)), color=muted, lw=1.1)
    left.text(
        0.293,
        real + 0.28,
        tr("Только реальные данные", "Real only") + f"   {real:.2f}",
        size=10,
        color=muted,
    )
    left.text(0.342, 628.55, name["kernel"], weight="bold", color=blue)
    left.text(0.579, 620.40, "Mix4", ha="right", color=blue, weight="bold")
    left.add_patch(
        mpl.patches.Rectangle(
            (0.756, 618.5), 0.105, 3.75, fill=False, lw=1, ls="--", edgecolor=muted
        )
    )
    right.set(
        xlim=(0.761, 0.856), ylim=(618.52, 622.24), yticks=np.arange(619, 622.1, 0.5)
    )
    where = {
        "morel": (0.7785, 618.88),
        "cont": (0.79, 619.26),
        "stationary": (0.8145, 619.08),
        "ss": (0.831, 619.5),
        "gjr": (0.789, 619.9),
        "iid": (0.791, 620.57),
        "ms": (0.842, 619.99),
        "mra": (0.851, 620.42),
        "independent": (0.813, 620.87),
        "calibrated": (0.841, 620.97),
        "local": (0.817, 621.59),
        "composed": (0.837, 622.00),
    }
    for k, (x, y) in where.items():
        right.annotate(
            name[k],
            (a.at[k, "similarity"], a.at[k, "CRPS_bp"]),
            (x, y),
            color=color(k),
            fontsize=10,
            weight="bold",
            ha="center",
            va="center",
            arrowprops=dict(
                arrowstyle="-", lw=0.8, color=color(k), shrinkB=5, shrinkA=2
            ),
        )
    labels = [
        tr("Сравниваемые методы", "Reference generators"),
        tr("Калибровка GJR", "GJR calibration"),
        tr("Композиция MRA", "MRA composition"),
    ]
    fig.legend(
        handles=[
            Line2D([], [], ls="none", marker="o", ms=9, color=c, label=n)
            for c, n in zip([blue, accent, orange], labels)
        ],
        ncol=3,
        frameon=False,
        loc="center",
        bbox_to_anchor=(0.5, 0.107),
    )
    fig.text(
        0.055,
        0.036,
        tr(
            "* Адаптации для доходностей. ρ Спирмена рассчитан по вариантам генерации. Они используют общие данные и частично общие генераторы.",
            "* Adapted for returns. Spearman correlations are descriptive. Recipes share training data and some use the same underlying generator.",
        ),
        size=10,
        color=muted,
    )
    save(fig, "similarity" + ("_EN" if en else ""))
    intervals = pd.read_csv(P / "intervals.csv").query(
        "schedule=='rolling' and arch=='transformer' and experiment==25 and reference=='real' and block==6"
    )
    fig = plt.figure(figsize=(14, 8))
    fig.text(
        0.055,
        0.923,
        tr(
            "Насколько изменилась ошибка при замене 25% окон",
            "Replacing 25% of real training windows",
        ),
        size=21,
        weight="bold",
    )
    fig.text(
        0.055,
        0.874,
        tr(
            "Справа от нуля — улучшение относительно Transformer на реальных данных. Каждая точка усредняет три запуска.",
            "Positive values favor synthetic augmentation over the real-only Transformer. Each point averages three runs.",
        ),
        size=12,
        color=muted,
    )
    order = list(a.sort_values("CRPS_bp").index)
    for idx, (metric, ttl) in enumerate(
        [
            (
                "CRPS_bp",
                tr(
                    "Доходность  ·  выигрыш по CRPS, %",
                    "Return distribution  ·  CRPS gain, %",
                ),
            ),
            (
                "QLIKE",
                tr("Дисперсия  ·  выигрыш по QLIKE, %", "Variance  ·  QLIKE gain, %"),
            ),
        ]
    ):
        ax = fig.add_axes([0.19 + idx * 0.41, 0.15, 0.345, 0.617])
        style(ax)
        q = intervals[intervals.metric == metric].set_index("method")
        ax.set_title(ttl, loc="left", pad=15, weight="bold", size=12)
        ax.axvline(0, color=ink, lw=1.2)
        for j, k in enumerate(order):
            r = q.loc[k]
            ax.plot([r.lo, r.hi], [j, j], c=color(k), lw=2)
            ax.scatter(r.gain, j, color=color(k), s=64, ec="white", zorder=4)
            ax.text(
                1.025,
                j,
                f"{r.gain:+.2f}",
                ha="left",
                va="center",
                transform=ax.get_yaxis_transform(),
                fontsize=10,
                color=color(k),
            )
        ax.set(
            yticks=np.arange(len(q)),
            yticklabels=[name[k] for k in order] if not idx else [],
            ylim=(len(q) - 0.5, -0.5),
        )
    fig.text(
        0.055,
        0.044,
        tr(
            "95% интервалы парного бутстрэпа по 6-месячным блокам и инициализациям. Поправка на множественные сравнения не применялась.",
            "Paired 95% bootstrap intervals over six-month blocks and initializations. No multiple-comparison adjustment.",
        ),
        size=10,
        color=muted,
    )
    save(fig, "uncertainty" + ("_EN" if en else ""))


if __name__ == "__main__":
    make(False)
    make(True)
