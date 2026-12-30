from data import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    a = pd.read_csv(D / "sensitivity.csv")
    b = pd.read_csv(D / "exclude_dates.csv")
    c = pd.read_csv(D / "phase.csv")
    q = pd.read_csv(D / "known_world.csv")
    fig, ax = plt.subplots(1, 3, figsize=(14, 5.7))
    fig.subplots_adjust(left=0.064, right=0.965, top=0.72, bottom=0.23, wspace=0.36)
    ink = "#162f46"
    color = ["#146d78", "#c05b32"]
    fig.text(
        0.03,
        0.915,
        "Что сохраняется при смене выборки",
        fontsize=21,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.03,
        0.845,
        "Акции США и Китая    /    Проверка 2024–2026    /    128 сессий в окне",
        fontsize=12,
        color="#506578",
    )
    for i, code in enumerate(["US", "CN"]):
        data = (
            a[(a.domain == code) & (a.measure == "full")]
            .set_index("sample")
            .loc[["all", "hold", "exclude"]]
        )
        x = np.arange(3) + (i - 0.5) * 0.18
        ax[0].errorbar(
            x,
            data["mean"],
            yerr=np.vstack([data["mean"] - data.lo, data.hi - data["mean"]]),
            fmt="o",
            capsize=4,
            color=color[i],
            label=["США", "Китай"][i],
            ms=7,
        )
        u = c[(c.domain == code) & (c.split == "test") & (c.kind == "raw")].sort_values(
            "shift"
        )
        ax[1].plot(u["shift"], u.P4, "o-", lw=2, color=color[i], ms=7)
        v = (
            q[q.domain == code]
            .set_index("case")
            .loc[["background", "jump", "gradual", "step3"]]
        )
        ax[2].bar(np.arange(4) + (i - 0.5) * 0.36, v.P4, width=0.34, color=color[i])
    ax[0].axhline(0.5, lw=1, ls="--", color="#76899b")
    ax[0].set_xticks(range(3), ["Все", "Новые\nбумаги", "Без дат\nпиков"])
    ax[0].set_ylim(0.45, 0.95)
    ax[1].set_xticks([0, 32, 64, 96])
    ax[1].set_xlabel("Сдвиг начала сетки, сессий", labelpad=9)
    ax[1].set_ylim(0, 0.18)
    ax[2].set_xticks(range(4), ["Фон", "Скачок", "Плавно", "Ступень\n×3"])
    ax[2].set_ylim(0, 0.30)
    for aa, ttl in zip(
        ax, ["Выбор верного порядка", "Доля окон P4", "Метка P4 в симуляции"]
    ):
        aa.set_title(ttl, loc="left", color=ink, pad=15, fontsize=13, weight="bold")
        aa.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        aa.spines[["left", "top", "right"]].set_visible(False)
        aa.spines["bottom"].set_color("#c4d0dc")
        aa.set_axisbelow(True)
        aa.grid(axis="y", color="#e0e8ef")
        aa.tick_params(length=0, colors=ink, pad=7)
    fig.legend(
        loc="upper right",
        bbox_to_anchor=(0.977, 0.953),
        ncol=2,
        frameon=False,
        fontsize=12,
    )
    fig.text(
        0.03,
        0.055,
        "Слева показаны 95% интервалы по блокам месяцев. Справа для каждого сценария использовано по 2 000 траекторий на рынок.",
        fontsize=10,
        color="#506578",
    )
    fig.savefig(D / "results.png", dpi=140)


if __name__ == "__main__":
    main()
