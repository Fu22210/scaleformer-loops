"""Rebuild the README graphics from recorded predictions and summary tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from .data import ROOT

INK = "#122841"
MUTED = "#50657B"
BLUE = "#1557B8"
TEAL = "#007D79"
RED = "#BD412E"
LINE = "#E1E9F1"
HORIZONS = [24, 32, 48, 64]


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": LINE,
            "axes.titleweight": "bold",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.top": False,
            "axes.grid": False,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
        }
    )


def finish(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)


def effect_matrix(table):
    rows = table.query(
        "study=='main' and dataset=='ili' and loss=='adaptive' and variant=='official'"
    ).copy()
    rows["change"] = 100 * rows.delta / rows.previous
    rows["name"] = rows.model.str.removesuffix("MS")
    order = ["Informer", "Autoformer", "FEDformer", "Performer", "Reformer"]
    return rows.pivot(index="name", columns="horizon", values="change").loc[order, HORIZONS]


def last_pass(table, path):
    matrix = effect_matrix(table)
    fig, ax = plt.subplots(figsize=(10.2, 4.7))
    colors = LinearSegmentedColormap.from_list(
        "effect", ["#114E99", "#8CBFE5", "#F2F6FB", "#F5B297", "#AE3927"]
    )
    ax.imshow(matrix, cmap=colors, norm=TwoSlopeNorm(vmin=-10, vcenter=0, vmax=5), aspect="auto")
    ax.set_xticks(range(len(matrix.columns)), [f"{h} нед." for h in matrix.columns])
    ax.set_yticks(range(len(matrix)), matrix.index, color=INK, fontsize=12)
    ax.xaxis.tick_top()
    ax.tick_params(pad=10)
    ax.set_xticks(np.arange(-0.5, len(matrix.columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(matrix)), minor=True)
    ax.tick_params(which="minor", length=0)
    ax.set_axisbelow(False)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.spines["bottom"].set_visible(False)
    for (i, j), value in np.ndenumerate(matrix.to_numpy()):
        color = "white" if value < -6.3 or value > 3.2 else INK
        label = f"{value:+.1f}%".replace(".", ",").replace("-", "−")
        ax.text(j, i, label, ha="center", va="center", fontsize=14, weight="bold", color=color)
    fig.text(0.004, 1.10, "Как четвёртый проход меняет ошибку", fontsize=19, weight="bold")
    fig.text(
        0.005,
        1.013,
        "ILI   /   Изменение MSE относительно третьего прохода, среднее по пяти обучениям",
        color=MUTED,
    )
    fig.text(0.005, 0.016, "Синий — ошибка снизилась", color=BLUE, weight="bold")
    fig.text(0.45, 0.016, "Красный — ошибка выросла", color=RED, weight="bold")
    finish(fig, path)


def timeline(frame, path):
    fig, axes = plt.subplots(4, 1, figsize=(10.4, 5.75), sharex=True)
    fig.subplots_adjust(left=0.18, hspace=0.22, top=0.81, bottom=0.15)
    fig.text(0.03, 0.957, "Одни и те же 24 недели на четырёх сетках", fontsize=18, weight="bold")
    fig.text(
        0.03,
        0.894,
        "ILI   /   Доля обращений с симптомами гриппа, %   /   Окно от 21 августа 2018 года",
        color=MUTED,
    )
    axes[0].text(
        -16,
        1.075,
        "32 недели истории",
        transform=axes[0].get_xaxis_transform(),
        color=BLUE,
        weight="bold",
        ha="center",
    )
    axes[0].text(
        12,
        1.075,
        "24 недели прогноза",
        transform=axes[0].get_xaxis_transform(),
        color=TEAL,
        weight="bold",
        ha="center",
    )
    for ax, scale in zip(axes, [8, 4, 2, 1]):
        segment = frame[frame.scale == scale]
        ax.axvspan(0, 24, color="#ECF8F6")
        ax.axvline(0, color="#96AABC", lw=1, ls="--")
        for part, color in (("history", BLUE), ("forecast", TEAL)):
            values = segment[segment.part == part]
            centers = (values.left + values.right) / 2
            ax.hlines(
                values.value,
                values.left + 0.06 * scale,
                values.right - 0.06 * scale,
                lw=2.2,
                color=color,
            )
            ax.plot(centers, values.value, lw=0.9, alpha=0.4, color=color)
            ax.scatter(centers, values.value, s=20, color=color, zorder=3)
        ax.set_ylim(0.4, 8.2)
        ax.set_yticks([2, 6])
        ax.grid(axis="y", color=LINE, linewidth=0.7)
        ax.set_xlim(-32, 24)
        ax.text(
            -0.097,
            0.61,
            f"{32 // scale} → {24 // scale}",
            transform=ax.transAxes,
            ha="right",
            weight="bold",
            fontsize=14,
        )
        ax.text(
            -0.097,
            0.27,
            {8: "8 недель", 4: "4 недели", 2: "2 недели", 1: "1 неделя"}[scale],
            transform=ax.transAxes,
            ha="right",
            color=MUTED,
            fontsize=10,
        )
    axes[-1].set_xticks(range(-32, 25, 8))
    axes[-1].tick_params(pad=8)
    axes[-1].set_xlabel("Неделя относительно начала прогноза", labelpad=9)
    finish(fig, path)


def cases(evidence, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    fig.subplots_adjust(wspace=0.12, top=0.76, bottom=0.2)
    fig.text(0.086, 1.02, "Когда уточнение помогает и когда мешает", fontsize=18, weight="bold")
    fig.text(
        0.087,
        0.92,
        "ILI   /   Доля обращений с симптомами гриппа, %   /   Прогноз на 24 недели",
        color=MUTED,
    )
    for ax, label, title in zip(
        axes,
        ["helps", "hurts"],
        ["21 августа 2018  ·  ошибка ниже", "26 сентября 2017  ·  ошибка выше"],
    ):
        data = pd.read_csv(evidence / f"example_{label}.csv")
        ax.set_title(title, loc="left", fontsize=12, pad=12)
        ax.plot(data.week, data.observed, color=INK, label="Наблюдения", lw=2.5)
        ax.plot(data.week, data.step3, color=RED, label="Проход 3", ls=(0, (4, 2)), lw=2)
        ax.plot(data.week, data.step4, color=BLUE, label="Проход 4", lw=2.4)
        ax.grid(axis="y", color=LINE)
        ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
        ax.set_xlim(1, 24)
        ax.tick_params(pad=7)
        ax.set_xlabel("Неделя", labelpad=6)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.075),
    )
    finish(fig, path)


def paired_effects(pairs, path):
    """Plot all observations. The five matched seeds are not five independent timelines."""
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.14, top=0.76, bottom=0.19)
    fig.text(0.07, 1.01, "Что дают общие веса", weight="bold", fontsize=19)
    fig.text(
        0.07,
        0.912,
        "ILI   /   MSE с общими весами минус MSE с раздельными   /   Одна точка на пару обучений",
        color=MUTED,
    )
    for ax, kind, title in zip(
        axes, ["carry", "reset"], ["Передаём прогноз дальше", "Начинаем с нулей"]
    ):
        ax.set_title(title, loc="left", fontsize=13, pad=14)
        ax.axvline(0, color=INK, lw=1)
        ax.grid(axis="x", color=LINE, linewidth=0.8)
        ax.set_yticks(range(4), [f"{h} нед." for h in HORIZONS])
        ax.tick_params(pad=7)
        for i, h in enumerate(HORIZONS):
            delta = pairs[(pairs.horizon == h) & (pairs.feedback == kind)].delta
            y = i + np.linspace(-0.19, 0.19, len(delta))
            ax.scatter(
                delta,
                y,
                s=37,
                color=[BLUE if v < 0 else RED for v in delta],
                alpha=0.72,
                linewidths=0,
            )
            ax.scatter(
                delta.mean(),
                i,
                s=78,
                color=INK,
                marker="D",
                edgecolors="white",
                linewidth=1,
                zorder=4,
            )
    axes[0].set_ylim(3.55, -0.55)
    fig.text(0.07, 0.04, "Левее нуля лучше общие веса", color=BLUE, weight="bold")
    fig.text(0.43, 0.04, "◆  Среднее", color=INK, weight="bold")
    fig.text(0.602, 0.04, "Правее лучше раздельные веса", color=RED, weight="bold")
    finish(fig, path)


def partition_chart(table, path):
    """Show the four assignments alongside errors on disjoint periods."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(11.5, 7.7))
    ax.set(xlim=(0, 100), ylim=(-2.3, 17.7))
    ax.axis("off")
    ax.text(0, 17, "Какие проходы могут делить веса?", size=21, weight="bold")
    ax.text(
        0, 16.03, "ETTh1   /   8 инициализаций   /   MAE в °C, меньше — лучше", color=MUTED, size=12
    )
    colors = {"A": BLUE, "B": TEAL, "C": "#8052A5", "D": "#A35C19"}
    columns = [(37, "Блоки"), (50, "Валидация"), (64, "Тест"), (78, "Новые дни"), (93, "Δ к AAAA")]
    for x, label in [(4, "8 ч"), (11, "4 ч"), (18, "2 ч"), (25, "1 ч"), *columns]:
        ax.text(x, 14.93, label, ha="center", color=MUTED, size=10.6, weight="bold")
    base = table.loc[table.pattern == "AAAA", "full"].item()
    best = table.loc[table.chosen_overall, "pattern"].item()
    for i, row in enumerate(table.itertuples()):
        y = 14.05 - i * 0.96
        if row.chosen_overall:
            ax.axhspan(y - 0.44, y + 0.44, facecolor="#E9F1FF")
        if i and table.iloc[i - 1].blocks != row.blocks:
            ax.axhline(y + 0.48, color="#BED1E5", lw=1.2)
        for x, letter in zip((4, 11, 18, 25), row.pattern):
            patch = FancyBboxPatch(
                (x - 2.94, y - 0.36),
                5.88,
                0.72,
                boxstyle="round,pad=0.01,rounding_size=0.14",
                facecolor=colors[letter],
                edgecolor="none",
            )
            ax.add_patch(patch)
            ax.text(x, y, letter, ha="center", va="center", size=10.5, weight="bold", color="white")
        diff = row.full - base
        values = [
            str(row.blocks),
            f"{row.validation:.4f}",
            f"{row.test:.4f}",
            f"{row.full:.4f}",
            f"{diff:+.4f}" if i else "—",
        ]
        for (x, _), value in zip(columns, values):
            color = TEAL if x == 93 and diff < 0 else INK
            ax.text(
                x,
                y,
                value.replace(".", ","),
                ha="center",
                va="center",
                size=11,
                color=color,
                weight="bold" if row.chosen_overall else "normal",
            )
    ax.text(
        0,
        -0.97,
        f"Одинаковые буквы — общий блок. По валидации выбрана схема {best}.",
        size=11.4,
        weight="bold",
        color=BLUE,
    )
    ax.text(
        0,
        -1.89,
        "Тест охватывает 120 суток, новые дни — следующие 125. Δ сравнивает модели на новых днях.",
        size=10.4,
        color=MUTED,
    )
    finish(fig, path)


def shortcut_chart(folder, path):
    """Match the two inference modes by initialization and show measured batch times."""
    daily = pd.read_csv(folder / "future-daily.csv.gz")
    shared = daily.query("steps == 1800 and name == 'shared'")
    by_seed = shared.groupby("seed")[["full", "cut"]].mean().sort_values("full")
    speed = pd.read_csv(folder / "future-times.csv").groupby("method").ms.median()
    gain = 100 * (1 - by_seed.cut.mean() / by_seed.full.mean())
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.9, 5.25), gridspec_kw={"width_ratios": [1.68, 1]}
    )
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.18, top=0.75, wspace=0.24)
    fig.text(0.017, 0.91, "Можно ли сразу перейти к последнему проходу?", size=20, weight="bold")
    fig.text(
        0.018,
        0.833,
        "ETTh1   /   общие веса   /   1 800 шагов обучения   /   следующие 125 суток",
        size=11.6,
        color=MUTED,
    )
    y = np.arange(len(by_seed))
    left.hlines(y, by_seed.cut, by_seed.full, color="#B5C9DB", lw=2, zorder=1)
    left.scatter(by_seed.full, y, s=56, color=BLUE, label="Четыре прохода", zorder=2)
    left.scatter(by_seed.cut, y, s=62, marker="D", color=TEAL, label="Только последний", zorder=3)
    left.set_yticks(y, [f"seed {s}" for s in by_seed.index], fontsize=10)
    left.set_ylim(-0.7, len(y) - 0.25)
    ticks = np.arange(1.24, 1.401, 0.04)
    left.set_xticks(ticks, [f"{v:.2f}".replace(".", ",") for v in ticks])
    left.grid(axis="x", color=LINE)
    left.set_xlabel("Средняя абсолютная ошибка, °C", labelpad=9)
    left.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.0),
        ncol=2,
        frameon=False,
        fontsize=10,
        handletextpad=0.3,
    )
    right.axis("off")
    right.text(0.01, 1.025, "Время на 25 прогнозов", size=12, weight="bold")
    for pos, name, desc, color in [
        (0.80, "full", "Четыре прохода", BLUE),
        (0.49, "last_only", "Только последний", TEAL),
    ]:
        right.text(0.01, pos + 0.05, desc, fontsize=11.0, color=INK)
        right.text(
            0.99, pos + 0.05, f"{speed[name]:.2f} мс".replace(".", ","), ha="right", weight="bold"
        )
        right.add_patch(
            plt.Rectangle((0.01, pos - 0.058), 0.98 * speed[name] / speed.full, 0.065, color=color)
        )
    right.text(
        0.01,
        0.22,
        f"В {speed.full / speed.last_only:.2f} раза быстрее".replace(".", ","),
        size=16,
        color=TEAL,
        weight="bold",
    )
    right.text(
        0.01, 0.09, f"Средняя MAE ниже на {gain:.2f}%".replace(".", ","), size=12, weight="bold"
    )
    right.text(0.01, -0.07, "Apple M1 Pro  ·  1 поток CPU  ·  медиана", size=10, color=MUTED)
    finish(fig, path)


def render(results, evidence, out):
    style()
    out.mkdir(parents=True, exist_ok=True)
    last_pass(pd.read_csv(results / "last_pass.csv"), out / "last-pass.png")
    timeline(pd.read_csv(evidence / "scales.csv"), out / "scales.png")
    cases(evidence, out / "examples.png")
    etth1 = ROOT / "baselines/etth1/tables"
    shortcut_chart(etth1, out / "last-only.png")
    partitions = pd.read_csv(etth1 / "partitions.csv")
    partition_chart(partitions, out / "partitions.png")
    if (results / "pairs.csv").exists():
        paired_effects(pd.read_csv(results / "pairs.csv"), out / "pairs.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results")
    cli.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    cli.add_argument("--out", type=Path, default=ROOT / "docs/figures")
    args = cli.parse_args()
    render(args.results, args.evidence, args.out)
