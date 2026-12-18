"""Read the headline results with the Python standard library alone."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def show_last_pass():
    report = rows("results/last_pass.csv")
    print("Как меняется MSE на последнем проходе?   ILI · среднее по пяти обучениям")
    print("Отрицательное значение означает, что ошибка снизилась.\n")
    print(f"{'Модель':<16}{'24 нед.':>10}{'32 нед.':>10}{'48 нед.':>10}{'64 нед.':>10}")
    for model in ["Informer", "Autoformer", "FEDformer", "Performer", "Reformer"]:
        series = {
            int(row["horizon"]): 100 * float(row["delta"]) / float(row["previous"])
            for row in report
            if row["study"] == "main"
            and row["dataset"] == "ili"
            and row["model"] == model + "MS"
            and row["variant"] == "official"
            and row["loss"] == "adaptive"
        }
        line = "".join(f"{series[h]:+9.1f}%" for h in (24, 32, 48, 64))
        print(f"{model:<16}{line}")


def show_weight_sharing():
    pairs = rows("results/pairs.csv")
    print("\nКак часто общие веса снижали MSE?   ILI · Informer · парные сравнения")
    for mode, label in [("carry", "С передачей прогноза"), ("reset", "Без передачи прогноза")]:
        group = [row for row in pairs if row["feedback"] == mode]
        wins = sum(float(row["delta"]) < 0 for row in group)
        print(f"  {label:<26}{wins:>2} из {len(group)}")
    gains = rows("results/feedback_gain.csv")
    stronger = sum(float(row["interaction"]) > 0 for row in gains)
    print(f"Черновик сильнее помог модели с общими весами в {stronger} из {len(gains)} сравнений.")


def main():
    show_last_pass()
    show_weight_sharing()
    table = rows("baselines/etth1/tables/partitions.csv")
    selected = min(table, key=lambda row: float(row["validation"]))
    print("\nETTh1 · 15 способов поделить веса между четырьмя проходами")
    print(
        f"  Выбор по валидации — {selected['pattern']} · MAE за следующие 125 дней — {float(selected['full']):.3f} °C"
    )
    measured = rows("evidence/runs.csv")
    etth1 = sum(
        len(rows(f"baselines/etth1/tables/{prefix}runs.csv"))
        for prefix in ("", "long-", "partial-")
    )
    ili = sum(row["dataset"] == "ili" for row in measured)
    print(f"\nВсего обучений — {len(measured) + etth1}")
    print(f"  ILI — {ili} · Exchange — {len(measured) - ili} · ETTh1 — {etth1}")
    print("\nПодробнее в README.md и docs/results.md")


if __name__ == "__main__":
    main()
