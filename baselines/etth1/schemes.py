"""Все разбиения четырёх проходов на группы с одинаковыми весами."""

import pandas as pd

# Равные буквы означают один и тот же блок. Порядок проходов — 8, 4, 2, 1 ч.
TWO_BLOCKS = ("AAAB", "AABA", "AABB", "ABAA", "ABAB", "ABBA", "ABBB")
THREE_BLOCKS = ("AABC", "ABAC", "ABCA", "ABBC", "ABCB", "ABCC")
PARTIAL = TWO_BLOCKS + THREE_BLOCKS
PARTITIONS = ("AAAA", *PARTIAL, "ABCD")


def block_order(pattern):
    """Нумеруем блоки с конца. Финальный проход всегда получает начальные веса блока 0."""
    labels = dict.fromkeys(reversed(pattern))
    indices = {letter: i for i, letter in enumerate(labels)}
    return tuple(indices[letter] for letter in pattern)


def model_name(pattern):
    """Два крайних случая уже обучены под именами исходного эксперимента."""
    return {"AAAA": "shared", "ABCD": "untied"}.get(pattern, pattern)


def choose(short):
    """Заранее фиксируем лучшую схему для каждого числа блоков по средней валидационной MAE."""
    averages = short.groupby("name").best_val.mean()
    rows = []
    for pattern in PARTITIONS:
        name = model_name(pattern)
        rows.append((pattern, name, len(set(pattern)), averages[name]))
    scores = pd.DataFrame(rows, columns=["pattern", "name", "blocks", "validation"])
    return scores.sort_values(["validation", "pattern"]).drop_duplicates("blocks")
