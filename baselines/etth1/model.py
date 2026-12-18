"""Почасовой ETTh1-OT и небольшой Transformer для сравнения шкал времени."""

import hashlib
import math
from pathlib import Path

import pandas as pd
import torch
from schemes import PARTIAL, block_order
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
CONTEXT, HORIZON = 96, 24
TRAIN_END, VAL_END = 360 * 24, 480 * 24
SCALES = (8, 4, 2, 1)
MAIN = ("direct", "untied", "shared")
CONTROLS = ("no_feedback", "untied_small", "flat_loop")
SEEDS = (7, 17, 27, 37, 47, 57, 67, 77)
DATA_SHA = "16489d5349b5d46d199b2ee48549b8ebf2f3ddf6efd74dd8d4c4313904645cc2"


def read_data():
    path = ROOT / "data" / "ETTh1-OT.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DATA_SHA
    frame = pd.read_csv(path, parse_dates=["date"])
    time = pd.DatetimeIndex(frame.date)
    assert len(frame) == 600 * 24 and time[0].hour == 0
    assert (time == pd.date_range(time[0], periods=len(time), freq="h")).all()
    series = torch.tensor(frame.OT.values, dtype=torch.float32)
    assert torch.isfinite(series).all()
    # Одна константа для всех окон, вычисленная до конца обучения.
    scale = (series[24:TRAIN_END] - series[: TRAIN_END - 24]).std()
    windows = series.unfold(0, CONTEXT + HORIZON, 1)

    def split(t):
        values = windows[t - CONTEXT]
        return values[:, :CONTEXT], values[:, CONTEXT:], t % 24

    train_t = torch.arange(CONTEXT, TRAIN_END - HORIZON + 1)
    val_t = torch.arange(TRAIN_END, VAL_END, HORIZON)
    test_t = torch.arange(VAL_END, len(series), HORIZON)
    assert train_t[-1] + HORIZON <= val_t[0] and val_t[-1] + HORIZON <= test_t[0]
    return split(train_t), split(val_t), split(test_t), time[test_t.numpy()], float(scale)


def pool(x, s):
    if s == 1:
        return x
    return x.reshape(len(x), -1, s).mean(dim=-1)


def resize(y, n):
    return F.interpolate(y[:, None], size=n, mode="linear", align_corners=False)[:, 0]


def calendar(s):
    # Относительное положение, суточная фаза середины интервала и размер интервала.
    t = torch.arange(-CONTEXT, HORIZON, s).float() + (s - 1) / 2
    t = t.expand(24, -1)
    phase = (torch.arange(24)[:, None] + t) * (2 * math.pi / 24)
    return torch.stack(
        [t / CONTEXT, phase.sin(), phase.cos(), torch.full_like(t, math.log2(s) / 3)], dim=-1
    )


class Forecaster(nn.Module):
    """Один слой энкодера и один слой декодера. Все будущие позиции предсказываются сразу."""

    def __init__(self, d):
        super().__init__()
        kw = dict(
            d_model=d,
            nhead=2,
            dim_feedforward=11 if d == 8 else 2 * d,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.past = nn.Linear(5, d)
        self.query = nn.Linear(5, d)
        self.encoder = nn.TransformerEncoderLayer(**kw)
        self.decoder = nn.TransformerDecoderLayer(**kw)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, history, guess, positions, center=None):
        # В обычном режиме среднее зависит от черновика. Для контрольного опыта его можно задать.
        if center is None:
            center = torch.cat([history, guess], 1).mean(1, keepdim=True)
        n = history.shape[1]
        a = torch.cat([(history - center).unsqueeze(-1), positions[:, :n]], -1)
        b = torch.cat([(guess - center).unsqueeze(-1), positions[:, n:]], -1)
        memory = self.encoder(self.past(a))
        hidden = self.decoder(self.query(b), memory)
        return center + self.head(hidden).squeeze(-1)


class ForecastModel(nn.Module):
    """Одиночный Transformer и варианты уточнения прогноза по алгоритму Scaleformer."""

    def __init__(self, name, scale, d=16):
        super().__init__()
        assert name in MAIN + CONTROLS + PARTIAL
        self.name = name
        self.scale = scale
        self.factors = (1,) if name == "direct" else (1, 1, 1, 1) if name == "flat_loop" else SCALES
        self.feedback = name != "no_feedback"
        if name in PARTIAL:
            pattern = name
        elif name in ("untied", "untied_small"):
            pattern = "ABCD"
        else:
            pattern = "A" * len(self.factors)
        self.order = block_order(pattern)
        self.tied = len(set(self.order)) == 1
        width = d // 2 if name == "untied_small" else d
        # Строим самый точный блок первым. При том же seed начальные веса на шаге 1 ч совпадают.
        self.blocks = nn.ModuleList([Forecaster(width) for _ in range(len(set(self.order)))])
        for factor in SCALES:
            self.register_buffer(f"pos_{factor}", calendar(factor), persistent=False)

    def forward(self, x, hour, cut=False, stop_at=None):
        anchor = x[:, -1:]
        history = (x - anchor) / self.scale
        preds = []
        prev = None
        for i, s in enumerate(self.factors):
            n = HORIZON // s
            if prev is None or cut or not self.feedback:
                guess = x.new_zeros(len(x), n)
            else:
                guess = resize(prev.detach(), n)
            block = self.blocks[self.order[i]]
            pos = getattr(self, f"pos_{s}")[hour]
            prev = block(pool(history, s), guess, pos)
            preds.append(anchor + self.scale * prev)
            if stop_at == i + 1:
                break
        return preds

    def last_only(self, x, hour):
        """Последний проход с пустым черновиком не зависит от трёх ранних проходов."""
        anchor = x[:, -1:]
        history = (x - anchor) / self.scale
        guess = x.new_zeros(len(x), HORIZON)
        hourly = self.blocks[0](history, guess, self.pos_1[hour])
        return anchor + self.scale * hourly


def objective(preds, y, factors, scale):
    weights = (1.0,) if len(preds) == 1 else tuple(1 / s for s in SCALES)
    terms = [w * F.mse_loss(p, pool(y, s)) for p, s, w in zip(preds, factors, weights)]
    return sum(terms) / (sum(weights) * scale**2)
