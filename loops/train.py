"""Train one configuration or the whole grid in isolated, non-overwriting directories."""

import argparse
import csv
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from .data import ROOT, sources, verify

SEEDS = (7, 17, 27, 37, 47)
RUNNER = ROOT / "vendor/scaleformer/run.py"


@dataclass(frozen=True)
class Experiment:
    dataset: str
    model: str
    loss: str
    horizon: int
    variant: str
    repeats: int = 5
    seed: int = 2022
    paired: bool = False

    @property
    def tag(self):
        prefix = f"seed-{self.seed}-" if self.paired else ""
        return f"{prefix}{self.dataset}-{self.model}-{self.loss}-{self.horizon}-{self.variant}"

    @property
    def cpu_threads(self):
        """Reproduce the CPU worker budget for the matched-seed comparisons."""
        if not self.paired or self.seed == 7:
            return 3
        if self.seed == 17 and self.horizon in (32, 48):
            return 3
        return 1

    @property
    def is_reference(self):
        return (self.dataset, self.model, self.loss, self.variant) == (
            "ili",
            "InformerMS",
            "adaptive",
            "official",
        ) and not self.paired


def grid(paired=False):
    """The main grid seeds once per series. Each paired run gets its own fresh process."""
    with (ROOT / "configs/main.csv").open() as file:
        for row in csv.DictReader(file):
            args = (row["dataset"], row["model"], row["loss"], int(row["horizon"]), row["variant"])
            if not paired:
                yield Experiment(*args, repeats=int(row["repeats"]))
            elif args[:3] == ("ili", "InformerMS", "adaptive"):
                for seed in SEEDS:
                    yield Experiment(*args, repeats=1, seed=seed, paired=True)


def train(job, output, epochs, threads, keep_weights):
    source = sources()[job.dataset]
    data = ROOT / source["file"]
    if not data.exists():
        raise FileNotFoundError(f"Run python -m loops.data {job.dataset} first.")
    verify(data.read_bytes(), source["sha256"])
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if "," in env["CUDA_VISIBLE_DEVICES"]:
        raise ValueError("Choose one GPU via CUDA_VISIBLE_DEVICES, or set it to '' for CPU.")
    env.update(
        SF_VARIANT=job.variant,
        SF_SEED=str(job.seed),
        TORCH_CPUS=str(threads),
        SF_RELEASE_CHECKPOINTS="0" if keep_weights else "1",
        MPLBACKEND="Agg",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )

    folder = output / job.tag
    folder.mkdir(parents=True, exist_ok=False)
    local_file = folder / source["file"]
    local_file.parent.mkdir(parents=True)
    shutil.copyfile(data, local_file)
    config = ["managed", job.dataset, job.model, job.loss, job.horizon, job.variant, job.repeats]
    (folder / "config.tsv").write_text("\t".join(map(str, config)) + "\n")
    command = [
        sys.executable,
        "-u",
        str(RUNNER),
        "--data_path",
        data.name,
        "--model",
        job.model,
        "--loss",
        job.loss,
        "--pred_len",
        str(job.horizon),
        "--itr",
        str(job.repeats),
        "--num_workers",
        "0",
        "--train_epochs",
        str(epochs),
    ]
    log = folder / "train.log"
    print(f"{job.tag} → {log}", flush=True)
    with log.open("w") as stream:
        subprocess.run(
            command, env=env, cwd=folder, stdout=stream, stderr=subprocess.STDOUT, check=True
        )
    for artifact in ("metrics.npy", "forecasts.npz"):
        if len(list(folder.glob(f"results/*/{artifact}"))) != job.repeats:
            raise RuntimeError(f"Incomplete run. See {log}")
    if keep_weights and job.is_reference:
        dest = output / "reference"
        dest.mkdir(exist_ok=True)
        for file in folder.glob("checkpoints/*/checkpoint.pth"):
            target = dest / (file.parent.name + ".pth")
            try:
                os.link(file, target)
            except OSError:
                shutil.copyfile(file, target)
    (folder / "DONE").write_text("complete\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["ili", "exchange"])
    parser.add_argument("--model", choices=sorted({job.model for job in grid()}))
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--variant", choices=["official", "untied", "reset", "untied_reset"])
    parser.add_argument("--loss", choices=["adaptive", "mse"])
    parser.add_argument("--paired", action="store_true", help="Use five independent matched seeds.")
    parser.add_argument("--all", action="store_true", help="Run all matching configurations.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-weights", action="store_true")
    parser.add_argument("--repeats", type=int, choices=range(1, 6))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--threads", type=int, help="Override the original CPU thread budget.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if (
        args.epochs < 1
        or (args.threads is not None and args.threads < 1)
        or (args.paired and args.repeats)
    ):
        parser.error("Use positive epochs/threads and omit --repeats with --paired.")
    dataset = args.dataset or "ili"
    model = args.model or "InformerMS"
    default_loss = "adaptive" if model.endswith("MS") else "mse"
    defaults = Experiment(
        dataset, model, default_loss, 96 if dataset == "exchange" else 24, "official"
    )
    fields = ("dataset", "model", "loss", "horizon", "variant")
    filters = {
        k: getattr(args, k) if args.all or getattr(args, k) is not None else getattr(defaults, k)
        for k in fields
    }
    jobs = [
        job
        for job in grid(args.paired)
        if all(value is None or getattr(job, k) == value for k, value in filters.items())
    ]
    if not jobs:
        parser.error(
            "No such configuration in configs/main.csv. Check the horizon, variant and loss."
        )
    for job in jobs:
        if args.repeats:
            job = replace(job, repeats=args.repeats)
        if args.dry_run:
            print(job.tag, "×", job.repeats)
        else:
            train(
                job,
                args.output.resolve(),
                args.epochs,
                args.threads or job.cpu_threads,
                args.keep_weights,
            )


if __name__ == "__main__":
    main()
