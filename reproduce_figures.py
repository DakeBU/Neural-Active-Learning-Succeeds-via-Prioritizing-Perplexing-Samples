#!/usr/bin/env python3
"""Small, self-contained reproduction for the active-learning simulations.

The original experiments in src/legacy use larger dimensions and longer
training schedules. This script keeps the same feature/noise data model and
the same "prioritize perplexing samples" selection rule, but uses a compact
CPU-friendly configuration for a smoke-test figure.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

plt.rcParams.update(
    {
        "font.size": 18,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.titlesize": 24,
        "axes.labelsize": 20,
        "legend.fontsize": 18,
    }
)


@dataclass
class Config:
    seed: int = 3407
    n_train: int = 240
    n_test: int = 800
    d: int = 64
    width: int = 24
    easy_strength: float = 6.0
    hard_strength: float = 2.4
    easy_probability: float = 0.84
    noise_scale: float = 0.75
    initial_labels: int = 16
    add_per_round: int = 14
    rounds: int = 7
    epochs_per_round: int = 10
    lr: float = 0.12
    q: int = 1


class TwoLayerNAL(nn.Module):
    """Two-branch two-layer network used in the active-learning simulations."""

    def __init__(self, d: int, width: int, q: int) -> None:
        super().__init__()
        self.q = q
        self.Wp = nn.Parameter(torch.empty(d, width))
        self.Wn = nn.Parameter(torch.empty(d, width))
        nn.init.normal_(self.Wp, std=1e-3)
        nn.init.normal_(self.Wn, std=1e-3)

    def act(self, value: torch.Tensor) -> torch.Tensor:
        return torch.pow(F.relu(value), self.q)

    def forward(self, signal: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        positive = self.act(signal @ self.Wp).mean(dim=1) + self.act(noise @ self.Wp).mean(dim=1)
        negative = self.act(signal @ self.Wn).mean(dim=1) + self.act(noise @ self.Wn).mean(dim=1)
        return positive - negative


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_dataset(cfg: Config, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    labels = torch.cat((torch.ones(n // 2), -torch.ones(n - n // 2)))
    order = torch.randperm(n)
    labels = labels[order]

    easy_feature = torch.rand(n) < cfg.easy_probability
    signal = torch.zeros(n, cfg.d)
    signal[easy_feature, 0] = labels[easy_feature] * cfg.easy_strength
    signal[~easy_feature, 1] = labels[~easy_feature] * cfg.hard_strength

    noise = torch.randn(n, cfg.d) * cfg.noise_scale
    noise[:, :2] = 0.0
    return signal, noise, labels, easy_feature


def balanced_initial_indices(labels: torch.Tensor, count: int) -> torch.Tensor:
    half = count // 2
    pos = torch.where(labels > 0)[0][torch.randperm((labels > 0).sum())[:half]]
    neg = torch.where(labels < 0)[0][torch.randperm((labels < 0).sum())[: count - half]]
    return torch.cat((pos, neg))[torch.randperm(count)]


def logistic_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.softplus(-logits * labels).mean()


@torch.no_grad()
def accuracy(model: TwoLayerNAL, signal: torch.Tensor, noise: torch.Tensor, labels: torch.Tensor) -> float:
    pred = torch.where(model(signal, noise) >= 0, 1.0, -1.0)
    return (pred == labels).float().mean().item()


def train_for_round(
    model: TwoLayerNAL,
    optimizer: torch.optim.Optimizer,
    train_signal: torch.Tensor,
    train_noise: torch.Tensor,
    train_labels: torch.Tensor,
    epochs: int,
) -> float:
    last_loss = 0.0
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = logistic_loss(model(train_signal, train_noise), train_labels)
        loss.backward()
        optimizer.step()
        last_loss = loss.item()
    return last_loss


def run_strategy(
    strategy: str,
    cfg: Config,
    train_signal: torch.Tensor,
    train_noise: torch.Tensor,
    train_labels: torch.Tensor,
    train_easy: torch.Tensor,
    test_signal: torch.Tensor,
    test_noise: torch.Tensor,
    test_labels: torch.Tensor,
    initial: torch.Tensor,
) -> dict[str, list[float]]:
    set_seed(cfg.seed + (0 if strategy == "perplexing" else 97))
    model = TwoLayerNAL(cfg.d, cfg.width, cfg.q)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr)

    labeled = initial.clone()
    all_indices = torch.arange(len(train_labels))
    history: dict[str, list[float]] = {
        "labels": [],
        "train_loss": [],
        "test_accuracy": [],
        "hard_fraction": [],
        "mean_pool_margin": [],
    }

    for round_id in range(cfg.rounds):
        loss = train_for_round(
            model,
            optimizer,
            train_signal[labeled],
            train_noise[labeled],
            train_labels[labeled],
            cfg.epochs_per_round,
        )

        pool_mask = torch.ones(len(train_labels), dtype=torch.bool)
        pool_mask[labeled] = False
        pool = all_indices[pool_mask]
        with torch.no_grad():
            margins = model(train_signal[pool], train_noise[pool]).abs()

        history["labels"].append(float(len(labeled)))
        history["train_loss"].append(float(loss))
        history["test_accuracy"].append(accuracy(model, test_signal, test_noise, test_labels))
        history["hard_fraction"].append(float((~train_easy[labeled]).float().mean().item()))
        history["mean_pool_margin"].append(float(margins.mean().item()))

        if round_id == cfg.rounds - 1 or len(pool) == 0:
            break

        take = min(cfg.add_per_round, len(pool))
        if strategy == "perplexing":
            chosen_local = torch.topk(margins, take, largest=False).indices
        elif strategy == "random":
            chosen_local = torch.randperm(len(pool))[:take]
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        labeled = torch.cat((labeled, pool[chosen_local])).unique()

    return history


def plot_results(results: dict[str, dict[str, list[float]]], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    colors = {"perplexing": "#1f77b4", "random": "#7f7f7f"}
    labels = {"perplexing": "Perplexing samples", "random": "Random samples"}

    for key, history in results.items():
        xs = history["labels"]
        axes[0].plot(xs, history["test_accuracy"], marker="o", linewidth=2.2, color=colors[key], label=labels[key])
        axes[1].plot(xs, history["hard_fraction"], marker="o", linewidth=2.2, color=colors[key], label=labels[key])
        axes[2].plot(xs, history["train_loss"], marker="o", linewidth=2.2, color=colors[key], label=labels[key])

    axes[0].set_title("Test accuracy", fontweight="bold")
    axes[0].set_xlabel("Labeled samples", fontweight="bold")
    axes[0].set_ylabel("Accuracy", fontweight="bold")
    axes[0].set_ylim(0.45, 1.02)
    axes[0].grid(alpha=0.25)

    axes[1].set_title("Hard-feature coverage", fontweight="bold")
    axes[1].set_xlabel("Labeled samples", fontweight="bold")
    axes[1].set_ylabel("Fraction", fontweight="bold")
    axes[1].set_ylim(0.0, 0.65)
    axes[1].grid(alpha=0.25)

    axes[2].set_title("Training loss", fontweight="bold")
    axes[2].set_xlabel("Labeled samples", fontweight="bold")
    axes[2].set_ylabel("Logistic loss", fontweight="bold")
    axes[2].grid(alpha=0.25)

    for ax in axes:
        ax.tick_params(axis="both", which="major", labelsize=16, width=1.5)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight("bold")
        ax.legend(frameon=False, prop={"size": 17, "weight": "bold"})

    fig.tight_layout()
    path = output_dir / "active_learning_perplexing_samples_demo.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("Figures"))
    parser.add_argument("--epochs-per-round", type=int, default=Config.epochs_per_round)
    parser.add_argument("--rounds", type=int, default=Config.rounds)
    parser.add_argument("--seed", type=int, default=Config.seed)
    args = parser.parse_args()

    cfg = Config(seed=args.seed, epochs_per_round=args.epochs_per_round, rounds=args.rounds)
    set_seed(cfg.seed)

    train_signal, train_noise, train_labels, train_easy = make_dataset(cfg, cfg.n_train)
    test_signal, test_noise, test_labels, _ = make_dataset(cfg, cfg.n_test)
    initial = balanced_initial_indices(train_labels, cfg.initial_labels)

    results = {
        "perplexing": run_strategy(
            "perplexing",
            cfg,
            train_signal,
            train_noise,
            train_labels,
            train_easy,
            test_signal,
            test_noise,
            test_labels,
            initial,
        ),
        "random": run_strategy(
            "random",
            cfg,
            train_signal,
            train_noise,
            train_labels,
            train_easy,
            test_signal,
            test_noise,
            test_labels,
            initial,
        ),
    }

    figure_path = plot_results(results, args.output_dir)
    summary = {"config": asdict(cfg), "results": results, "figure": str(figure_path)}
    summary_path = args.output_dir / "active_learning_perplexing_samples_demo.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {figure_path}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
