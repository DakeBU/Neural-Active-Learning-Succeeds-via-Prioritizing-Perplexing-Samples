#!/usr/bin/env python3
"""Reproduce the Figure 2 simulation from the paper.

The figure compares a full-trained two-layer ReLU CNN with three querying
algorithms: Random Sampling, Uncertainty Sampling, and Diversity Sampling.
Each panel reports feature/noise learning progress, train/test losses, and
accuracy curves under the feature-noise data model.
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
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from torch import nn


plt.rcParams.update(
    {
        "font.size": 18,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.titlesize": 18,
        "axes.labelsize": 18,
        "legend.fontsize": 14,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


@dataclass
class Config:
    seed: int = 3407
    n_train: int = 200
    n_test: int = 2000
    d: int = 2000
    width: int = 20
    epochs_before_query: int = 200
    epochs_after_query: int = 200
    initial_labels: int = 10
    query_labels: int = 30
    pool_size: int = 190
    strong_feature_norm: float = 9.0
    weak_feature_norm: float = 3.0
    weak_probability: float = 0.2
    noise_scale: float = 0.9
    lr: float = 0.1
    q: int = 1
    record_every: int = 5


class TwoLayerCNN(nn.Module):
    def __init__(self, d: int, width: int, q: int) -> None:
        super().__init__()
        self.q = q
        self.Wp = nn.Parameter(torch.empty(d, width))
        self.Wn = nn.Parameter(torch.empty(d, width))
        nn.init.normal_(self.Wp, std=1e-3)
        nn.init.normal_(self.Wn, std=1e-3)

    def act(self, x: torch.Tensor) -> torch.Tensor:
        return torch.pow(F.relu(x), self.q)

    def forward(self, feature_patch: torch.Tensor, noise_patch: torch.Tensor) -> torch.Tensor:
        pos = self.act(feature_patch @ self.Wp).mean(dim=1) + self.act(noise_patch @ self.Wp).mean(dim=1)
        neg = self.act(feature_patch @ self.Wn).mean(dim=1) + self.act(noise_patch @ self.Wn).mean(dim=1)
        return pos - neg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_dataset(cfg: Config, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    labels = torch.cat((torch.ones(n // 2), -torch.ones(n - n // 2)))
    feature_patch = torch.zeros(n, cfg.d)
    weak_mask = torch.rand(n) < cfg.weak_probability
    feature_patch[~weak_mask, 0] = labels[~weak_mask] * cfg.strong_feature_norm
    feature_patch[weak_mask, 1] = labels[weak_mask] * cfg.weak_feature_norm
    noise_patch = torch.randn(n, cfg.d) * cfg.noise_scale
    noise_patch[:, :2] = 0.0
    permutation = torch.randperm(n)
    return feature_patch[permutation], noise_patch[permutation], labels[permutation], weak_mask[permutation]


def choose_initial(labels: torch.Tensor, weak_mask: torch.Tensor, cfg: Config) -> torch.Tensor:
    # Figure 2 uses a small initial set with limited weak-feature coverage.
    strong = torch.where(~weak_mask)[0]
    weak = torch.where(weak_mask)[0]
    strong_take = min(cfg.initial_labels - 2, len(strong))
    weak_take = cfg.initial_labels - strong_take
    initial = torch.cat((strong[:strong_take], weak[:weak_take]))
    return initial[torch.randperm(len(initial))]


def logistic_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.softplus(-logits * labels).mean()


@torch.no_grad()
def loss_and_acc(
    model: TwoLayerCNN,
    x1: torch.Tensor,
    x2: torch.Tensor,
    y: torch.Tensor,
) -> tuple[float, float]:
    logits = model(x1, x2)
    loss = logistic_loss(logits, y).item()
    pred = torch.where(logits >= 0, 1.0, -1.0)
    acc = (pred == y).float().mean().item()
    return loss, acc


@torch.no_grad()
def evaluation_metrics(
    model: TwoLayerCNN,
    test_x1: torch.Tensor,
    test_x2: torch.Tensor,
    test_y: torch.Tensor,
    test_weak: torch.Tensor,
) -> tuple[float, float, float, float]:
    logits = model(test_x1, test_x2)
    test_loss = logistic_loss(logits, test_y).item()
    pred = torch.where(logits >= 0, 1.0, -1.0)
    correct = pred == test_y
    test_acc = correct.float().mean().item()
    strong_acc = correct[~test_weak].float().mean().item()
    weak_acc = correct[test_weak].float().mean().item()
    return test_loss, test_acc, strong_acc, weak_acc


@torch.no_grad()
def progress_metrics(
    model: TwoLayerCNN,
    x1: torch.Tensor,
    x2: torch.Tensor,
    weak_mask: torch.Tensor,
) -> tuple[float, float, float]:
    strong_example = x1[~weak_mask][0]
    weak_example = x1[weak_mask][0]
    gamma_1 = max(
        torch.max(torch.abs(model.Wp.T @ strong_example)).item(),
        torch.max(torch.abs(model.Wn.T @ strong_example)).item(),
    )
    gamma_2 = max(
        torch.max(torch.abs(model.Wp.T @ weak_example)).item(),
        torch.max(torch.abs(model.Wn.T @ weak_example)).item(),
    )
    rho = max(
        torch.max(torch.abs(model.Wp.T @ x2.T)).item(),
        torch.max(torch.abs(model.Wn.T @ x2.T)).item(),
    )
    return gamma_1, gamma_2, rho


@torch.no_grad()
def feature_distance(
    model: TwoLayerCNN,
    current_x1: torch.Tensor,
    current_x2: torch.Tensor,
    pool_x1: torch.Tensor,
    pool_x2: torch.Tensor,
) -> torch.Tensor:
    train_pos = F.relu(model.Wp.T @ current_x1.T) + F.relu(model.Wp.T @ current_x2.T)
    train_neg = F.relu(model.Wn.T @ current_x1.T) + F.relu(model.Wn.T @ current_x2.T)
    train_center = torch.cat((train_pos, train_neg), dim=0).mean(dim=1, keepdim=True)
    pool_pos = F.relu(model.Wp.T @ pool_x1.T) + F.relu(model.Wp.T @ pool_x2.T)
    pool_neg = F.relu(model.Wn.T @ pool_x1.T) + F.relu(model.Wn.T @ pool_x2.T)
    pool_repr = torch.cat((pool_pos, pool_neg), dim=0)
    return torch.norm(pool_repr - train_center, p=1, dim=0)


def train_trace(
    model: TwoLayerCNN,
    cfg: Config,
    train_x1: torch.Tensor,
    train_x2: torch.Tensor,
    train_y: torch.Tensor,
    train_weak: torch.Tensor,
    test_x1: torch.Tensor,
    test_x2: torch.Tensor,
    test_y: torch.Tensor,
    test_weak: torch.Tensor,
    epochs: int,
    start_step: int = 0,
) -> dict[str, list[float]]:
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)
    trace = {k: [] for k in ["t", "gamma1", "gamma2", "rho", "train_loss", "test_loss", "train_acc", "test_acc", "test_acc_strong", "test_acc_weak"]}
    for local_t in range(epochs):
        opt.zero_grad()
        loss = logistic_loss(model(train_x1, train_x2), train_y)
        loss.backward()
        opt.step()

        should_record = (local_t == 0) or ((local_t + 1) % cfg.record_every == 0) or (local_t + 1 == epochs)
        if not should_record:
            continue

        g1, g2, rho = progress_metrics(model, train_x1, train_x2, train_weak)
        train_loss, train_acc = loss_and_acc(model, train_x1, train_x2, train_y)
        test_loss, test_acc, strong_acc, weak_acc = evaluation_metrics(model, test_x1, test_x2, test_y, test_weak)
        trace["t"].append(start_step + local_t + 1)
        trace["gamma1"].append(g1)
        trace["gamma2"].append(g2)
        trace["rho"].append(rho)
        trace["train_loss"].append(train_loss)
        trace["test_loss"].append(test_loss)
        trace["train_acc"].append(train_acc)
        trace["test_acc"].append(test_acc)
        trace["test_acc_strong"].append(strong_acc)
        trace["test_acc_weak"].append(weak_acc)
    return trace


def extend_trace(left: dict[str, list[float]], right: dict[str, list[float]]) -> dict[str, list[float]]:
    return {key: left[key] + right[key] for key in left}


def run_full(
    cfg: Config,
    train_x1: torch.Tensor,
    train_x2: torch.Tensor,
    train_y: torch.Tensor,
    train_weak: torch.Tensor,
    test_x1: torch.Tensor,
    test_x2: torch.Tensor,
    test_y: torch.Tensor,
    test_weak: torch.Tensor,
) -> dict[str, list[float]]:
    set_seed(cfg.seed + 11)
    model = TwoLayerCNN(cfg.d, cfg.width, cfg.q)
    return train_trace(model, cfg, train_x1, train_x2, train_y, train_weak, test_x1, test_x2, test_y, test_weak, cfg.epochs_before_query)


def run_query_method(
    method: str,
    cfg: Config,
    train_x1: torch.Tensor,
    train_x2: torch.Tensor,
    train_y: torch.Tensor,
    train_weak: torch.Tensor,
    test_x1: torch.Tensor,
    test_x2: torch.Tensor,
    test_y: torch.Tensor,
    test_weak: torch.Tensor,
    initial: torch.Tensor,
) -> dict[str, list[float]]:
    set_seed(cfg.seed + {"random": 21, "uncertainty": 31, "diversity": 41}[method])
    all_idx = torch.arange(len(train_y))
    pool = all_idx[~torch.isin(all_idx, initial)][: cfg.pool_size]
    model_before = TwoLayerCNN(cfg.d, cfg.width, cfg.q)
    before = train_trace(
        model_before,
        cfg,
        train_x1[initial],
        train_x2[initial],
        train_y[initial],
        train_weak[initial],
        test_x1,
        test_x2,
        test_y,
        test_weak,
        cfg.epochs_before_query,
    )

    with torch.no_grad():
        if method == "random":
            selected_local = torch.randperm(len(pool))[: cfg.query_labels]
        elif method == "uncertainty":
            margins = torch.abs(model_before(train_x1[pool], train_x2[pool]))
            selected_local = torch.topk(margins, cfg.query_labels, largest=False).indices
        elif method == "diversity":
            distances = feature_distance(model_before, train_x1[initial], train_x2[initial], train_x1[pool], train_x2[pool])
            selected_local = torch.topk(distances, cfg.query_labels, largest=True).indices
        else:
            raise ValueError(method)
    queried = pool[selected_local]
    labeled = torch.cat((initial, queried)).unique()

    set_seed(cfg.seed + {"random": 121, "uncertainty": 131, "diversity": 141}[method])
    model_after = TwoLayerCNN(cfg.d, cfg.width, cfg.q)
    after = train_trace(
        model_after,
        cfg,
        train_x1[labeled],
        train_x2[labeled],
        train_y[labeled],
        train_weak[labeled],
        test_x1,
        test_x2,
        test_y,
        test_weak,
        cfg.epochs_after_query,
        start_step=cfg.epochs_before_query,
    )
    trace = extend_trace(before, after)
    trace["queried_weak_fraction"] = [float(train_weak[queried].float().mean().item())]
    trace["labeled_weak_count"] = [int(train_weak[labeled].sum().item())]
    return trace


def annotate_endpoint(ax: plt.Axes, xs: list[float], ys: list[float], color: str) -> None:
    ax.text(xs[-1], ys[-1], f"{ys[-1]:.2f}", color=color, fontsize=14, fontweight="bold", ha="left", va="center")


def plot_block(fig: plt.Figure, spec, title: str, trace: dict[str, list[float]], query_at: int | None) -> None:
    inner = GridSpecFromSubplotSpec(1, 3, subplot_spec=spec, wspace=0.28)
    axes = [fig.add_subplot(inner[0, i]) for i in range(3)]
    t = trace["t"]
    axes[0].plot(t, trace["rho"], color="green", linewidth=2.5, label=r"$\rho$")
    axes[0].plot(t, trace["gamma1"], color="blue", linewidth=2.5, label=r"$\gamma_1$")
    axes[0].plot(t, trace["gamma2"], color="red", linewidth=2.5, label=r"$\gamma_2$")
    axes[0].set_title("Feature & Noise Learning")
    axes[0].set_xlabel("t")
    axes[0].legend(frameon=False, prop={"size": 12, "weight": "bold"})
    annotate_endpoint(axes[0], t, trace["gamma1"], "blue")
    annotate_endpoint(axes[0], t, trace["gamma2"], "red")
    annotate_endpoint(axes[0], t, trace["rho"], "green")

    axes[1].plot(t, trace["train_loss"], color="tab:blue", linewidth=2.5, label="train")
    axes[1].plot(t, trace["test_loss"], color="tab:orange", linewidth=2.5, label="test")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("t")
    axes[1].legend(frameon=False, prop={"size": 12, "weight": "bold"})

    axes[2].plot(t, trace["train_acc"], color="tab:red", linewidth=2.5, label="train")
    axes[2].plot(t, trace["test_acc"], color="black", linewidth=2.5, label="test")
    axes[2].plot(t, trace["test_acc_strong"], color="blue", linewidth=2.5, label="test u1")
    axes[2].plot(t, trace["test_acc_weak"], color="red", linewidth=2.5, label="test u2")
    axes[2].set_title("Accuracy")
    axes[2].set_xlabel("t")
    axes[2].set_ylabel("Accuracy")
    axes[2].set_ylim(0.45, 1.03)
    axes[2].legend(frameon=False, prop={"size": 11, "weight": "bold"})
    annotate_endpoint(axes[2], t, trace["test_acc"], "black")
    annotate_endpoint(axes[2], t, trace["test_acc_weak"], "red")
    annotate_endpoint(axes[2], t, trace["test_acc_strong"], "blue")

    for ax in axes:
        if query_at is not None:
            ax.axvline(query_at, color="gray", linewidth=1.5, alpha=0.7)
        ax.grid(alpha=0.25)
        ax.tick_params(axis="both", labelsize=12, width=1.2)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight("bold")
    axes[1].text(0.5, -0.52, title, transform=axes[1].transAxes, ha="center", fontsize=20, fontweight="bold")


def plot_figure(results: dict[str, dict[str, list[float]]], cfg: Config, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(23, 13))
    outer = GridSpec(2, 2, figure=fig, hspace=0.72, wspace=0.22)
    plot_block(fig, outer[0, 0], "(a) Full trained model", results["full"], query_at=None)
    plot_block(fig, outer[0, 1], "(b) Random Sampling", results["random"], query_at=cfg.epochs_before_query)
    plot_block(fig, outer[1, 0], "(c) Uncertainty Sampling", results["uncertainty"], query_at=cfg.epochs_before_query)
    plot_block(fig, outer[1, 1], "(d) Diversity Sampling", results["diversity"], query_at=cfg.epochs_before_query)
    fig.suptitle("Figure 2: Learning/memorization progress of features and noise", fontsize=24, fontweight="bold")
    path = output_dir / "Figure_2_learning_memorization_progress.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("Figures"))
    parser.add_argument("--d", type=int, default=Config.d)
    parser.add_argument("--seed", type=int, default=Config.seed)
    args = parser.parse_args()

    cfg = Config(seed=args.seed, d=args.d)
    set_seed(cfg.seed)
    train_x1, train_x2, train_y, train_weak = make_dataset(cfg, cfg.n_train)
    test_x1, test_x2, test_y, test_weak = make_dataset(cfg, cfg.n_test)
    initial = choose_initial(train_y, train_weak, cfg)

    results = {
        "full": run_full(cfg, train_x1, train_x2, train_y, train_weak, test_x1, test_x2, test_y, test_weak),
        "random": run_query_method("random", cfg, train_x1, train_x2, train_y, train_weak, test_x1, test_x2, test_y, test_weak, initial),
        "uncertainty": run_query_method("uncertainty", cfg, train_x1, train_x2, train_y, train_weak, test_x1, test_x2, test_y, test_weak, initial),
        "diversity": run_query_method("diversity", cfg, train_x1, train_x2, train_y, train_weak, test_x1, test_x2, test_y, test_weak, initial),
    }
    figure = plot_figure(results, cfg, args.output_dir)
    summary_path = args.output_dir / "Figure_2_learning_memorization_progress.json"
    summary_path.write_text(json.dumps({"config": asdict(cfg), "results": results, "figure": str(figure)}, indent=2), encoding="utf-8")
    print(f"Saved {figure}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
