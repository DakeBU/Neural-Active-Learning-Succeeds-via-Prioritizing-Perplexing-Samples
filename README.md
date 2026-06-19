# Provably Neural Active Learning Succeeds via Prioritizing Perplexing Samples

Official Implementation of **Provably Neural Active Learning Succeeds via Prioritizing Perplexing Samples**.

This repository contains code for reproducing the simulation figures in the paper.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 reproduce_figures.py
```

The command reproduces Figure 2 with the paper hyperparameters and writes:

- `Figures/Figure_2_learning_memorization_progress.png`
- `Figures/Figure_2_learning_memorization_progress.json`

The script compares the full-trained model with Random Sampling, Uncertainty Sampling, and Diversity Sampling. Each panel follows the paper figure layout: feature/noise learning progress, train/test loss, and accuracy.

## Reproduced Figure

![Reproduced Figure 2](Figures/Figure_2_learning_memorization_progress.png)

## Repository Layout

- `reproduce_figures.py`: self-contained reproduction of Figure 2 using the paper hyperparameters by default.
- `src/legacy/`: reference scripts for paper-scale experiments.
- `CITATION.bib`: BibTeX entry for the paper.

## Citation

If this code is useful, please cite:

```bibtex
@InProceedings{pmlr-v235-bu24a,
  title = {Provably Neural Active Learning Succeeds via Prioritizing Perplexing Samples},
  author = {Bu, Dake and Huang, Wei and Suzuki, Taiji and Cheng, Ji and Zhang, Qingfu and Xu, Zhiqiang and Wong, Hau-San},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning},
  pages = {4642--4695},
  year = {2024},
  volume = {235},
  series = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url = {https://proceedings.mlr.press/v235/bu24a.html}
}
```
