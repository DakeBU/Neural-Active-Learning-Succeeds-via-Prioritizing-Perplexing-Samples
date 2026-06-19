# Provably Neural Active Learning Succeeds via Prioritizing Perplexing Samples

Official Implementation of **Provably Neural Active Learning Succeeds via Prioritizing Perplexing Samples**.

This repository contains a reader-friendly reproduction entry point plus the original long-running scripts from the private `DL` working directory.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 reproduce_figures.py
```

The command writes:

- `Figures/active_learning_perplexing_samples_demo.png`
- `Figures/active_learning_perplexing_samples_demo.json`

The quick script runs a compact CPU experiment for the two-layer neural active-learning model. It compares the paper's perplexing/low-confidence sample rule against random sampling and plots test accuracy, hard-feature coverage, and training loss.

## Reproduced Figure

![Reproduced active-learning figure](Figures/active_learning_perplexing_samples_demo.png)

## Repository Layout

- `reproduce_figures.py`: self-contained, deterministic CPU reproduction for a smoke-test figure.
- `src/legacy/`: paper-scale scripts copied from the original `DL` codebase. These scripts preserve the original hard-coded experiment settings and can be used for longer runs.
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
