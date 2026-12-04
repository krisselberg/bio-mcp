# `bio-mcp`

Class-conditional hierarchical conformal prediction (`Mondrian-HCP`, `Sub-MCP`, `SP-HCP`, and held-out `Cluster-CV+`) for calibrated abstention in bioacoustics.

> **Calibrated Abstention for Bioacoustic Classifiers Under Extreme Class Imbalance and Individual Clustering**
> Kristoffer Selberg (ORCID: [0009-0007-7995-7655](https://orcid.org/0009-0007-7995-7655))

## Repository Layout

- `bio_mcp/` — Core conformal prediction solvers (`conformal.py`: LAC/APS/RAPS, `Mondrian-HCP`, `Sub-MCP`, `SP-HCP`, `Cluster-CV+`, Marginal SCP, Call-Level MCP, Clustered CP, Temperature Scaling)
- `tests/` — Automated unit-test suite (5/5 mathematical invariant checks)
- `scripts/` — Multi-species benchmark runner, LaTeX table generator, and figure generator
- `results/` — Canonical 300-split / 500-trial JSON (`bio_conformal_results.json`)
- `paper/` — Self-contained LaTeX manuscript source, tables, and 300-DPI figures

## Quickstart & Verification

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run unit tests (5/5)
python -m unittest discover -s tests -v

# Regenerate all LaTeX tables and figures from results/bio_conformal_results.json
python scripts/generate_tables.py
python scripts/generate_figures.py
```

## Reproducing the Full Benchmark From Scratch

Public corpora (not redistributed here; place under `data/`) and open pretrained encoders:
- **Zebra Finches:** Elie & Theunissen (2016) public repertoire archive
- **Egyptian Fruit Bats:** Prat et al. (2017, *Scientific Data*, `files202`, 250 kHz)
- **Project CETI Sperm Whales:** Sharma et al. (2024, `sw-combinatoriality/data/`)
- **Pretrained Encoders:** `davidrrobinson/BioLingual` and `facebook/hubert-base-ls960` (HuggingFace)

Run `python scripts/run_bio_conformal_benchmark.py` to regenerate `results/bio_conformal_results.json`.

## License

MIT License (see `LICENSE`).
