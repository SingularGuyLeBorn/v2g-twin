# Paper draft

Target: **Energy** (Elsevier), `elsarticle` preprint format.

## Files

- `main.tex` — front matter, abstract, keywords, section inputs.
- `sections/` — introduction, method, setup, results, discussion, conclusion.
- `references.bib` — bibliography.
- `figures/` — exported experiment figures (copied from `results/`).

## Compile

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

LaTeX is not installed on the current Windows machine, so the PDF has not
been compiled here. The `.tex` sources are self-contained apart from the
standard `elsarticle` class and the packages listed in `main.tex`.

## Figures and tables

| Figure / table | Source script | File |
|---|---|---|
| Fig. closed loop | `python -m v2g` | `figures/closed_loop.png` |
| Fig. PINN tracking | `scripts/run/run_pinn_soh.py` | `figures/soh_tracking.png` |
| Fig. 2×2 attribution | `scripts/run/run_attribution.py` | `figures/attribution.png` |
| Fig. 30-day SOH | `scripts/run/run_multiday.py` | `figures/soh.png` |
| Fig. AGC tracking | `scripts/run/run_agc_tracking.py` | `figures/tracking.png` |
| Table PINN | `data/pinn_soh_report.json` | — |
| Table observer | `results/pinn_soh/summary.json` | — |
| Table 2×2 | `results/attribution/summary.json` | — |
| Table 30-day | `results/multiday/summary.json`, `results/seasonal/summary.json` | — |
| Table stochastic | `results/stochastic/summary.json` | — |
| Table risk | `results/risk/summary.json` | — |
| Table public | `results/public_case/summary.json` | — |

## Claim boundary

The draft claims a measured-validated mechanism, not a lifetime prediction
or a frequency-regulation result. The 4 s AGC replay is reported as a
negative boundary. Public data files are shapes; the paper says which columns
remain scenario assumptions.
