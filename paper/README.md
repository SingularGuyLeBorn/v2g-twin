# Paper 1 Manuscript (*Energy*, Elsevier) — Complete & Verified

- **Target Journal**: *Energy* (Elsevier), `elsarticle` preprint format.
- **Title**: *Full-year health-aware day-ahead envelope scheduling and safe reinforcement learning rolling correction for coupled EV charging and edge-service operation under distribution-network constraints*
- **Status**: **100% populated from verified Case A–D JSON outputs** (`results/energy_paper/case_{a,b,c,d}.json`), **zero `[TBD]` placeholders**, all **7 publication-grade 300 DPI figures** rendered and visually verified, passing `check_structure.py` cleanly.

---

## Manuscript Files

- `main.tex` — front matter, full quantitative abstract, keywords, section inputs.
- `highlights.md` — 5 concise *Energy* highlights ($\le 85$ chars each).
- `sections/intro.tex` — Introduction, literature positioning (Table 1), and 4 contributions.
- `sections/method.tex` — Three-timescale mathematical formulation, Fig. 1 (`energy_architecture.png`), two-stage safety layer, centralized `Safe-RL` & distributed `GNN-MAPPO`.
- `sections/setup.tex` — 10-ZEA modified 20 kV IEEE 33-bus testbed (Table 2), dual-track 365-day provenance (Table 3), and benchmark protocol.
- `sections/results.tex` — Full verified Cases A–D (Tables 4–8 and Figs. 2–7).
- `sections/discussion.tex` — Centralized vs. GNN-MAPPO insights, AC loss margin finding, and bridge to bi-level siting.
- `sections/conclusion.tex` — Verified quantitative summary and future work.
- `references.bib` — Complete bibliography.

---

## Figures & Source Scripts

| Figure | File | Source Script / Data |
|---|---|---|
| Fig. 1 | `figures/energy_architecture.png` | `scripts/render_energy_figures.py` |
| Fig. 2 | `figures/case_a_seasonal_envelopes.png` | `scripts/run_energy_case_a.py` (`case_a.json`) |
| Fig. 3 | `figures/case_a_annual_365d.png` | `scripts/run_energy_case_a.py` (`case_a.json`) |
| Fig. 4 | `figures/case_a_spatiotemporal_heatmaps.png` | `scripts/run_energy_case_a.py` (`case_a.json`) |
| Fig. 5 | `figures/case_b_sensitivity.png` | `scripts/run_energy_case_b.py` (`case_b.json`) |
| Fig. 6 | `figures/case_c_benchmarks.png` | `scripts/run_energy_case_c.py` (`case_c.json`) |
| Fig. 7 | `figures/case_d_scalability_ac.png` | `scripts/run_energy_case_d.py` (`case_d.json`) |

---

## Validation & Compile

```bash
cd paper && python check_structure.py
pdflatex main && bibtex main && pdflatex main && pdflatex main
```
