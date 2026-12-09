# When weak papers count: evaluation, not reviewer supply, drives peer-review overload

Code and aggregate data for the paper by Andrew Reid Bell (Cornell University).

Archived version used in the submitted paper (v1.1): https://doi.org/10.5281/zenodo.25023342 (earlier v1.0: https://doi.org/10.5281/zenodo.25021206)

A minimal agent-based model in which researchers copy the practices of better-rated colleagues. Review load stays bounded only if an extra weak paper earns its author less than the time it costs. The model compares twelve evaluation frameworks in use, and every reform raised in a sample of public Bluesky discussion, as settings of one grammar of levers held by evaluators, outlets, reviewers and researchers.

## Contents

| Path | What it is |
| --- | --- |
| `core.py` | The core model: writing, judging, and one scoring function for all twelve evaluation frameworks. `python core.py` runs the frameworks and the two-dimension map (Fig. 2) |
| `strategies.py` | The yearly loop (`World`) and the lever grammar. `python strategies.py` runs the reforms, the partial-adoption (leakage) experiments and the cost sweeps (Figs 3 and 4, Table 2) |
| `extensions/` | Five extensions, each a subclass of `strategies.World` that changes one or two steps: co-author credit, multi-year windows, capacity bought with care, grants, and careers. `python -m extensions.run` (about 3 minutes) |
| `booklet.py`, `validity.py`, `fig_booklet.py` | Sensitivity analysis: one-at-a-time sweeps of every parameter and 300 Latin hypercube draws, checked against the documented patterns (about 10 minutes) |
| `fig_proposals.py`, `fig_condition.py`, `fig_extensions.py` | Figures 1–4 and Supplementary Fig. 1 |
| `results/` | Every model output used in the paper (CSV) and the figures |
| `docs/ODD+D_protocol.md` | Full model description following the ODD+D protocol: Part A, the core and the lever grammar; Part B, the extensions |
| `docs/sensitivity_analysis.md` | The sensitivity analysis: what the model reproduces, and how far that holds as each assumption varies |
| `social/` | The Bluesky study: collection, coding and analysis code, and aggregate results only (see `social/README.md`) |

## Running

```
pip install -r requirements.txt
python core.py                  # frameworks and map
python strategies.py            # reforms, leakage, costs
python -m extensions.run        # extensions
python booklet.py && python validity.py && python fig_booklet.py   # sensitivity analysis
python fig_condition.py && python fig_proposals.py && python fig_extensions.py
```

All runs use ten seeds, and a 300-year run takes under a second. Results are reported as means over model years 250–299. Model years are an abstraction, not calendar years (see the paper's Methods).

## Data

The model uses no input data. The Bluesky study shares only aggregate counts of posts and distinct authors. Post text, account identifiers and the hand-coded precision sample are not included, to protect the authors of public posts. The hand-coded sample is available from the author on request.

## Use of AI

An AI system (Claude, Anthropic) wrote the model and analysis code and ran the experiments, under the author's direction. The author designed the study and chose and checked the assumptions and comparisons.

## Licence

MIT (see `LICENSE`).
