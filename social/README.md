# Bluesky study: what researchers propose for peer review

This folder collects public Bluesky posts about peer review and counts the distinct authors who propose each reform. It is used for Fig. 1 of the paper. It chooses which reforms the model compares, but it does not feed the model.

## What is in this repository, and what is not

- **Included:** all collection, coding and analysis code, and the aggregate results in `data/results/`. These are counts of posts and distinct authors by month, topic and reform, plus the precision of each keyword rule against hand-coding.
- **Not included:** post text, account identifiers and the hashing salt (`data/raw/`, `data/coded/`, `data/salt.txt`). Posts are public, but they can identify their authors, so only aggregates are shared. The hand-coded precision sample (250 posts, 25 per keyword rule) is available from the author on request.

The code recreates the study from scratch on new data.

## Setup

```
pip install requests pandas matplotlib
python test_offline.py          # checks the pipeline on synthetic data, with no network
```

Post search needs a Bluesky login. Create an **app password** (Settings → Privacy and security → App passwords); never use your main password.

```
export BSKY_HANDLE=yourhandle.bsky.social
export BSKY_APP_PASSWORD=xxxx-xxxx-xxxx-xxxx
export BSKY_CONTACT=you@example.org     # sent with each request, so Bluesky can reach you
```

## Run

| Step | Command | What it does |
| --- | --- | --- |
| 1 | `python collect.py --start 2023-07` | Runs the review and editing searches, the matched searches for each proposed reform, and baseline academic searches, month by month. Resumable |
| 2 | `python panel.py --size 600` | Samples 600 academic accounts from the baseline authors and collects their public posts. Resumable |
| 3 | `python code_posts.py` | Applies the keyword rules in `codebook.py`, replaces post and author ids with salted hashes, and draws a validation sample |
| 4 | `python precision_check.py` | Draws 25 flagged posts per reform rule to hand-code (`proposes`: y/n); run it again after coding to compute each rule's precision |
| 5 | `python analyze.py` | Writes the aggregate tables and figures to `data/results/` |

## Aggregate results (`data/results/`)

| File | Contents |
| --- | --- |
| `interventions.csv` | Posts and distinct authors raising each reform, with the model lever it maps to |
| `interventions_symmetric.csv` | Distinct authors per reform, from all searches and from the matched reform searches only |
| `precision_proposals_v2.csv` | Hand-coded precision of each reform rule (the values used in the paper) |
| `precision_proposals.csv` | An earlier precision check on three rules, before the matched reform searches |
| `topics_by_quarter.csv` | Share of review posts touching each topic, by quarter |
| `trend_search.csv`, `trend_panel.csv` | Review posts per month: across all searches, and within the panel of academic accounts |

`../results/bluesky_interventions.csv` combines the author counts with each rule's precision. It is the input to Fig. 1 (`../fig_proposals.py`).

## Data handling

- Keep `data/raw/` and `data/coded/` private. Never share `data/salt.txt`: without it the hashed ids cannot be linked back to accounts.
- Report only aggregates, and quote no post without its author's permission.
- Check with your institution's review board before collecting. For the paper's sample, the Cornell University Institutional Review Board determined that the study does not constitute human subjects research.
