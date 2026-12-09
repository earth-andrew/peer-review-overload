# Peer-review overload ABM: ODD+D protocol

This protocol follows the ODD+D format (Müller et al. 2013). Part A describes the core model and the grammar of levers in which every reform is compared. Part B describes the five extension modules, each the core plus one stated change. The code is the reference.

## Part A. The core model

Code: `core.py` (writing, judging, scoring) and `strategies.py` (the yearly loop and the lever grammar). Version: core v9, harness v11.

### A.I Overview

**A.I.1 Purpose and patterns.** The model asks whether the strain on peer review comes from how researchers are evaluated (demand) rather than from how much reviewing there is (supply), and compares the reforms proposed in public discussion on equal terms. It is built for theory testing and policy comparison, not prediction. It is not calibrated, and results are reported as signs, ratios and conditions. It is judged against stylised facts (rising papers per researcher under counting, reviewers declining more invitations, flat or falling quality per paper).

**A.I.2 Entities, state variables and scales.** One kind of agent: researchers (n = 1,000). Each has a fixed skill s (lognormal, sd 0.4) and a fixed value of time λ (lognormal, mean 1, sd 0.5), and a practice that can change: k, papers written a year, and u, care, the share of available time put into those papers. A researcher may also be committed: holding k = X and never copying. Papers exist within a year, each with an author, an idea's promise, a true quality q, a seen quality q̂ and an outlet type. Evaluators, outlets and reviewers are not agents but rules, set by the levers in A.III.6. One time step is a year; runs last 300 years, with interventions from year 50. There is no space.

**A.I.3 Process overview and scheduling.** Each year runs five steps in order (`World.run`):

1. At year 50 only, the levers switch on and committed researchers are drawn.
2. **Write.** Each researcher writes up their best k ideas, splitting their time; reviewers judge each paper's quality with noise that rises with last year's overload.
3. **Publish.** Each paper goes to an outlet type; this sets what it earns under the baseline rule and what top-X evaluators see of it.
4. **Score.** Each researcher's standing, a percentile.
5. **Record**, then **learn.** Review load is recorded; some researchers compare themselves with a random colleague and may copy that colleague's practice.

Updating is synchronous within each step.

### A.II Design concepts

**Theoretical and empirical background.** Practices spread by imitation of those who do well (Smaldino & McElreath 2016). Review is a commons: each paper draws on reviewers' time. The evaluation frameworks are real ones (pure counting, approved-outlet lists, the Norwegian model, ERA tiers, REF weights, cash per paper, best-X rules).

**Individual decision making.** Researchers do not optimise. They hold a practice and change it only by copying, and the rule is the same under every framework and intervention: a learner compares a colleague's standing and free time with their own, valuing free time at their own λ. Only what standing measures changes between frameworks.

**Learning.** Imitation with copy noise. No memory.

**Sensing.** Learners see one colleague's standing and free time, and their own. Authors judge their own papers with the same noise as reviewers, which decides where they send papers they think weak.

**Prediction.** None.

**Interaction.** Indirect, through three shared things: review load (everyone's papers take everyone's reviewing time, and overload makes reviews noisier), rank (standing is a percentile) and room in outlets.

**Collectives.** None as agents; outlets and evaluators are rules.

**Heterogeneity.** Skill, value of time, practice, and each year's ideas.

**Stochasticity.** Ideas' promise, luck, review noise, who learns, whom they meet, whether they copy, copy noise, routing of papers, and who is committed.

**Observation.** Each year: papers per researcher, review load, free time, knowledge (Σ q^1.5 per researcher), and the standing of committed researchers relative to the mean. Reported as the mean over years 250–299 across ten seeds, and the trend over the last 100 years.

### A.III Details

**Implementation.** Python 3, NumPy and pandas. The code is the reference.

**Initialisation.** Skill and λ are drawn; k is lognormal around 2 (sd 0.3, at least 1); u = 1, so everyone starts with all their available time in papers. Band cutoffs are set from year-0 seen quality and then held fixed.

**Input data.** None. The Bluesky study (`social/`) chooses which strategies to compare; it does not feed the model.

**A.III.1 Time.** A researcher writing n papers (n = ⌊k⌋, plus one with probability k − ⌊k⌋, at most 20) has time per paper t and free time f:

```latex
t = \max\left(\frac{u\,(1 - c\,n - h\,R)}{n},\ 0.01\right), \qquad f = (1-u)(1 - c\,n - h\,R)
```

with overhead per paper c = 0.05 (times the paper-cost lever), time per review h = 0.01, and R = r × mean papers, an equal share of the reviews actually needed.

**A.III.2 Quality.** Each year a researcher has 20 ideas, of lognormal promise i (sd 0.5), and writes up the best n. A paper's quality and its quality as seen are

```latex
q = s\, i\, t^{\alpha}\, \varepsilon, \qquad \hat q = q\,\eta, \qquad \ln\varepsilon \sim N(0, 0.5^2),\ \ln\eta \sim N(0, \sigma_J^2)
```

with α = 0.5 and review noise σ\_J = 0.3 × (1 + o × max(L\_last − 1, 0)), where o = 1 is how much overload adds to noise.

**A.III.3 Review load.** L = r × mean papers / w, with r = 2 reviews a paper and w = 8 reviews a researcher will do a year (times the capacity lever). L = 1 is what reviewers are willing to do.

**A.III.4 Scoring.** Every framework is a setting of one function: a researcher's score is the sum (or mean) over their best m papers of the points each earns for the band its seen quality falls in, or of its seen quality itself. Two dimensions: how many papers count (m: all, or the best few) and what a weak paper earns (bands). The 12 frameworks are in `core.FRAMEWORKS`. The comparison uses two baselines, pure counting (every paper, one point each) and ERA-style tiers, and top-X (the best X = 2 papers, by seen quality). Standing is the score's percentile.

**A.III.5 Learning.** Each year 20% of researchers (not committed) each meet a random colleague and copy their practice with probability equal to the gain, clipped to \[0, 1\]:

```latex
\text{gain} = (S_{\text{peer}} - S_{\text{self}}) + \lambda_{\text{self}}\,(f_{\text{peer}} - f_{\text{self}})
```

A copy takes the colleague's k and u, each times lognormal noise (sd 0.05), with k kept in \[1, 1/c\] and u in \[0.05, 1\].

**A.III.6 The lever grammar.** Every strategy in the discussion is a setting of nine levers, each held by one of four actors:

- **Evaluators:** `topx_share`, the share of evaluator positions that use top-X; `sorting`, from 0 (researchers meet evaluators at random) to 1 (the most prolific fill the counting positions); `reading`, how much evaluators discount a published paper whose reviews show it weak.
- **Outlets:** `gated`, the share of outlets that reject papers seen as weak (0.5 at baseline); `revealing`, the share that publish their reviews; `entry`, how far outlets that take any paper can grow (∞: free entry; 1: no growth; 2: can double).
- **Reviewers:** `capacity`, a multiplier on reviews offered.
- **Researchers:** `paper_cost`, a multiplier on the time a paper takes; `committed`, the share who hold k = X and never copy.

A paper is weak if its seen quality falls below the year-0 cut for the top 20%. Authors steer papers they think weak to the least exposed outlet type with room. A weak paper that is rejected earns nothing; one published where reviews are open earns (1 − reading) of its value. With top-X evaluators present, a researcher's weight on them is w = (1 − sorting) × topx\_share + sorting × \[not in a counting position\], and standing is (1 − w) × counting percentile + w × top-X percentile. Outside the grammar: submission fees (money) and faster deadlines (time in review); E3 brings faster deadlines and AI-assisted review in as capacity with a noise cost.

## Part B. Extension modules

Each module is a subclass of `strategies.World` in `extensions/`. It adds the state variables and parameters listed and overrides only the steps named; everything else is Part A. Each runs with Part A's baseline (pure counting), horizon, seeds and measures, under counting and under top-X (`python -m extensions.run`; results in `results/ext_*.csv`). What each can and cannot claim is set out PAVE-style in the framing doc's appendix.

### B.1 Co-author credit (`credit.py`)

**Adds.** State: joins, co-authorships taken on others' papers a year (a practice, lognormal around 1 at start, copied with k and u). Parameters: `credit` ∈ {full, fractional, lead}; `join_cost` ∈ {0.005, 0.02} of a year per join.

**Overrides.** Write: joins × join\_cost is taken from available time before papers; each researcher joins about `joins` papers drawn at random (not their own). Score: a paper's value goes in full to every author (full), as 1 / authors to each (fractional), or to the lead only (lead), under both counting and top-X. Learn: joins are copied. Review load per paper is unchanged.

**Observes.** Authors per paper; joins per researcher.

### B.2 Multi-year windows (`window.py`)

**Adds.** Parameters: `window` ∈ {1, 3, 5, 7} years; `per_year` ∈ {0.6, 1, 2}, so top-X counts the best round(per\_year × window) papers. State: the last `window` years of papers.

**Overrides.** Score only: counting evaluators score every paper in the window; top-X evaluators the best in it.

### B.3 Capacity bought with care (`review.py`)

**Adds.** Parameter: `noise_cost` ∈ {0, 0.25, 0.5, 1}.

**Overrides.** Review noise only: σ\_J × (1 + noise\_cost × (capacity − 1)). Swept at capacity ×1.5, ×2, ×3, under pure counting and ERA-style tiers.

### B.4 Grants (`grants.py`)

**Adds.** A second evaluator, funders. State: applications a year (a practice, copied with k and u). Parameters: `grant_cost` ∈ {0.02, 0.1} of a year per proposal; `awards` = 0.2 per researcher a year, a fixed budget; `cap` ∈ {none, 1} proposals per researcher a year, from year 50; `grant_weight` ∈ {0.25, 0.5, 0.8}.

**Overrides.** Write: proposal time is taken before papers; a proposal's seen quality is s × luck × review noise (as a paper, with no care term), and the fixed number of awards goes to the best. Score: standing = (1 − grant\_weight) × paper standing + grant\_weight × percentile of awards won. Record: applications, success rate, grant review load (r × mean applications / w). Learn: applications are copied.

### B.5 Careers: exit and hiring (`careers.py`)

**Adds.** Parameters: `turnover` = 0.05 a year; `selection` ∈ {0.25, 0.5, 1}; `copying` on or off.

**Overrides.** Learn only. Each year Binomial(n, turnover) researchers leave, ranked by risk = selection × (1 − standing) + (1 − selection) × U(0, 1); committed researchers stay. Each is replaced by a newcomer with fresh skill and λ, who takes the practice (k, u, with copy noise) of a mentor drawn in proportion to standing. With copying on, Part A's learning runs first.

