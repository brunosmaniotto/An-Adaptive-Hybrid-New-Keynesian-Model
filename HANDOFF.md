# Handoff: the rebuilt "An Adaptive-Hybrid New Keynesian Model"

Written 13 December 2026, when the work moved from a shared project to a project of its own.
Everything is on branch `claude/project-thread-qvnx2c`. Nothing has been merged into `main`, and no pull request is open.

## Where things stand

- The rebuilt paper is **draft 14** (52 pages, long on purpose: Bruno wants material to cut at review): `manuscript/rebuild/paper.tex`. PDF copies of drafts 12, 13 and 14 are in `handoff/` (PDFs under `manuscript/` are gitignored). Draft 12 is the one the second referee read. The thesis version, `manuscript/paper.tex`, is untouched, and so are the top-level `README.md` and `REPLICATION.md`, which still describe the thesis version.
- No result is typed into the text. `python code/run_all.py --paper` from an empty `output/` folder followed by `manuscript/rebuild/make_numbers.py` reproduces `numbers.tex` and every table body. The second referee confirmed this independently for draft 12 (1,044 keys). Draft 14 has 2,665 keys; the pipeline was rerun from the start for it on Windows, not from an empty folder and not on a second machine.
- The draft has been through two hostile referee passes. The first (on draft 8) led to a four-stage fix pass that produced draft 12. The second (on draft 12) found **3 fatal, 13 referee-level and 14 polish points**. The numbers and the proof of Proposition 1 hold. Three claims do not.
- When the project moved, nothing from the second report had been applied to the paper. The second fix pass below started from there. **As of draft 14 all three fatal points have a built answer that Bruno chose in discussion. Nothing in the second fix pass is committed: every change since `e406f8b` is in the working tree, waiting for his word.**

## Second fix pass (started 13 December 2026, later the same day)

**Status of the choice.** The brief that opened this pass stated the referee's three fixes as the next step, and wave 1 was built on it. Bruno corrected this the same day: the fixes are the referee's proposals and he had not picked among them. Wave 1 is therefore a worked proposal for F1, not an agreed change. It is uncommitted in the working tree until he decides, and nothing on F2 or F3 is to be changed in the paper before he has seen a plan and chosen. His setup kit for this paper (standing rules, his decisions, a catch-up note, the two publisher PDFs) is on his computer under `Research\Project-Setup\adaptive-hybrid-nk\`. Work goes in waves with a check-in after each.

- **Wave 1 (F1): built as a proposal, draft 13.** The table of the largest shock a rule survives, its figure and its code are gone. In their place: Result 3 (closed form for the second steady states), a new Table 4 and Figure 2, a paragraph in Appendix C, and a new script, `code/simulations/section_4_rebuild/second_resting_point.py`. Things found on the way that the referee's proposal did not have:
  - The second steady states are **unstable** in the baseline (two stable roots where three are needed). They mark an edge and are not places the economy is drawn to. The text says so.
  - The solver finds a path back to the target from misses up to 2 to 16 percent beyond the second steady state and from none further, at reconsideration rates of 0.05, 0.10 and 0.20. This holds in the baseline. **With a rational share of 0.6 it does not**: the solver finds a path back from 2.5 times the distance, because with credibility gone the weak-rule model then has many bounded solutions where the baseline has none. The text reports both and ties them to the two failures in Proposition 1.
  - Hommes and Lustenhouwer (2019, JME) were re-read in the published version. The steady states away from the target are in their **Proposition 2 and Figure 1** (a subcritical pitchfork with two unstable steady states), not Proposition 1 as the second referee report says. The policy reading is in their Section 3.2. Their main text has a memory parameter (equation 8) and **no asynchronous updating**, which matters for the citation the referee asks for on equation (6).
  - Still open from F1: the split of "none or infinitely many" in the statement of Proposition 1 (R1d) is made only in the new paragraph.
  - A PDF of draft 13 is in `handoff/adaptive-hybrid-nk-rebuild-draft-13.pdf`.
- **Loose ends of wave 1, closed the same day at Bruno's request.**
  - *Appendix D (R11).* The trend-rule table no longer uses the solver. Its last two columns are the smallest coefficient on inflation that gives a unique bounded solution with the shares held where the history leaves them (`stability.classify`, the grid of the stability map) and what the baseline coefficient gives there (unique, none, many). The earlier column counted non-converged runs and differed between the Linux container (3.0 after 30 quarters) and Windows (2.5). The new one is a count of roots and does not. `rising_inflation.csv` keeps the simulated returns under `simulated_*` names for the record; the paper does not use them. The sentence on Brazil's unit of real value now rests on the same count (`map_at_start` in `stabilization.csv`): the count turns after one quarter of ranking in a stable unit, the text says the margin is thin and that the calculation assumes most of its answer. The keys `st.orth.*` and `st.reset.trough`, which came from non-converged runs and were unused, are gone. Whether that paragraph returns to the main text is still Bruno's decision.
  - *The margin past the second steady state.* `second_resting_point.py` now writes `second_margin.csv`: the largest miss with a path back at rational shares of 0, 0.2 and 0.35. The margin is there with no rational forecasters of inflation (output expectations are rational for everybody) and widens with them. The sentence in Section 3 that credited rational agents alone is rewritten and its numbers are keys (`srm.*`).
  - *Counts.* The abstract no longer counts its results. The list in the literature section is left for the plan on F2, which is about that passage.
  - *Prose.* The sentences added in wave 1 were checked against `Bruno_writing_style.md` (from the kit): statement-then-colon and semicolon constructions in them were rewritten. The rest of the manuscript was not: draft 12 has about 88 such colons and 44 semicolons, and a pass over the whole text is a separate job that needs Bruno's go.
  - *Hommes and Lustenhouwer.* Pages 52 to 54 were read again in the publisher PDF from the kit. Proposition 2, Figure 1, Proposition 3 and Section 3.2 say what the draft attributes to them. Their Proposition 3 adds that no unstable steady state exists inside the global bounds, and the draft now says the steady states lie between their local and global bounds.
- **F1 decided (13 December 2026, evening).** Bruno keeps the second resting point as built in draft 13: result, table, figure and the full passage in Section 3. His reason: "I would rather have a larger paper we can cut when reviewing." He is comfortable with the paper saying that a weak rule is enough only within a narrow corridor. Trimming this passage is for the review stage, not now.
- **F2, the finding that settled the lead (13 December 2026, evening).** The thesis had "naive" rational agents, who forecast as if everybody were rational, and used them as the warm start for the "sophisticated" ones (its main text said sophisticated throughout, its Appendix C said the baseline was naive). The December rebuild kept only the sophisticated kind and did not say so in the notes; Bruno asked about it. A scratch script (since replaced by `code/simulations/section_4_rebuild/rational_knowledge.py`) ran three kinds in the rebuilt model: naive; rational agents who know the others' rules and the current share but plan as if the share stays put; and the paper's, who also know how the share moves. Baseline, a third rational: peak after the persistent cost-push shock 6.26, 4.52, 4.50; lowest share after the rise in demand 0.15, 0.28, 0.26; output cost of returning after five years at 10 percent 0.27, 1.88, 1.97. So knowing that the others exist matters a great deal, in opposite directions for shocks and for disinflation, and foreseeing the switching hardly matters. The second kind is also the first pass of the solver's own iteration, so it is the natural warm start. The referee's proposed lead (rational agents who foresee the switching) does not survive this; a lead on what rational agents need to know might.
- **F2 decided (13 December 2026, evening).** Bruno agreed to: (1) change the sentences that claim the passage between regimes as the paper's own; (2) the lead below; (3) the naive rational agents mentioned in the main text as a modelling decision and explored in an appendix with the other two versions ("the type of model-making decision that an editor would appreciate"). Lead: the textbook model has no variable that says whether inflation will be easy or hard to control; we add one, the share still forecasting with the target, and keep a rational minority so that the model can be set beside the textbook one shock by shock; earlier models with the same two rules show the movement between anchored expectations and indexation; this one shows which textbook answers survive, which change with the level of credibility, and how much depends on what the rational agents know.
- **F3 decided (13 December 2026, night).** Bruno's reading of the waiting result: a claim is not judged by its worst moment; "wait a year" is a comparison across kinds of shock and levels of credibility, and its sharper form is that a central bank which has just been through an inflation has to act extra fast. A grid run supported it and he said to build F2 and F3 ("The goal is to build as much as possible. We can then pick what is best."). He had not answered item by item on three things that draft 14 does anyway, so they are his to confirm or reverse: results stated by the share on the target with years as illustration; the one-point miss at the onset of 2021 reported as a miss; the sentence proposing faster switching after large misses removed.
- **Wave 2 (F2 and F3): built overnight, draft 14.** What is new, all of it in the pipeline (`python code/run_all.py --paper`):
  - *Solver.* `solve(..., knowledge=)` takes `'switching'` (the paper's model, default, unchanged), `'others'` (rational agents know the rules and the current share and plan with the share frozen, replanning every quarter; this is the first pass of the fixed-point iteration) and `'naive'` (they forecast as in the textbook model, as in the thesis). Linear model only for the naive version.
  - *`code/simulations/section_4_rebuild/rational_knowledge.py`.* The three versions on the shocks of the rational-share table at three rational shares, on the return from 10 percent, and on waiting; the gap between versions; and a check of the closed form for the naive economy against the solver (agrees to 1e-8). Findings: the second and third versions differ by at most 0.04 points of inflation, so foresight of the switching hardly matters. The naive version is a different economy: larger peaks (6.3 against 4.5 after the cost-push shock) and a far cheaper return from high inflation (0.27 against 1.97 percent of a year's output after five years), because a naive agent expects the target as soon as shocks are gone. For naive agents credibility cannot relax the Taylor principle, and Proposition 1 at the current share is the exact determinacy condition of the second version.
  - *`code/simulations/section_4_rebuild/by_credibility.py`.* (A) Waiting a year for cost-push shocks of 0.5 to 4 points and three persistences at shares of 0.92, 0.5 and 0.2, with frozen-share and textbook runs. (B) Cost of return from 10 percent by years and, starting all economies from the same share, by share, at three reconsideration rates: by years the cost differs by a factor of 13 to 20 across rates, by share by less than 1.7. (C) The policy tables at three rates. (D) Waiting on rises in demand. (E) The same cost-push shock arriving 1 to 20 years into the return from five years at 10 percent: three years in, with inflation at 2.5 percent and the share at 0.08, waiting adds two to three times the cost of the shock; the option to wait is back after about seven to ten years.
  - *A finding against the draft-13 wording.* At a reconsideration rate of 0.20, taking inflation somewhat below the target costs less than in the baseline (the best extra tightening among those tried is 6 points against 4 in the baseline and 2 at a rate of 0.05). Eight points lose at every rate. The abstract and Section 5.3 now say "well below the target", and Appendix C reports the table.
  - *`code/empirical/survey_test/evidence.py`, section D.* 2021 to 2023 quarter by quarter on the model's own formula (last quarter's inflation, nothing fitted after 2019, level shifted by the survey's 1992 to 2019 distance): within half a point of the household median in 8 of 12 quarters, root mean squared error 0.74; 1.0 point too low in 2021Q2, 2.0 too high in 2022Q3; with professionals standing in for the rational third 0.66 and a peak error of 1.0; the survey's own last value does better (0.53); the mean of household answers is fitted worse (1.34). The share that would match the survey is 0.27 at the onset and 0.76 at the peak, so no speed of switching fits both. The share on the data: 0.85, 0.71, 0.47 and 0.45 at the ends of 2020, 2021, 2022 and 2024.
  - *Paper.* Abstract, introduction, literature and conclusion carry the agreed lead; the sentences claiming the passage as ours are gone. Section 2.3 states the three versions of the rational agents as a modelling choice. New Section 4.5 and Appendix D compare them. Section 3.2 adds the cost of return by share (Table 3, Figure 2). Section 5.1 is now "Who can afford to wait": the old table, then the grid by shock and credibility (Table 11), size against credibility (Table 12), and waiting after an inflation (Table 13, Figure 5). Section 7 has the quarter-by-quarter table and figure, reports the onset miss, and no longer proposes faster switching after large misses. Appendix C has the policy experiments by reconsideration rate (Table 20).
  - *Reading done for the literature paragraphs, by three agents from primary sources, and how.* Beaudry, Carter and Lahiri: IMF Working Paper 26/97 (May 2026), full main text; the 2022 Bank of Canada and 2023 NBER versions were not read and no journal version was found. Huh and Lansing (2000): FRBSF Working Paper 98-01 (June 1999 draft), full text; journal pages from RePEc only. Bomfim and Rudebusch (2000): FEDS 1998-01, full text; journal pages from RePEc only. Branch and McGough (2010): published article, full text. Hommes, Huang and Wang (2005): CeNDEF working paper 02-08 (March 2004 revision), full text. Diks and van der Weide (2005): Tinbergen DP 2003-103/1, Sections 3.2 and 4. Anufriev, Assenza, Hommes and Massaro (2013): published article, main text. Salle, Yildizoglu and Senegas (2013): GREThA working paper 2012-15, sections; published version abstract only. Massaro (2013): thesis chapter, not the article, so the sentence on his determinacy region should be checked against the journal version. I did not read any of these myself; the draft relies on the agents' reports, and each claim in the literature section about these papers should be checked against the source before submission.
  - *Not done.* No commit. No pass over the prose of the whole manuscript (only sentences written in waves 1 and 2 follow the style file). The referee-level and polish points of the second report other than those touched above. The split of "none or infinitely many" in the statement of Proposition 1. A hostile read of draft 14 in a fresh thread, which Bruno's rule calls for before the next fix pass.
  - *Length.* Draft 14 is 52 pages against 39 for draft 13. The evidence section runs about three pages against the half page of the original brief. Both are for Bruno to cut.


## Read these first

1. `referee/draft-12/referee-report-draft-12.md`: the second referee report.
2. `referee/draft-12/proposed-fixes-draft-12.md`: proposed answers to its three fatal points, with checks already run (`referee/draft-12/checks/`).
3. `handoff/NOTES.md`: decisions taken with Bruno, what each wave and draft did, what was dropped and why, what was read and at what level.

## The three fatal points, in one line each

- **F1.** The table of the largest shock a weak policy rule survives (Table 4) records where the solution algorithm stops converging. The textbook model with a passive rule passes the same test. The abstract's sentence on the Taylor principle as insurance rests on it. Proposed replacement: the second steady states that exist in closed form under any rule that violates the Taylor principle (target plus or minus 0.70 to 0.96 points), crediting Hommes and Lustenhouwer (2019, JME) for the same structure.
- **F2.** The lead ("neither regime is new, the contribution is the passage between them") overclaims against De Grauwe (2011), Brazier et al. (2008) and Hommes and Lustenhouwer. Proposed lead: the rational minority that knows the switching law, plus the policy results that need the share to move.
- **F3.** The paper's own evidence section and sensitivity appendix take away the timing of the passage, on which two headline results rest, and "a credible central bank can wait a year" sits next to a 2021 episode that says otherwise. The referee tested the extension the draft names as the remedy (a rate of reconsideration that rises with the size of the miss) and it makes the fit worse, so the sentence in Section 7 that proposes it should go.

## Open decisions for Bruno

The three fatal points are decided and built (see above). Open:

1. Commit wave 1, the loose ends and wave 2 (one commit or three), and whether to push. Nothing is committed.
2. What to cut from draft 14, which is long on purpose. Candidates: the three new policy tables in Section 5.1 (one could go to the appendix), the evidence section (three pages against the half page first asked for), Table 3 against Figure 2.
3. Confirm or reverse the three items under "F3 decided" that he had not answered one by one.
4. Whether naive rational agents deserve more than Section 4.5 and Appendix D, for instance a column in the main tables.
5. Whether the short paragraph on Brazil's unit of real value goes back into the main text (asked, not answered).
6. A pass over the prose of the whole manuscript against his style file (about 88 statement-then-colon constructions and 44 semicolons from draft 12 remain).

## How to build

```
pip install -r requirements.txt
python code/run_all.py --paper            # about 7 minutes, writes output/
python manuscript/rebuild/make_numbers.py # numbers.tex and table bodies
python manuscript/rebuild/make_figures.py
cd manuscript/rebuild && pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper
```

`manuscript/rebuild/README.md` maps each script to its section. An unknown `\N{key}` stops LaTeX on purpose.

## Rules the paper follows (set by Bruno)

- An applied theory paper in behavioural expectations, starting from inattention. Illustrative, "macro theory, not physics". Never claim the model explains reality: the aim is to improve on the textbook model with a minimal change that isolates one friction.
- One model for inflation that is too high and too low, and for when each happens. No lower-bound analysis.
- The closed-form Taylor principle with credibility stays visible, as an implication and not the spine.
- Keep the title. No multi-armed-bandit label. Extensions welcome but not pushed.
- Target: the best journal that would not desk reject. Both referees name the Journal of Economic Dynamics and Control.
- Prose follows `Bruno_writing_style.md` (top of his Research folder, copy in the kit): no em dashes, no "Moreover", "Furthermore" or "Notably", no statement followed by a colon, no "We find" openers, "percent" spelled out, semicolons rare, direct about problems.

## Known gaps besides the referee report

- Woodford (2003), Proposition C.2: the statement is checked numerically and against a restatement, but the page has not been read off the book.
- Several papers are described from a working paper or an abstract only (list in `handoff/NOTES.md`). Benigno and Eggertsson and Pfäuti are still cited as working papers.
- Unused keys in `numbers.tex` (`costratio`, `ev.*`, `evr.*`, `pc.high/low.*`) and an unused `tab_surveys.tex`.
- The abstract limit of the target journal is not confirmed.

## What is on this branch beyond the code and the paper

| Path | What |
|---|---|
| `referee/draft-12/` | Second referee report, proposed fixes, check scripts and their outputs |
| `referee/draft-8/` | First referee report and its check scripts |
| `handoff/adaptive-hybrid-nk-rebuild-draft-12.pdf` | The draft as built at `ba046dd` |
| `handoff/NOTES.md` | Working notes of the rebuild |
| `handoff/results-snapshot/` | The CSV results of the clean run behind draft 12 (same as `output/` after `--paper`) |
| `handoff/evidence-2021-23/` | Exploratory tests of the survey evidence on 2021 to 2023, with output |
| `handoff/scratch/` | Exploratory scripts from the waves. Not maintained, paths are hard-coded, some predate the current solver |

Not in the repository: the publisher PDFs of Hommes and Lustenhouwer (2019) and Gabaix (2020), which Bruno has, and the PDFs of drafts 1 to 11, which can be rebuilt from the commits listed in the notes.
