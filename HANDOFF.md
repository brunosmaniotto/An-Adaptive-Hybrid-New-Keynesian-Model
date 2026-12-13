# Handoff: the rebuilt "An Adaptive-Hybrid New Keynesian Model"

Written 13 December 2026, when the work moved from a shared project to a project of its own.
Everything is on branch `claude/project-thread-qvnx2c`. Nothing has been merged into `main`, and no pull request is open.

## Where things stand

- The rebuilt paper is **draft 12** (35 pages): `manuscript/rebuild/paper.tex`. A PDF copy is in `handoff/adaptive-hybrid-nk-rebuild-draft-12.pdf` (PDFs under `manuscript/` are gitignored). The thesis version, `manuscript/paper.tex`, is untouched, and so are the top-level `README.md` and `REPLICATION.md`, which still describe the thesis version.
- No result is typed into the text. `python code/run_all.py --paper` from an empty `output/` folder followed by `manuscript/rebuild/make_numbers.py` reproduces `numbers.tex` (1,044 keys) and every table body byte for byte. The second referee confirmed this independently.
- The draft has been through two hostile referee passes. The first (on draft 8) led to a four-stage fix pass that produced draft 12. The second (on draft 12) found **3 fatal, 13 referee-level and 14 polish points**. The numbers and the proof of Proposition 1 hold. Three claims do not.
- **Nothing from the second report has been applied to the paper.** This is where the next project starts.

## Read these first

1. `referee/draft-12/referee-report-draft-12.md`: the second referee report.
2. `referee/draft-12/proposed-fixes-draft-12.md`: proposed answers to its three fatal points, with checks already run (`referee/draft-12/checks/`).
3. `handoff/NOTES.md`: decisions taken with Bruno, what each wave and draft did, what was dropped and why, what was read and at what level.

## The three fatal points, in one line each

- **F1.** The table of the largest shock a weak policy rule survives (Table 4) records where the solution algorithm stops converging. The textbook model with a passive rule passes the same test. The abstract's sentence on the Taylor principle as insurance rests on it. Proposed replacement: the second steady states that exist in closed form under any rule that violates the Taylor principle (target plus or minus 0.70 to 0.96 points), crediting Hommes and Lustenhouwer (2019, JME) for the same structure.
- **F2.** The lead ("neither regime is new, the contribution is the passage between them") overclaims against De Grauwe (2011), Brazier et al. (2008) and Hommes and Lustenhouwer. Proposed lead: the rational minority that knows the switching law, plus the policy results that need the share to move.
- **F3.** The paper's own evidence section and sensitivity appendix take away the timing of the passage, on which two headline results rest, and "a credible central bank can wait a year" sits next to a 2021 episode that says otherwise. The referee tested the extension the draft names as the remedy (a rate of reconsideration that rises with the size of the miss) and it makes the fit worse, so the sentence in Section 7 that proposes it should go.

## Open decisions for Bruno

None of the proposals in `proposed-fixes-draft-12.md` had been chosen when this was written.

1. F1: replace the shock table with the closed-form second steady states (the referee's recommendation; the formula has been checked only by the referee's own script).
2. F2: the new lead.
3. F3: test the model's own object (average expectation, professionals standing in for the rational third) and put 2021 beside "wait a year", or restate Section 5 by level of credibility with fixed-share rows in Table 8. The referee suggests the first with the second as the fallback.
4. Whether the short paragraph on Brazil's unit of real value goes back into the main text (asked, not answered).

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
- Prose: no em dashes, no "Moreover" or "Furthermore", no "We find" openers, direct about problems.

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
