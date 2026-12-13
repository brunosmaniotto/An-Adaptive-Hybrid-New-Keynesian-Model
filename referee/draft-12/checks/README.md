# Checks behind the second referee report (draft 12, commit ba046dd)

Run each script as `python <script>.py <path to a checkout of the repo at ba046dd>` after `pip install -r requirements.txt`
(`prop1_and_steady_states.py` takes no argument). The `.out` files are the outputs of 13 December 2026.

| Script | What it checks | Used in |
|---|---|---|
| `corridor_what_fails.py` | In Table 4, what a failing run looks like; other steady states under weak rules; horizon and starting guess | F1 |
| `homotopy.py` | Whether failing runs have a solution found by continuation in the shock size with heavy damping | F1 |
| `corridor_criterion.py` | The Table 4 criterion applied to the textbook model with passive rules, to frozen shares, and to a rational share of 0.6 | F1 |
| `corridor_paths.py` | Peak, trough, lowest share and quarters below the frontier of Proposition 1 in surviving runs | F1 |
| `corridor_sens.py` | Table 4 under other behavioural parameters, persistence, output response, rational share | F1, R6 |
| `wait_frozen.py` | Table 8 with the share frozen; loss by constant policy coefficient | R2 |
| `prop1_and_steady_states.py` | Proposition 1 against a root count in 200,000 draws; number of stable roots where it fails; non-target steady states | R1, F1 |
| `evidence_share.py` | The paper's learner on U.S. inflation: share on the target by period | R5 |
| `level_threshold.py` | Whether the second steady state is the threshold for a weak rule, at reconsideration rates of 0.05, 0.10 and 0.20 | Proposed fix for F1 |
| `attention_size.py` | Reconsideration rates that rise with the size of the miss, against the household survey in 2021 to 2023 | Proposed fix for F3 |
| `average_expectation.py` | The model's full average expectation (professionals stand in for the rational third) against the same survey | Proposed fix for F3 |
