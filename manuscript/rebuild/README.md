# Rebuilt manuscript

`paper.tex` is the rebuilt paper: eight sections and six appendices (solution method, the attention cost, sensitivity, what the rational agents know, a rule that follows the trend, proof of the proposition). The thesis version stays untouched in `manuscript/paper.tex`.

No result is typed in the text. `numbers.tex` holds only the keys that `paper.tex` uses, and `numbers_all.csv` lists every key computed, with a flag for use. A key that the text uses and the script does not define stops `make_numbers.py`. `make_numbers.py` writes `numbers.tex` and the table bodies (`tab_*.tex`) from the files under `output/simulations/` and `output/empirical/survey_test/`, and the text refers to them with `\N{key}`. An unknown key stops LaTeX. `make_figures.py` draws the seven figures from the same files.

Build, from the project root (about ten minutes):

    pip install -r requirements.txt
    python code/run_all.py --paper
    python manuscript/rebuild/make_numbers.py
    python manuscript/rebuild/make_figures.py
    cd manuscript/rebuild && pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper

`python code/run_all.py` without the flag also runs the exhibits of the thesis version.

What runs for the paper:

| Script | Used in |
|---|---|
| `code/simulations/section_4_rebuild/analytics_check.py` | Section 3 closed forms; checks of the solver (textbook closed form, order of the share's response near the steady state, starting guess); Proposition 1 against a root count |
| `code/simulations/section_4_rebuild/second_resting_point.py` | Section 3.4: the second steady states under a rule that violates the Taylor principle (closed form, local type, largest miss with a path back), Figure 2, and their sensitivity in Appendix C |
| `code/simulations/section_4_rebuild/time_away.py` | Tables 2 and 4, Figure 1, appendix on the trend rule |
| `code/simulations/section_4_rebuild/knowledge_policy.py` | Every experiment of Section 5 with and without foresight of the switching by the rational agents (last table of Appendix D, and the checks in `make_numbers.py` that each ordering of Section 5 holds in both versions). |
| `code/simulations/section_4_rebuild/structural.py` | One parameter of the textbook block changed at a time (rational share, slope, elasticity, the two policy coefficients): last table of Appendix C |
| `code/simulations/section_4_rebuild/repeated_shocks.py` | Section 4.8: an innovation in every quarter, by kind and size of shock (20 runs of 1,000 quarters a row, with the share frozen on the same shocks, the two other versions of the rational agents, and no attention cost); Table 10 and Figure 5. Uses several cores. |
| `code/simulations/section_4_rebuild/other_paths.py` | Is the path back to the target the only one? The conditions of all quarters stacked and solved by Newton's method from many starting paths, near the second steady states (Section 3.5, Appendix A). Every path found is checked against the solver. |
| `code/simulations/section_4_rebuild/by_credibility.py` | Results by the level of credibility: cost of the return by years and by share at three reconsideration rates (Table 3, Figure 2); waiting a year by shock and credibility, and after an inflation (Section 5.1, Tables 12 to 15, Figure 6, with the weight on output at which each ranking turns); the policy experiments by reconsideration rate, window and attention cost (Appendix C); the next shock by its date of arrival (Section 5.2) |
| `code/simulations/section_4_rebuild/rational_knowledge.py` | Three versions of the rational agents (naive, know the others, know the switching): Section 4.5 and Appendix D |
| `code/simulations/section_4_rebuild/output_switching.py` with `code/models/both_switch.py` | Appendix C: the version in which the boundedly rational agents use their rule for output as well. A separate module, checked against the solver with the change switched off. Also the check that a path of output gives the same inflation and share in both versions, and the smallest rise in demand that halves the share |
| `code/simulations/section_4_rebuild/stability_map.py`, `stabilization.py` | Appendix on the trend rule |
| `code/simulations/section_4_rebuild/scar_length.py` | Section 6, longer memory |
| `code/simulations/section_3/episodes.py` | Section 4 (textbook, fixed share, rule switching; rational shares) |
| `code/simulations/section_3/three_model_comparison.py`, `transmission_lags.py`, `phillips_curve.py` | Section 4.3 and 4.6 |
| `code/simulations/section_3/policy.py` | Section 5 |
| `code/simulations/section_3/sensitivity.py` | Appendix C |
| `code/empirical/survey_test/evidence.py` | Section 7, including 2021 to 2023 quarter by quarter (Table 21, Figure 7) and the same comparison with a constant share; data in `data/raw/survey/` |

The solver (`code/models/solver.py`) takes `knowledge='switching'` (default, the paper's model), `'others'` or `'naive'` for what the rational agents know.

Status of the references (December 2026): the eight entries added for draft 14 (Bomfim and Rudebusch, Huh and Lansing, Beaudry, Carter and Lahiri, Branch and McGough 2010, Hommes, Huang and Wang, Diks and van der Weide, Anufriev et al., Salle et al.) were read in working-paper or published versions by research agents and their journal details taken from repository listings; `HANDOFF.md` says which version of each. For the earlier entries: the entries cited in the paper were compared with journal or repository listings, or with the reference lists of the published papers read for the rebuild. The standard references carried over from the thesis bibliography (Blanchard and Kahn, Galí and Gertler, Galí's textbook, Mankiw and Reis, Taylor, Woodford) were not looked up again. Benigno and Eggertsson (2023) and Pfäuti (2024) are working papers with no journal version found. Woodford (2003), Proposition C.2, is cited by appendix and not by page; its statement was compared with a published restatement and tested on random cubics, and the page should be read off the book before submission.
