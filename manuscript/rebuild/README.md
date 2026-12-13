# Rebuilt manuscript

`paper.tex` is the rebuilt paper: eight sections and five appendices (solution method, the attention cost, sensitivity, a rule that follows the trend, proof of the proposition). The thesis version stays untouched in `manuscript/paper.tex`.

No result is typed in the text. `make_numbers.py` writes `numbers.tex` and the table bodies (`tab_*.tex`) from the files under `output/simulations/` and `output/empirical/survey_test/`, and the text refers to them with `\N{key}`. An unknown key stops LaTeX. `make_figures.py` draws the three figures from the same files.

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
| `code/simulations/section_4_rebuild/time_away.py` | Tables 2 and 3, Figure 1, appendix on the trend rule |
| `code/simulations/section_4_rebuild/stability_map.py`, `stabilization.py` | Appendix on the trend rule |
| `code/simulations/section_4_rebuild/scar_length.py` | Section 6, longer memory |
| `code/simulations/section_3/episodes.py` | Section 4 (textbook, fixed share, rule switching; rational shares) |
| `code/simulations/section_3/three_model_comparison.py`, `transmission_lags.py`, `phillips_curve.py` | Section 4.3 and 4.6 |
| `code/simulations/section_3/policy.py` | Section 5 and the table on the largest shock a rule survives |
| `code/simulations/section_3/sensitivity.py` | Appendix C |
| `code/empirical/survey_test/evidence.py` | Section 7 (data in `data/raw/survey/`) |

Status of the references (December 2026): the entries cited in the paper were compared with journal or repository listings, or with the reference lists of the published papers read for the rebuild. The standard references carried over from the thesis bibliography (Blanchard and Kahn, Galí and Gertler, Galí's textbook, Mankiw and Reis, Taylor, Woodford) were not looked up again. Benigno and Eggertsson (2023) and Pfäuti (2024) are working papers with no journal version found. Woodford (2003), Proposition C.2, is cited by appendix and not by page; its statement was compared with a published restatement and tested on random cubics, and the page should be read off the book before submission.
