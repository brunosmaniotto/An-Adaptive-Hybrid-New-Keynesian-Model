# Rebuilt manuscript

`paper.tex` is the rebuilt paper. All eight sections and three appendices (solution method, the attention cost, proof of the proposition) are drafted. The thesis version stays untouched in `manuscript/paper.tex`.

No result is typed in the text. `make_numbers.py` writes `numbers.tex` and the table bodies from the files under `output/simulations/` and `output/empirical/survey_test/`, and the text refers to them with `\N{key}`. Open points appear as boxes in the PDF.

Build, from the project root:

    python code/run_all.py
    python manuscript/rebuild/make_numbers.py
    python manuscript/rebuild/make_figures.py
    cd manuscript/rebuild && pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper
