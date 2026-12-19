# Third referee report: "An Adaptive-Hybrid New Keynesian Model", draft 15

Written as a referee for the Journal of Economic Dynamics and Control. Paper read: `manuscript/rebuild/paper.tex` (all of it, before the earlier report and the handoff) and `handoff/adaptive-hybrid-nk-rebuild-draft-15.pdf` (54 pages). Check scripts are in `referee/draft-15/checks/`. Each finding names the script behind it. Nothing outside `referee/draft-15/` was changed.

## Verdict in one paragraph

The mathematics is right and the solver is right. Proposition 1, its proof, the closed form of Result 3 and the closed form for the naive economy all survive an independent check, and the paths behind the tables are equilibria of the model as I coded it myself, to 1e-11 points. The three fatal points of the earlier report are closed or half closed. One new table is wrong. Table 13 and Figure 5 ("Waiting on a cost-push shock after an inflation") do not compute the experiment that the text describes: the year without a response to inflation is known to the rational agents from the first quarter of the disinflation, years before the shock. With the wait decided when the shock arrives, "2.8 times its cost" becomes 0.9 times and "2.1 times" becomes 0.9 times. The ordering survives. That is the one fatal point, and it is cheap to repair. Past it, the paper is a correct and candid illustration whose contribution beyond Hommes and Lustenhouwer (2019) is small: a closed form for the second steady states, a set of policy comparisons of which the first holds with the share frozen, and a careful account of what the rational agents must know. Several sentences in the abstract and introduction are stronger than the body (the weight on output, the date of the next shock, the slope of the Phillips curve). The magnitudes move by a factor of five across parameters that the sensitivity appendix does not vary. The evidence section finds against the switching rule, and a constant share fits 2021 to 2023 better than the rule does. My judgement is that the journal would send the paper out and that the first round ends in a major revision or a rejection, depending on whether the referee comes from the heterogeneous-expectations literature. As it stands, with Table 13 wrong, it does not survive.

## What was checked, and what holds

### How the sources were read

- The manuscript: the LaTeX source in full, with `numbers.tex` and the table bodies beside it. The assertions in `make_numbers.py` were read with their context.
- Code read in full: `code/models/solver.py`, `code/models/both_switch.py`, `second_resting_point.py`, `time_away.py`, `by_credibility.py`, `output_switching.py`, `section_3/policy.py`. Read in part: `rational_knowledge.py`, `evidence.py`. Not read: `stability.py`, `analytics_check.py`.
- Hommes and Lustenhouwer (2019): the local PDF, published version (Journal of Monetary Economics 107, 48 to 62), main text read in full by text extraction. The online appendix was not read.
- Gabaix (2020): the local PDF, published version (American Economic Review). I read Propositions 3 and 12 and the footnotes around them, not the whole paper.
- Goy, Hommes and Mavromatis: the working paper (De Nederlandsche Bank Working Paper 614, December 2018), abstract, introduction and the section on beliefs (their equations 5 to 7). Not the published version (Journal of Economic Behavior and Organization, 2022).
- Agliari, Massaro, Pecora and Spelta (2017), Erceg, Lindé and Trabandt (2024), Dupraz and Marx (2023), Bandera and others (2023): abstracts or summary pages only, through a web search. The full texts were not opened.
- Brazier and others (2008), De Grauwe (2011), Branch and McGough (2009, 2010), Gibbs and Kulish (2017), Bomfim and Rudebusch (2000), Huh and Lansing (2000), Beaudry, Carter and Lahiri (2026), Anufriev and others (2013), Salle and others (2013), Massaro (2013): not read in this pass. What I say about them is from memory. The paper's descriptions of these ten are unverified by me.
- The journal's guide for authors: the page returned an error (HTTP 403). The limit on the abstract is unverified.

### What holds

1. **Proposition 1 and its proof.** `c03_prop1.py`. The cubic, identity (A.3), the difference S minus R and the value of R at the boundary are verified symbolically. My own count of unstable roots agrees with the proposition in 59,999 of 59,999 random draws of all parameters, the corners (rational share 0 and 1, share on the target 0 and 1, no response to inflation) included. One draw was too close to the frontier to classify. The numbers in the text are confirmed: the threshold 0.237, the frontier 0.948, 0.548, 0.148 at shares 0, 0.1, 0.2, the condition 0.399 with no response to output, and the split between "none" (share under 0.025) and "many" under a rule with no response to inflation.
2. **Result 3.** The closed form gives 0.70 points with no response to inflation, a share of 0.237 and an output gap of 1.2 percent. Checked by hand and in `c02_edge_newton.py`, where the steady state is a zero of my residuals.
3. **The naive closed form (equation 12).** Derived by hand from the two equations with the rational agents expecting the target and a zero gap. The roots 0.64, 0.66 and the bound 0.99 follow.
4. **The solver.** `c01_solver_vs_referee.py`, `ref_model.py`. I wrote the stacked perfect-foresight system from the equations in the paper and solved it by Newton's method with a numerical Jacobian. The authors' paths for the return from 10 percent after 1, 5 and 10 years leave residuals of 1.5e-15, 2.5e-13 and 3.3e-12 points in my system. Newton from five starting guesses returns the same paths (back in 3, 12, 19 quarters; output lost 0.092, 1.971, 4.721).
5. **Uniqueness in the experiments behind Section 5.** `c05_multiplicity.py`. Newton from 42 perturbed starting paths each, for waiting a year at shares 0.2 and 0.92 (three persistences), waiting after an inflation, disinflations with 0, 5 and 8 extra points, and the rise in demand. Every start converges to one path, the authors'. The policy numbers do not depend on a selection.
6. **The edge of Table 5.** `c02_edge_newton.py`. With no response to inflation, Newton finds no path back to the target from misses of 1.15 to 8 times the distance of the second steady state, from seven starting guesses, at horizons of 160 and 300 quarters. The paper's edge of 0.79 points (1.13 times) is where solutions stop. The earlier objection, that failure of the iteration was read as non-existence, is answered for this rule.
7. **Terminal condition and extremes.** `c08_extremes.py`. Horizons of 80, 160, 320 and 640 quarters give the same numbers to four decimals. At a rational share of one the solver matches the textbook closed form to 1e-14. At a rational share of zero it converges. All 64 runs on a grid of larger shocks (up to 16 points, persistence up to 0.95, starting shares down to 0.05) converge.
8. **Result 2.** The timing "up to two quarters later" is right by hand.
9. **The description of Hommes and Lustenhouwer (2019).** Their Proposition 2 gives the local bounds and the subcritical pitchfork with two unstable non-fundamental steady states, Figure 1 shows it, Proposition 3 gives global stability inside the determinacy region, and Section 3.2 draws the lesson for policy. The paper's account matches.
10. **The three versions of what the rational agents know**, at the baseline. `c06_knowledge.py`. See R6 for the range.

### Claims of the abstract and introduction, and what the body does to them

| Claim | Body |
|---|---|
| Credibility is lost with time away, on either side, and returns after inflation does | Supported (Result 2, Table 2). Result 2 is the fixed rate of reconsideration restated. |
| "22 times as much output after five years as after one" | The number is right at the baseline. It is 6.7 to 37 across parameters (R7). |
| Cost depends on the share far more than on the years | Supported (Table 3). |
| Unique outcome near the target whatever the response to inflation | Supported at this slope of the Phillips curve. Fails with a slope of 0.3 (R8). |
| Second unstable steady state, "beyond which the baseline has no path back" | Supported (`c02`). Between the steady state and the edge there are two paths back (R5). |
| A credible bank can wait a year on a cost-push shock of any size tried | Supported at both weights. |
| A bank after an inflation "has to act at once" | True with a weight of 0.25 on output. With a weight of 4 it gains from waiting on a persistent shock, and Section 5.1 says so. The abstract does not (R2). Table 13 is wrong (F1). |
| A sharp tightening buys credibility back years sooner | Supported. "Lower loss under either weight" holds at the date quoted and not at later ones (R3). |
| Results need rational agents who know how the others forecast; foresight of switching matters little | Supported at the baseline. The gap is larger than the number quoted (R6). |
| Share falls from 0.92 to 0.26 "while inflation hardly moves" | Needs rational output forecasts and the baseline parameters (R9). Appendix C says so. The introduction does not. |
| "Three lessons for policy that need the state" | The first holds with the share frozen, by the paper's own table (R4). |

## Fatal points

### F1. Table 13 and Figure 5 do not compute the experiment in the text

**Claim.** Section 5.1, "After an inflation": a cost-push shock of two points arrives some years into the return from 10 percent, "and the bank either follows its rule or leaves inflation out of it for a year". Table 13 reports what waiting adds as a percentage of the cost of the shock: +268, +245, +275 for a shock gone next quarter in years 1 to 3, and +171, +160, +210 with persistence one half. The text: three years in, waiting "adds 2.8 times its cost", and with persistence one half "2.1 times that". The note to the table gives inflation and the share "in the quarter before the shock".

**What I did.** Read `by_credibility.py`, section E, and `solver.py`. Then `c07_wait_after_anticipation.py`: I rebuilt the experiment with the wait decided when the shock arrives. The economy follows the baseline path to the quarter before the shock. The shock and the four quarters without a response to inflation then become known together. The run in which the rule is followed is the authors' own, and mine matches it to 1e-9.

**What I found.** In the authors' "wait" run the suspension is passed to the solver as `phi_pi_path` from the start of the simulation. The solver hands the whole path to the plan made in quarter 1. The rational agents therefore know, from the first quarter of the disinflation, that the bank will stop responding to inflation for a year at a date one to twenty years ahead. Only the shock is a surprise. The two runs differ before the shock arrives:

| Shock in year | Inflation the quarter before, rule | Inflation the quarter before, authors' wait run |
|---|---|---|
| 1 | 5.27 | 6.63 |
| 2 | 3.23 | 4.20 |
| 3 | 2.53 | 3.15 |

In year 3 the share on the target is 0.08 in the first run and 0.04 in the second. Table 13 prints the state of the first run as the state "when the shock arrives". The wait run does not start from it. What the table calls the cost of waiting includes the cost of a suspension announced years ahead. Waiting as a percentage of the cost of the shock, weight 0.25:

| Year | Gone next quarter: paper, corrected | Persistence 0.5: paper, corrected | Persistence 0.85: paper, corrected |
|---|---|---|---|
| 1 | +268, +111 | +171, +99 | +68, +48 |
| 2 | +245, +102 | +160, +101 | +62, +47 |
| 3 | +275, +89 | +210, +92 | +96, +42 |
| 4 | +25, +19 | +47, +40 | +22, +16 |
| 5 and later | same to 0.1 point | same to 0.1 point | same to 0.1 point |

So "2.8 times its cost" is 0.9 times, and "2.1 times" is 0.9 times. The qualitative result stands: waiting costs about as much as the shock itself for the first three years and little once the share is back. With a weight of 4 on output and the wait as a surprise, the first three years give +92, +73, +63 (gone next quarter), +51, +45, +37 (persistence 0.5) and +1, +3, minus 1 (persistence 0.85), and waiting lowers the loss from year 4 or 5 on (`c07_wait_after_anticipation_w4.out`).

The other waiting experiments (Tables 10, 11, 12 and the waiting rows of Appendix D) start the wait in the quarter of the shock, at the start of the simulation, so they do not have this problem. I checked this in `by_credibility.py` and `rational_knowledge.py`.

**Why fatal.** The table is new in draft 15, it carries the sentence "Room to wait is the last thing that a disinflation returns", and its three largest numbers are two to three times too large for the experiment described. A referee who reruns the code finds it.

**Repair (proposal).** Solve the baseline to the quarter before the shock, then restart the plan with the shock and the suspension together, as `c07` does. Regenerate Table 13, Figure 5 and the four numbers in the text. Add an assertion in `make_numbers.py` that the two runs are identical before the shock. Add the weight of 4 as a second panel.

I looked for a second fatal point in the mathematics, the solver, the uniqueness of the paths, the terminal condition and the other tables of Sections 3 to 5. I did not find one.

## Referee-level points

**R1. What is new.** Checked against the primary source for Hommes and Lustenhouwer (2019). They have the same two rules, switching on squared errors, a share called credibility, the local and global conditions on the rule, the unstable steady states above the local bound, the reading for policy, and stochastic simulations in which credibility is lost and regained. Draft 15 says this, and the abstract no longer claims the passage between regimes. What is left as new: (a) a rational minority, which turns the conditions into Proposition 1 with the term B; (b) the closed form for the location of the second steady states, which their main text does not give; (c) asynchronous updating, which gives "time away" in place of their memory parameter; (d) the policy comparisons of Section 5; (e) the three versions of the rational agents' knowledge. Item (a) has the precedents the paper names. In item (d) the waiting result holds with the share frozen (R4). Item (e) is the most original part of the paper and sits in Section 4.5 and an appendix. A related paper is missing: Goy, Hommes and Mavromatis have "credibility believers" against adaptive learners with an endogenous share that they call credibility, in a New Keynesian model, and study what announced policy paths do (read: working paper version, their Section 2). It bears on Section 5, where announced paths are believed in full by the rational agents. Candidates I list from memory or from abstracts only, unverified: Agliari, Massaro, Pecora and Spelta (2017) on an announced target with heterogeneous beliefs and inattention; Gaspar, Smets and Vestin (2006) and Molnár and Santoro (2014) on stronger responses to cost-push shocks under learning; Orphanides and Williams (2005); Erceg, Lindé and Trabandt (2024) and Dupraz and Marx (2023) on when to look through supply shocks; King and Lu (2022) on reputation in the Volcker period. *Repair (proposal):* lead with (b) and (e), cite Goy and others, and read the candidates before deciding which to cite.

**R2. "Has to act at once" depends on the weight on output, and the abstract does not say so.** `c04_weights.py`. Section 5.1 reports for Table 10 that with a weight of 4 "waiting a year lowers the loss in every row for the persistent shock". On the full grid of Table 11 with a weight of 4, a bank with a share of 0.2 changes its loss by waiting by +13 to +33 percent (gone next quarter), +6 to +20 (persistence 0.5) and minus 23 to minus 12 (persistence 0.85). The ordering by credibility holds under both weights in every row. Table 12 has no column for the weight of 4. With it, the low-credibility bank gains from waiting on the persistent shock at every size (minus 4.9, minus 49.9, minus 200, minus 800 units for 0.5 to 4 points), and the credible bank gains more (minus 359 on 4 points). The sentence "waiting costs it more even on a much smaller shock" survives as an ordering under both weights. "Has to act at once" does not survive for persistent shocks. The body says that rankings that change with the weight "are reported as such". For Tables 12, 13 and 15 they are not. *Repair (proposal):* add the columns, and write the abstract's sentence as an ordering.

**R3. "The lower loss under either weight" is true at the date quoted and false at four of the seven cases I computed.** `c04_weights.py`, `c04_next_shock_totals.csv`. Total loss of the disinflation and the next shock, baseline rule against the large response for two years. With 0.25 the large response wins at every date and with no shock at all (101 against 182). With 4 it wins when the shock comes in year 2 (3,893 against 3,903), year 3 (2,383 against 3,705) and year 5 (982 against 2,195). It loses with no shock (605 against 296) and with a shock in year 8 (866 against 609), year 10 (849 against 557) and year 15 (839 against 531). The earlier report asked for other dates. Table 15 now shows them with the weight of 0.25 only, and the sentence quotes the five-year date. *Repair (proposal):* give Table 15 both weights and say when the purchase pays.

**R4. The waiting result is a property of a fixed share, and no option is valued.** Not a new computation: the paper's Table 11 shows it. With the share frozen the change in loss is +4, +13, +43 (gone next quarter), +7, +23, +58 (persistence 0.5) and minus 3, +10, +29 (persistence 0.85) at shares 0.92, 0.5 and 0.2. The text says the ordering "does not come from agents switching during the year of waiting". Section 5.1 is then comparative statics in the backward-looking weight of a hybrid Phillips curve, and the introduction's "three lessons for policy that need the state" should be two. Two smaller things. (a) "It hardly depends on the size at a given share": at a share of 0.2 the table gives +26 to +44 and +18 to +41 across sizes. No assertion in `make_numbers.py` backs the sentence. (b) The introduction says the credible bank can wait "to learn what kind of shock it faces". Nothing is learned in the experiment. Two deterministic paths are compared, and the rational agents know the persistence that the bank is said not to know. This was R8 of the earlier report and it is open.

**R5. Between the second steady state and the edge there are two paths back to the target, and the edge is where they merge.** `c02_edge_newton.py`, rule with no response to inflation, baseline otherwise, horizons 160 and 300. From a miss of 0.9 times the distance of the second steady state Newton finds one path. From 1.00, 1.05 and 1.10 times it finds two. One is fast (back within half a point in 1, 2, 3 quarters; cumulative output gap +0.11, +0.17, +0.29). One is slow (back in 21, 13, 9 quarters; cumulative output gap +5.01, +2.67, +1.51; the share falls to about 0.105 on the way). From 1.15 times on it finds none. The paper says that staying at the steady state is one outcome there "and not the only one", and Appendix A says convergence is no evidence of uniqueness. It does not say that the return itself is not unique in that window, and the check it reports (the iteration from three starting shares) cannot find the second path. I ran this for one rule, one rate of reconsideration and one rational share. *Repair (proposal):* state it in Section 3.5 and Appendix A, and call the edge a fold.

**R6. "At most 0.04 points" is the gap in Section 4, not in Section 5.** `c06_knowledge.py`. Between rational agents who foresee the switching and rational agents who do not, the largest gap in inflation is 0.02 to 0.06 points in the disinflations by policy, about 0.2 points with 4 to 8 points of extra tightening, 0.30 points for a year of waiting at a share of 0.2 on the persistent shock, and 0.63 points for two years of waiting (loss 703 against 768). The percentages of the waiting table stay close (+42 against +44, +52 against +49, +20 against +18). The gap grows with the rational share: on a persistent cost-push shock of 4 points it is 0.08 points at 0.35, 0.42 at 0.6 (loss 345 against 401) and 0.99 at 0.8 (loss 576 against 697). Rankings do not change in any case I ran. "Matters little" is fair at the baseline. Give the range.

**R7. The magnitudes move with structural parameters that Appendix C does not vary.** `c08_extremes.py`. Appendix C varies the behavioural parameters. I varied the others one at a time.

| Variant | Cost after 5 years over cost after 1 | Output lost per point after 5 years | Lowest share after the rise in demand |
|---|---|---|---|
| Baseline | 22 | 0.25 | 0.26 |
| Rational share 0 | 37 | 0.79 | 0.71 |
| Rational share 0.6 | 6.7 | 0.04 | 0.14 |
| Slope of the Phillips curve 0.05 | 16 | 0.17 | 0.09 |
| Slope 0.3 | 7.4 | 0.05 | 0.06 |
| Elasticity as in Woodford (1/0.157) | 11 | 0.38 | 0.10 |
| Elasticity 0.5 | 29 | 0.18 | 0.67 |
| Response to inflation 1.1 | 34 | 0.07 | 0.11 |
| Response to inflation 3 | 12 | 0.50 | 0.60 |
| Response to output 0 | 23 | 0.30 | 0.08 |
| Response to output 0.5 | 19 | 0.15 | 0.89 |
| One in twenty reconsider | 9.0 | 0.05 | 0.63 |

The abstract quotes "22 times". The introduction says that how much credibility a shock costs "moves a great deal" and that statements about it are qualitative. A number in the abstract is not a qualitative statement. The calibration also takes the slope of 0.024 from Hommes and Lustenhouwer, who pair it with Woodford's elasticity (0.157 as the inverse, read in their paper), and pairs it here with an elasticity of one. With their pair the ratio is 11 and the cost after one year triples. *Repair (proposal):* add these rows to Table 20, and replace "22 times" in the abstract by the direction.

**R8. "Any response to inflation, including none" needs the flat curve.** `c03_prop1.py`, last block. The share above which a rule with no response to inflation is determinate is 0.24 at a slope of 0.024, 0.43 at 0.05, 0.77 at 0.1275, 0.89 at 0.172 and 1.08 at 0.3. At a slope of 0.3 the statement fails at the resting share. The introduction ties the statement to "the response to output of our calibration". It should name the slope as well, since the condition divides the response to output by it.

**R9. The showcase of the introduction rests on rational output forecasts.** The introduction: the share falls from 0.92 to 0.26 "while inflation hardly moves", so that the next shock meets an unprotected economy. Table 22 in Appendix C (the paper's own, not recomputed by me) shows that when output forecasts switch too, the same shock leaves the share at 0.90 and a shock of 18 points is needed in place of 8. In `c08` the lowest share after the same shock ranges from 0.004 to 0.89 across the variants, and the shock takes the output gap to 7.3 percent at its peak. The appendix is candid. The introduction presents the result without the condition.

**R10. The costs of disinflation are low, and one reason given points the wrong way.** The paper reports 0.25 percent of a year's output per point after five years and a ceiling of 0.72, against Ball's 1.4 to 1.8, and says the model "was not built to match these figures" because the curve is flat, wages are not rigid and a third of the agents are rational. In `c08` a steeper curve lowers the ratio further (0.17 at a slope of 0.05, 0.10 at 0.1275, 0.05 at 0.3). The flat curve is why the ratio is as high as 0.25. The rational third is the reason that works (0.79 with none). The textbook comparator in Table 2 is zero by construction, which the paper notes.

**R11. In 2021 to 2023 a constant share does better than the rule.** `c09_evidence.py`, on the paper's data files, with my own code for the learner. I reproduce the paper's numbers: root mean squared error 0.74, within half a point in 8 of 12 quarters, shift 0.82, errors of +1.04 and minus 2.03 in the two quarters named. The paper compares the rule with a constant, two regressions and the survey's own lag (0.53). It does not compare it with its own formula at a fixed share, which is the benchmark the rest of the paper uses to isolate switching. With the same treatment and a constant share, the error is 0.55 at 0.70, 0.52 at 0.65, 0.58 at 0.60, 0.71 at 0.55, 0.65 at 0.75, 0.79 at 0.80 and 1.24 at 0.92. The learner's own average for 1992 to 2019 is 0.70. So a share fixed before 2020 at the model's own average beats the switching rule in the one modern episode, 0.55 against 0.74. The rule beats constants of 0.80 and above and of 0.50 and below. The shift matters: without it the rule's error is 1.17 and one quarter of twelve is within half a point. In 1992 to 2019 the rule (0.59) is no better than a constant 0.70 (0.57) and worse than a constant 0.92 (0.42). The other limits are stated by the paper: the target of 2 percent assumed from 1964, low-credibility quarters from 1978 to 1991 only, pass-through after 1992 equal across states (0.28, 0.32, 0.30), professionals fitting better than households, and a test on the distribution of answers that failed and that the package cannot rerun. The section is honest. Its finding is that the data do not support switching of this form after 1992, and the last paragraph still reads 2020 to 2024 through the rule. *Repair (proposal):* add the constant-share row and cut the last paragraph, or shorten the section to one page that says what failed.

**R12. No stochastic simulation and no global analysis.** Every exhibit is the response to one surprise from a constructed state, with perfect foresight after it. Appendix A is clear about this. The paper it builds on has stochastic simulations with credibility lost and regained. A reader at this journal will ask how often ordinary shocks take the share below the threshold of 0.237 under the baseline rule, and how long the economy stays there. The solver restarts at every innovation, so a simulation with repeated surprises is feasible. I did not run one. The policy experiments also assume that rational agents believe announced paths in full, which Section 5.4 says.

**R13. Citations.** (a) The paper says Gabaix obtains "a similar criterion" in his extended model. His Proposition 12 is stated as "only if", a necessary condition, with the sufficient one left to an online appendix (read in the published version). Say so. (b) The slope is given as the value Hommes and Lustenhouwer "take from Woodford's calibration", with no page of Woodford. Open from the earlier report. (c) The descriptions of the ten papers listed above as not read are unverified by me, and the handoff says they rest on reports and not on a reading by the author of the draft. A referee who knows one of them will check.

## Polish

1. The abstract has 325 words by my count of the source with numbers filled in. It had about 215 in draft 12. The journal's limit is unverified. From memory, Elsevier journals of this kind ask for 100 to 250.
2. The introduction announces "three lessons for policy". Section 5 opens with "Two questions about policy" and ends its second subsection with "The two results of this section are one".
3. Section 6 says "A third variation, a rule that extrapolates the trend of inflation, is in Appendix E". Section 6.2 then opens "The third variation gives agents an anchor of their own making". One of the two is the second.
4. The title is never explained. "Adaptive" appears only in descriptions of other papers.
5. The paper has 25 tables and 6 figures in 54 pages. Four figures repeat tables: Figure 1 and Table 2, Figure 2 and Table 3, Figure 5 and Table 13, Figure 6 and Table 19. Keep one of each pair.
6. Tables 10 and 11 overlap. Merge them, with the frozen rows.
7. The kinked Phillips curve row, its panel in Figure 4 and the constructed sequence of Section 4 are still there (R10 of the earlier report). The text calls the kink "a crude stand-in". Cut all three.
8. Section 4.6 (the fitted Phillips curve) holds the share fixed and compares two levels. It is a statement about a hybrid curve with two weights. Cut it or move it to a footnote.
9. Section 6 and Appendix E are illustrations that "the rest of the paper does not depend on". Table 25 and the paragraph on Brazil are open from the earlier report. Move Section 6 to an appendix of one page and drop Appendix E.
10. Appendix D has two tables (23 and 24) that say the same thing as Table 9 for other shares. One is enough.
11. The introduction runs to page 7 and restates the numbers of every section. Three pages would do.
12. `make_numbers.py`: the ordering assertions for waiting use the weight of 0.25 only; "under either weight" is asserted at one date; nothing backs "hardly depends on the size".
13. Appendix A should say in one sentence that announced policy paths are known to the rational agents from the first quarter of a run. It is the design choice behind F1.
14. Result 2 is still called a result. The text now says that the geometric rate "is the assumption". Call it a remark.
15. `REPLICATION.md` at the top level still describes the thesis version. The top-level `README.md` now says so in a note.

## The findings of the draft-12 report

| Finding | Status | One line |
|---|---|---|
| F1 corridor table | Closed | Replaced by Result 3 and Table 5. The edge is confirmed by Newton (`c02`). New: two return paths below it (R5). |
| F2 lead claims the passage | Closed | The abstract gives the passage to earlier models. What is left is small (R1). |
| F3 timing against the evidence | Half closed | Results are stated by share and the evidence section reports the failure. Table 13 is wrong (F1) and a constant share beats the rule (R11). |
| R1 local determinacy | Half closed | Stated as local; the split of "none" and "many" is given and correct. The slope is not named (R8). Woodford page open. |
| R2 waiting with a frozen share | Closed | Frozen rows shown. They make the result a level effect (R4). |
| R3 inattention and the choice rule | Closed | Appendix B separates looking up a record from following a series. |
| R4 time-away numbers | Half closed | Ball's numbers are quoted. One reason given for the gap is wrong (R10). |
| R5 evidence beyond F3 | Half closed | Three choices are listed. The constant-share benchmark is missing (R11). |
| R6 sensitivity stops at Section 4 | Half closed | Tables 21 and 22 added. Structural parameters are not varied (R7). |
| R7 uniqueness | Closed | Appendix A says what the algorithm excludes. R5 adds a case. |
| R8 no option valued | Open | Weight of 4 reported for Tables 10 and 14 only. Nothing is learned in the experiment (R2, R4). |
| R9 literature descriptions | Half closed | Hommes and Lustenhouwer and Gabaix check out, with one correction (R13). The rest is unverified by me. |
| R10 kinked curve | Open | Row, panel and sequence remain. |
| R11 trend rule, Japan, Brazil | Open | Table 25, the sentence on Japan and the paragraph on Brazil remain. |
| R12 long-run trade-off | Closed | Stated in Section 5.4 as a limit. |
| R13 both forecasts switch | Closed | Table 22. It shows the demand result needs rational output forecasts (R9). |
| P1 counts of results | Half closed | The abstract no longer counts. Three against two remains (polish 2). |
| P2 title | Open | |
| P3 number of draws | Closed | 40,000 and 6 in both places. |
| P4 two columns that coincide | Not rechecked | The table has been rebuilt. |
| P5 t-statistic on 19 quarters | Closed | The note says not to read it as a test. |
| P6 Section 4.6 | Closed in wording | Still not worth its space (polish 8). |
| P7 test the package cannot run | Half closed | Now disclosed as outside the reproducible set. |
| P8 unused keys | Closed | Every key in `numbers.tex` is used in the text or tables (397 of 397 by my count). |
| P9 top-level README | Half closed | Polish 15. |
| P10 Result 2 | Half closed | Polish 14. |
| P11 where the friction does not help | Closed | Three places are listed in the introduction. |
| P12 other dates for the next shock | Closed | Table 15. Totals by weight are missing (R3). |
| P13 citations for equation 6 | Closed | |
| P14 abstract length | Open | Longer than before (polish 1). |

## Length and structure

The paper is too long for what it shows. It should lose about a third.

- **Must stay:** Proposition 1 and its proof; Result 3 and Table 5; Table 3 (cost by share); the waiting grid with the frozen rows; a corrected Table 13; Table 9 and the paragraph on what the rational agents know; Table 22 (both forecasts switch); Table 19 and one honest page of evidence; Appendix A.
- **Cut:** the items of polish 5 to 11. That removes about seven tables, three figures and twelve pages.
- **Move up:** the knowledge versions. They are the part that other papers in this literature do not have.
- **Add:** one stochastic exhibit (R12), the weight of 4 in Tables 12, 13 and 15, the structural rows in Table 20, the constant-share row in the evidence.

## Which journal

This section is judgement. It is not a finding.

The topic belongs at the Journal of Economic Dynamics and Control. The companion paper of Hommes and Lustenhouwer appeared there, and the paper cites it. I expect the editor to send it out. A referee from the heterogeneous-expectations literature will say that the mechanism, the two conditions and the unstable steady states are known, that the analysis is local where theirs is global, and that there are no stochastic simulations. A referee from monetary policy will ask for an estimated or disciplined calibration and will note that the waiting result holds with a fixed share. With F1 repaired and the claims cut back to what the body supports, my judgement is a major revision as the best case and a rejection as a real possibility. With Table 13 as it is, a referee who runs the code rejects. If it is rejected there, Macroeconomic Dynamics and the Journal of Economic Behavior and Organization are closer to its level of ambition.

## Suggested order for a fix pass

1. F1. Recompute Table 13 and Figure 5 with the wait decided at the shock. Add the assertion. Rewrite the four numbers in the text.
2. R2 and R3. Weight of 4 in Tables 12, 13 and 15. Rewrite "has to act at once" and "under either weight" in the abstract, the introduction and Section 5.
3. R4 and R5. "Two lessons that need the state". The second return path in Section 3.5 and Appendix A. Drop "hardly depends on the size".
4. R7, R8, R9, R10. Structural rows in Table 20. Name the slope next to Proposition 1. Put the condition on output forecasts in the introduction. Correct the sentence on the sacrifice ratio. Take "22 times" out of the abstract.
5. R11. Constant-share row. Shorten Section 7.
6. R12. One stochastic exhibit.
7. R1 and R13. Cite Goy, Hommes and Mavromatis. Read the ten papers and the candidates. Correct the sentence on Gabaix's Proposition 12.
8. Cuts (polish 5 to 11) and the abstract.

## What I could not check

- The ten papers named above as not read, and the candidates in R1 that I know from abstracts or memory.
- The journal's limits on the abstract and on length.
- The edge of Table 5 for rules other than no response to inflation, and for other rates of reconsideration and rational shares. `c02` covers one case.
- `both_switch.py` was read, not re-derived. Table 22 is the authors' output.
- The variants of Section 6 and Appendix E, the kinked curve, and the figures were not rerun.
- The survey panel was taken from the files in `data/raw/survey/` as given. I did not rebuild it from the public sources. The test on the distribution of answers cannot be run from the package.
- No stochastic simulation was run.

## Check scripts

All in `referee/draft-15/checks/`. Run from the project root.

| Script | Output | Supports |
|---|---|---|
| `ref_model.py` | | Independent residuals and Newton solver, used by the others |
| `c01_solver_vs_referee.py` | `c01_solver_vs_referee.out` | Holds 4 |
| `c02_edge_newton.py` | `c02_edge_newton_phi0_eta10.out` | Holds 6, R5 |
| `c03_prop1.py` | `c03_prop1.out` | Holds 1, R8 |
| `c04_weights.py` | `c04_weights.out`, three csv files | R2, R3 |
| `c05_multiplicity.py` | `c05_multiplicity.out` | Holds 5 |
| `c06_knowledge.py` | `c06_knowledge.out`, `c06_knowledge.csv` | R6 |
| `c07_wait_after_anticipation.py` | two `.out` files, two csv files | F1 |
| `c08_extremes.py` | `c08_extremes.out`, `c08_extremes.csv` | Holds 7, R7, R9, R10 |
| `c09_evidence.py` | `c09_evidence.out` | R11 |
