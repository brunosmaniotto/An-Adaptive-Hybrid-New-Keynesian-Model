# Second referee report: "An Adaptive-Hybrid New Keynesian Model", draft 12

Written 13 December 2026 on commit `ba046dd` of branch `claude/project-thread-qvnx2c`, paper `manuscript/rebuild/paper.tex`, 35 pages. Read-only: nothing in the repository was edited or pushed. Role: hostile referee for a field journal, judging the paper on its intended framing (applied theory, behavioural expectations from inattention, illustrative results).

Check scripts and their outputs are in `checks/` beside this file (see the README there). I formed the view below from the PDF, the code and the two papers in `papers/` before opening the first report. One caveat on "cold": short summaries of the building notes were shown to me by the system when the thread started. I did not open the notes, and the three fatal findings come from runs I designed after reading the PDF.

## Verdict in one paragraph

The draft is much better than a typical first submission in two respects: every number reproduces from a clean run, and it is unusually honest about what it does not show. The honesty has now exposed the paper's real problem. The lead says the two regimes are known and the contribution is the passage between them. The passage is the one part of the model that (a) is in the earlier switching papers as an object, (b) moves from 0.00 to 0.86 with the round numbers, and (c) is rejected on timing by the paper's own evidence section. On top of that, the new table of the largest shock a weak rule survives, which carries the abstract's sentence about the Taylor principle as insurance, does not measure what the text says it measures: the textbook model with a passive rule passes the same test at every shock size. I count 3 fatal, 13 referee-level and 14 polish findings. None of the fatal ones needs new theory to repair, but two of them change the abstract.

## What was checked, and what holds

- **Clean rerun.** `python code/run_all.py --paper` from an empty output folder, then `make_numbers.py`: `numbers.tex` (1,044 keys, 229 used in the text) and all table bodies are byte-identical to the committed files. No open-point boxes are left in the PDF.
- **Proposition 1.** I re-derived the characteristic polynomial and the two coefficient sums by hand and followed the sufficiency argument line by line; it is correct. An independent root count in 200,000 random draws of all parameters gives no disagreement with condition (9) (`prop1_and_steady_states.py`). Woodford's Proposition C.2 matches my recollection of the book; the page is still not cited.
- **The local claim.** The argument that condition (9) at the resting share is the local determinacy condition of the full model is right for the smooth choice rule: the share enters the Phillips curve multiplied by the inflation gap and responds to squared errors, so in the linearisation it is a decoupled, stable, predetermined variable. Details and limits under R1.
- **Starting guess and horizon.** In the converged weak-rule runs near the edge of Table 4, a starting guess of zero credibility and a horizon of 320 instead of 160 quarters give the same path (`corridor_what_fails.py`).
- **Literature facts.** Volume, issue and pages of Brazier et al., De Grauwe, Massaro, Hommes and Lustenhouwer (JEDC), Gibbs and Kulish, Bracha and Tang and both Harding, Lindé and Trabandt papers match the publisher or RePEc listings. Pfäuti is still an arXiv paper (version 3, August 2024; a revised version from August 2025 is on a seminar page). Level of reading for each description is given under R9.

## Fatal

### F1. Table 4 does not measure "the largest shock a policy rule survives", and the sentence about the Taylor principle as insurance rests on it

The table counts a rule as failing "when the iteration does not converge or inflation does not return to the target". Three checks.

1. **Every failure in the table is a failure of the iteration to converge.** In each failing run I looked at (coefficients 0, 0.5 and 0.9, shocks just past the limit and well past it), the iterates do return to the target, because the algorithm imposes the target as a terminal condition; what fails is the fixed point on the share path (`corridor_what_fails.py`). The text says the model "no longer returns to the target". That is not what was found. A continuation in the shock size with heavy damping and 20,000 rounds loses the solution at the same place (0.70 to 0.75 points for a coefficient of zero, 1.05 to 1.10 for 0.5, 2.75 to 2.80 for 0.9; `homotopy.py`), so the boundary is a real property of this fixed-point problem. What it is a property of is the next point.
2. **The criterion does not detect a violated Taylor principle where everyone agrees it is violated.** The same test applied to the textbook model (rational share of one) with a coefficient of 0, 0.5 or 0.9 on inflation: every rule "survives" a 12-point cost-push shock, with inflation peaking at 144, 96 and 76 percent and back at 2 at the end (`corridor_criterion.py`). The backward recursion from a terminal condition selects one solution of an indeterminate system and reports success. With the paper's own alternative rational share of 0.6 (Table 7), a rule with no response to inflation "survives" a 2-point shock along a path with inflation at minus 86 percent and output at minus 122 percent, and survives 12 points as well. So "rules that satisfy the Taylor principle survive every shock we tried" is also true of rules that violate it, in the benchmark model.
3. **The numbers are the round numbers.** Largest cost-push shock survived, coefficients 0 / 0.5 / 0.9 (`corridor_sens.py`):

| Variation | 0 | 0.5 | 0.9 |
|---|---|---|---|
| Baseline (Table 4) | 0.50 | 1.00 | 2.75 |
| A twentieth reconsider each quarter | 5.75 | 12 or more | 12 or more |
| A fifth reconsider | 0.50 | 0.50 | 0.50 |
| Attention cost four times larger | 1.25 | 2.00 | 5.50 |
| Attention cost a quarter | 0.25 | 0.50 | 1.25 |
| Window of one quarter | 1.25 | 1.75 | 4.75 |
| Shock persistence 0.5 instead of 0.85 | 12 or more | 12 or more | 12 or more |
| No response to output | 0.50 | 0.75 | 1.75 |
| Rational share 0.6 | 12 or more | 12 or more | 12 or more |

Appendix C says that how much credibility a shock costs "is a quantitative matter that the paper does not settle". Table 4 is that quantity read against the frontier of Proposition 1, and it inherits the problem in full. It is not in Appendix C.

**What the table does record.** In the baseline, every surviving run keeps the share above the frontier share of Proposition 1 for that rule (0.24, 0.11 and 0.01 for coefficients of 0, 0.5 and 0.9), and the first failing run is the first in which it would not (`corridor_paths.py`). So the table is "the largest shock that leaves the share above the fixed-share frontier", which is Proposition 1 composed with the map from shock to lowest share. Beyond that point the frozen system is indeterminate at intermediate shares (two stable roots where one is needed) and has no bounded solution at a share of zero (no stable root; `prop1_and_steady_states.py`), and the paper does not establish what the economy does. Even this reading is approximate: with a twentieth reconsidering, a run survives with the share below the frontier for 8 quarters.

**The object the table is groping for exists in closed form and is missing.** For any rule that violates the Taylor principle the smooth model has two further steady states, where condition (9) holds with equality at the share implied by a constant miss. With the baseline numbers they are at the target plus or minus 0.70 points (coefficient 0, share 0.24, output gap 1.2 percent), 0.78 points (0.5, share 0.11) and 0.96 points (0.9, share 0.01). A rule that satisfies the principle has none. Hommes and Lustenhouwer (2019a) have exactly this structure and the draft does not mention it: their Proposition 1 and Figure 1 show non-fundamental steady states between the local and the global bound, created in a pitchfork bifurcation, and their Section 3.2 already draws the policy reading ("when the central bank is able to retain a substantial amount of credibility, even after a sequence of bad shocks, its conditions on monetary policy will not be very restrictive... If, on the other hand, the central bank is likely to lose all its credibility after a sequence of bad shocks, the restrictions on monetary policy lie close to those given in Proposition 3"). The introduction's "what we add is... the ground between the two ends" and the list of results that come "from none of the parts" are therefore wrong for this item.

**Also.** "Large" in "insurance against large shocks" begins at half a point of cost-push impulse for a rule that ignores inflation and at one point for a coefficient of one half. The shocks in the rest of the paper are 2 points. The honest summary of the paper's own numbers is that the Taylor principle is needed for every shock the paper studies.

**Fix.** Replace the survival criterion with the statement that can be defended: the largest shock for which the share stays above the frontier of (9), labelled as that, with the caveat that what follows a crossing is not determined by the algorithm. Derive the second steady states and say whose result they extend. Put the table in Appendix C's sensitivity. Rewrite the abstract sentence, the paragraph in the introduction, the second of the "five results" and the conclusion. The first pass suggested this table and used non-convergence as its criterion (its F2), so the flaw was in the suggestion and not in how it was carried out.

### F2. The lead claims the passage. The passage is in the earlier papers, and two of the four stated differences are standard ingredients

"Neither regime is new. What the model adds is the passage between them." A referee from the switching literature will not accept the second sentence.

- **De Grauwe (2011)** has inflation targeters and extrapolators in a New Keynesian model, a memory parameter (0.5 in his simulations), and describes both regimes and the movement between them: when extrapolators are about half, inflation stays close to the target; when they dominate it fluctuates much more; "the inflation targeting of the central bank is fragile" and can be undermined by shocks. The draft's one sentence on him (same pair, switching read as finding out how credible the target is) is accurate and leaves this out.
- **Brazier et al. (2008)** is about nothing else: the title warns against reading a calm period as permanent, and their abstract attributes swings in inflation volatility to shifts in the mix of agents on the two heuristics. The draft describes the heuristics and omits the point.
- **Hommes and Lustenhouwer (2019a)** lose and regain credibility in stochastic simulations (the draft says so) and characterise the region between local and global stability (F1).
- **Revising at a fixed rate** is listed as the second of four differences ("which makes credibility slow"). It is the asynchronous-updating term of the standard heuristic switching model, n(t) = delta n(t-1) + (1 - delta) x logit, with a benchmark of delta = 0.9, the draft's value (the model of Anufriev and Hommes, 2012, as I recall the reference; the description I read today credits Hommes, Huang and Wang, 2005, and Diks and van der Weide, 2005, for asynchronous updating). Equation (6) should cite it. Discounted memory of past errors (Section 6.1) is the memory parameter of both De Grauwe and Hommes and Lustenhouwer (their equation 8).
- **The attention advantage** is the fourth difference. A fixed cost on the more demanding predictor is the cost C of Brock and Hommes (1997).
- **A rational fraction with determinacy analysis** is credited to Branch and McGough. Massaro (2013) is cited only for aggregation, but his abstract is about which interest-rate rules give a unique equilibrium when some agents are rational and some are not.

What is left that I could not find elsewhere: the rational agents know the switching law and the model is solved under perfect foresight on the share path; the closed form of the frontier at every share (the draft already calls it "a convenient statement of a known effect"); the cost of a disinflation by time away (see F3); what a sharp tightening buys at the next shock; and the absence of a gain from undershooting. That is a paper, but it is "policy experiments in a known class of models, with one new solution concept", and the abstract and introduction should say that instead of claiming the passage.

Three papers that bear directly on Section 5 are not cited. Beaudry, Carter and Lahiri ("The Central Bank's Dilemma: Look Through Supply Shocks or Control Inflation Expectations?", NBER WP 31741, 2023; IMF WP 2026) find that the central bank should look through a supply shock until inflation reaches a threshold and then pivot hard, and that a well-executed pivot disinflates through re-anchoring, which is the opposite of the draft's "credibility is not what makes a disinflation cheap" and should be confronted. Huh and Lansing (2000, Journal of Economics and Business) have credibility as a state updated from observed inflation during a disinflation. Bomfim and Rudebusch (2000, JMCB) have, as I recall it, expectations as a credibility-weighted average of the target and past inflation with credibility earned by performance; I could not confirm the equation today and it must be read before it is cited. Also worth a sentence: Anufriev, Assenza, Hommes and Massaro (2013, Macroeconomic Dynamics 17(8)) on interest-rate rules under switching (a weak response gives cumulative inflation; the Taylor principle stabilises but multiple equilibria can persist), and Salle, Yıldızoğlu and Sénégas (2013), which Hommes and Lustenhouwer cite for the same credibility-dependent policy conditions.

### F3. The paper's own Sections 7 and Appendix C take away the timing of the passage, and results one and three of the abstract depend on that timing

The draft now reports, correctly, that after 1992 the pass-through of past inflation into household expectations does not depend on the state of the rule (0.28, 0.32, 0.30), that in 2021 households moved at once while the rule still had 0.79 of agents on the target, that the model as stated loses to the survey's own last value (0.74 against 0.53), and that faster switching makes it worse. I reproduced these. It also reports that the lowest share after a demand shock ranges from 0.00 to 0.86 over the round numbers. Each statement is to the paper's credit. Together with the lead they leave a referee asking what is being offered: the two ends are conceded as known, and the middle is said to be mistimed and unpinned.

Three places where this bites and the draft does not draw the connection.

1. **"A credible central bank can wait a year" against 2021.** The one modern episode in which an anchored central bank waited about a year on a shock it took for transitory is the episode in which Section 7 finds that households left the target at once. The abstract's third result and the evidence section contradict each other, and the paper mentions both without putting them side by side.
2. **"What erodes credibility is time", not size.** Result 2 says that beyond one point nothing depends on how far inflation is from the target. That is the property the 2021 episode rejects, and it is the opposite of what the attention literature finds; the draft cites Pfäuti and Bracha and Tang as "direct support" for its attention margin and, six pages later, as the reason its timing fails. In the model, inflation steady at 3 percent destroys credibility as fast as inflation at 50 percent and leaves a share of 0.01. The first headline result (0.09 percent of output after one year, 1.97 after five) is this property times the reconsideration rate, read through Table 3: the share after T quarters is the assumed (1 - eta) to the power T - 1.
3. **The learner run on U.S. data does not sit where the theory sections put it.** With the paper's code and data, the share on the target averages 0.70 over 1992 to 2019 and 0.63 over 1992 to 2007, with a low of 0.19; it is below three quarters in 46 percent of the quarters of 1992 to 2019 (`evidence_share.py`). Section 4.1 simulates small shocks, finds that the share never falls below 0.90, and concludes that a period such as the Great Moderation is "uninformative about switching". Fed the actual inflation of that period, the paper's learner moves a great deal. By the paper's own measure the economy was almost never at the resting share at which the local determinacy result is exact.

**Fix.** Either build the version the draft names (a reconsideration rate that rises with the size of the miss), accept that "time away" then stops being the measure, and rerun Sections 3 and 5 on it; or keep the baseline and move the weight of the paper to the results that do not depend on the speed of the passage, stated as comparative statics in the share (most of Section 5 survives with the share frozen, see R2), with the sharp-tightening and undershooting results as the two that need movement. The second is a week's work and the first is the better paper.

## Referee-level

**R1. The local determinacy claim is correct, and smaller than the abstract makes it.** (a) It is the observation of Hommes and Lustenhouwer's Proposition 2 carried over: fitness in squared errors means the shares do not move to first order at the steady state, so the local condition is the one with shares at their resting values. The draft says they "have the same pair of a local and a global condition"; it should say that the reason is the same. (b) Its radius: with no response to inflation the full model has a solution for cost-push impulses up to 0.70 points and the other steady states sit 0.70 points away. "Exact for small shocks" in the abstract means smaller than that. (c) "Any response to inflation, including none" is the response to output doing the work: the ratio of the output coefficient to the slope is 5.2. The body says so (0.40 with no response to output); the abstract does not. (d) "None or infinitely many" should be split, because the cases differ in economics: at a share of zero the baseline has no stable root (an explosive spiral), at shares of 0.1 to 0.2 it has two (sunspots). The first is the one that speaks to the high-inflation episodes of the introduction. (e) The result is local to a point the economy rarely occupies by the paper's own measure (F3, point 3); the fixed-share condition does still hold at a share of 0.70. (f) Woodford's page.

**R2. The waiting table (Table 8) does not need the state to move.** Section 5 is introduced as "three lessons for policy that need the state". With the share frozen at its starting value (`wait_frozen.py`), change in loss from waiting one year if the shock persists: minus 2.6 percent (anchored), plus 10.0 (share 0.5), plus 29.5 (share 0.2), against minus 2.1, plus 5.7 and plus 18.3 with switching; two years: plus 4.8, 44.8 and 199.9 against plus 11.6, 49.0 and 160.2. The ordering by credibility is a property of the level of the share, which a fixed-weight model has (Gibbs and Kulish). Switching makes waiting somewhat cheaper at low credibility, not dearer. And in the anchored row the share falls to 0.16 whether the central bank waits or not: waiting is free because the baseline rule does not protect credibility against this shock either. Section 4 was rebuilt around the fixed-share column; Section 5.1 needs it too.

**R3. The inattention story is not consistent with the choice rule.** An agent on the target rule decides whether to switch by comparing the squared errors of both rules over the last three quarters. That requires knowing inflation in each of the last four quarters, which is more than the costly rule requires. The agent who would "rather not follow inflation" follows it in order to decide not to. The references to Sims and to Maćkowiak and Wiederholt are decoration: nothing is derived from a capacity constraint, and Appendix B says the cost is a primitive. A model of inattention would have the frequency or precision of attention rise with the size of the miss, which is what the cited evidence finds and what the fixed reconsideration rate rules out. A consistent reading is available and should be the one in the text: agents look at the record only when they reconsider (sticky information at rate eta), and the cost is that of using the series every quarter from then on.

**R4. The time-away numbers.** The histories are imposed, the textbook comparison is zero by construction, and the levels are small: 1.97 percent of a year's output to remove 8 points after five years is a sacrifice ratio of 0.25, and the ceiling with no credibility is 0.72 per point (Table 3), against estimates of one to three for the United States (Ball 1994, from memory). The regime the introduction calls "hard to control" is cheap in the model. Lead with the shape (a factor of twenty between one year and five) and not with two-decimal levels in the abstract.

**R5. The evidence section, beyond F3.** (a) The learner uses a 2 percent target from 1964; the United States announced one in 2012, and the "two regimes in the data" come from 1978 to 1991. (b) The test regresses the median household on a formula for the mean of the boundedly rational group. In the model the median is a step: with 35 percent rational, the median agent is on the target until the share falls below 0.77 and then jumps. In the third quarter of 2021 the share is 0.79, so the model's median had not moved at all. (c) The model's sharpest prediction is cross-sectional (mass at the target, mass at last inflation, disagreement highest at intermediate shares). The one test of it is in a footnote, failed, and cannot be replicated from the package. (d) One-year survey horizon against a one-quarter forecast. (e) The rule fits professionals better than households (t of 4.8 against 1.9), which is the wrong way round for a theory of inattention; the draft says "if anything" and moves on.

**R6. Sensitivity stops at Section 4.** Appendix C varies the round numbers for two shocks. Tables 2, 4, 8, 9 and 10 are not in it. F1 shows what happens to Table 4. The overshooting table rests on the symmetric band by construction.

**R7. Uniqueness.** The 15-run check covers "the main experiments". With weak rules the model has three steady states and the algorithm rules two out by its terminal condition. Say so in Appendix A.

**R8. No option is valued in "the option to wait".** The table compares two deterministic scenarios. There are no probabilities and no learning, and the private sector's rational agents know the persistence that the central bank does not. With a weight of 4 on output, waiting a year lowers the loss in every row for the persistent shock, and across constant coefficients on inflation the loss in the anchored economy is lowest at 1.0 (104, against 232 at the baseline 1.5): the exercise then measures how far the baseline rule is from the best simple rule for that loss.

**R9. The literature descriptions, one by one.**

| Paper | Draft's description | Finding | My reading |
|---|---|---|---|
| Brazier et al. 2008 | Lagged-inflation and target heuristics, OLG monetary model, switching on past performance | Accurate. Omits their point: shifts in the mix produce swings in volatility, and a calm period should not be read as permanent | RePEc abstract |
| De Grauwe 2011 | Same pair in a NK model; switching read as finding out credibility | Accurate. Omits the two regimes, the fragility of the target under shocks, and the memory parameter | Working-paper version, through a summariser; check the journal text |
| Massaro 2013 | Rational fraction; infinite-horizon aggregation | Accurate. Omits that the paper is a determinacy analysis with a rational fraction, a precedent for Proposition 1 | RePEc abstract |
| Hommes and Lustenhouwer 2019a (JME) | Closest paper; Propositions 2 and 3; half on each rule at rest; stochastic simulations lose and regain credibility; Woodford's slope | Accurate. Omits non-fundamental steady states (Proposition 1, Figure 1), the policy reading in Section 3.2, and the memory parameter | Published PDF |
| Hommes and Lustenhouwer 2019b (JEDC) | A range of fixed forecasts around the target | Accurate; the abstract adds that the variance of the distribution measures anchoring | RePEc abstract |
| Pfäuti 2024 | Threshold near 4 percent, attention about doubles, slows the last stage of disinflation | Accurate. Still unpublished as far as I can find | arXiv abstract |
| Bracha and Tang 2025 | People attend more when inflation is high | Consistent with the title and listing; text not read | Listing only |
| Gibbs and Kulish 2017 | Fixed weight on adaptive learning; sacrifice ratio rises with it | Roughly right. Their abstract stresses the distribution of the sacrifice ratio (wider and more skewed with low credibility) and the timing of disinflations; "Table 3 repeats their finding" should be checked against the text | RePEc abstract |
| Harding, Lindé and Trabandt 2022, 2023 | A curve convex throughout; one mechanism for the missing deflation and the surge | Consistent with what I know of both; not re-read today | Listings; from memory |
| Gabaix 2020 | Proposition 3; Proposition 12 with a weight on guidance; remark that the weight should vary, not pursued | Accurate (the remark is his footnote 66; Proposition 12 is stated as "only if") | Published PDF |

No description is wrong. The pattern is that each is accurate about ingredients and silent about what the earlier paper did with them, and what they did is the passage (F2).

**R10. The kinked curve.** The row "Textbook, kinked Phillips curve" is still a ten-fold kink at one percent of output, labelled a crude stand-in. Harding, Lindé and Trabandt cover both episodes with one curve; the draft needs a second mechanism for 2021 and says so. That concession is fine. The table row is not worth the space, and the "constructed sequence" with a coefficient of 1.1 in Section 4.3 evokes 2021 to 2023 in a paper whose Section 7 says the model's timing for that episode is wrong.

**R11. Appendix D and the claims on Japan and Brazil.** The trend-rule table is still built on paths the draft says mean nothing, its last column is still not monotone (3.0 then 2.5), and the paragraph on Brazil's unit of real value assumes its conclusion. Cut the table to the frozen-share thresholds. "This is the version of the model that speaks to... Japan" overstates one experiment with an uncalibrated gain.

**R12. A long-run trade-off and an ad hoc loss.** The calibration gives 0.16 points of inflation per percent of output held for good, and a quarter of a point of inflation costs only four points of credibility. A central bank with the paper's loss function would exploit this, and the policy section never asks.

**R13. Rational output forecasts for agents with non-rational inflation forecasts.** Now acknowledged as a device. A referee at the Journal of Economic Dynamics and Control will still ask for the version in which both switch, at least as a robustness row.

## Polish

1. The abstract counts four results, the literature section five, the introduction three properties and three lessons.
2. The title is never explained; "adaptive" appears in the text only in descriptions of other papers.
3. Section 3.4 reports 39,994 draws with no disagreement and Appendix A reports 40,000 with 6 left unclassified. Say it once, the second way.
4. Table 10: "Near target" and "Quarters" coincide for the first five rows; say why both are shown.
5. Table 12: a t-statistic of 19.0 on 19 quarters with a four-lag correction needs a note or a different estimator.
6. Section 4.6 holds the share fixed (reconsideration rate 0.001 in `phillips_curve.py`) and concludes about "a moving share".
7. Footnote 2 reports a test that the package cannot run. Supply the file's request route or drop the sentence.
8. `evidence.py` still produces the out-of-sample comparisons and the 54-setting robustness count that the text no longer uses; the unused keys remain in `numbers.tex`.
9. Top-level `README.md` and `REPLICATION.md` still describe the thesis version.
10. Result 2 is the Calvo assumption restated; calling it a result invites the comment.
11. "Where the friction does not help we say so" (introduction): list where, in one sentence.
12. Section 5.2: the next shock arrives at five years, the date at which the two economies differ most. Show two other dates.
13. Equation (6) and the discounted-loss variant need their citations (F2).
14. Abstract length is about 215 words; the journal's limit is still unconfirmed.

## First-pass findings: closed or not

| First pass | Status in draft 12 |
|---|---|
| F1 novelty | Half closed. The literature section is rewritten and the wrong claim about re-anchoring is withdrawn. The lead still claims the passage, and two of the four differences are standard (my F2) |
| F2 proposition for a frozen share | Wording closed (benchmark, "given the response to output" in the body). The corridor table added in response is itself unsound (my F1); the abstract still drops the output caveat |
| F3 wrong benchmark | Closed in Sections 3 and 4 (three columns, and the text attributes muting to the anchor). Not applied to Section 5 (my R2) |
| F4 evidence | Closed as written: the section claims only what it shows. It now conflicts with the lead and with Section 5.1 (my F3) |
| F5 state of the draft | Closed. No boxes, and the bibliographic details I checked are right. Woodford's page remains |
| R1 band as a limit | Closed (soft walls stated). "Time, not distance" is still presented as a finding |
| R2 sensitivity | Closed for Section 4. Open for Tables 2, 4, 8 to 10 (my R6) |
| R3 scoring of the rival rule | Closed (row in Table 13) |
| R4 aggregation | Closed by a paragraph; the mixed-rationality device is admitted, not removed (my R13) |
| R5 solution concept | Closed by a paragraph. Uniqueness under weak rules open (my R7) |
| R6 kinked curve | Half closed: softened and labelled; the row remains (my R10) |
| R7 policy section wording | Mostly closed (Section 5.4). No option is valued (my R8) |
| R8 imposed histories | Stated in the text; open by nature |
| R9 Section 6 | Half closed: moved to an appendix, table kept (my R11) |
| R10 one draw | Closed (200 draws); the share is still fixed (polish 6) |
| R11 long and variable lags | Closed (claim removed) |
| R12 persistence check | Closed (one honest sentence) |
| R13 calibration | Closed |
| R14 proposition's status | Closed except the page |
| Polish | Closed where I rechecked (P2, P3, P4, P6, P8, P9, P10, P13, P14). P11 (unused keys) and P15 (Great Moderation sentence) open, the second now sharper (F3, point 3). P1, P5, P7 and P12 not rechecked |

## Which journal

This is judgement, not something I can check.

**Submitted as it is.** Journal of Monetary Economics and AEJ Macro: desk reject on the increment over Hommes and Lustenhouwer. Journal of Money, Credit and Banking and European Economic Review: probable desk reject, because an editor who reads the abstract next to Section 7 sees the conflict in F3. Journal of Economic Dynamics and Control: I think it would be sent out, since the topic and the replication package fit and the draft reads as finished. It would then go to the authors of the papers in F2, and F1 is found by anyone who runs the code with a rational share of one. I would expect a rejection or a major revision that amounts to this report.

**Best journal without a desk reject: the Journal of Economic Dynamics and Control**, the same answer as the first pass, and now reachable. The conditions are F1 repaired (a table that says what it measures, with the second steady states), the lead changed from "the passage" to what is actually new (F2), and the conflict between Sections 5.1 and 7 faced in the text (F3). If the size-dependent reconsideration rate is built and the model then gets the timing of 2021 roughly right with parameters fixed in advance, the European Economic Review and the Journal of Money, Credit and Banking become reasonable first tries, because the paper would then have what its competitors on that episode have. Without it they are a stretch. Low-risk alternatives are unchanged: Journal of Economic Behavior and Organization, Macroeconomic Dynamics, Journal of Macroeconomics, International Journal of Central Banking.

## Suggested order for the fix pass

1. F1: redefine the corridor, derive the second steady states, cite Hommes and Lustenhouwer's Proposition 1 and Section 3.2, rewrite four passages.
2. F3: decide between building size-dependent reconsideration and reweighting the paper toward results that hold with a fixed share; either way put 2021 next to "wait a year".
3. R2 and R6: fixed-share rows in Table 8; Tables 2, 4, 8 to 10 in the sensitivity appendix.
4. F2 and R9: lead, list of differences, citations for equation (6) and the cost; read and cite Beaudry, Carter and Lahiri, Huh and Lansing, Bomfim and Rudebusch.
5. R1, R3, R5: abstract caveats, the split of "none or infinitely many", the consistent reading of inattention, the median against the mean.
6. The rest, and polish.
