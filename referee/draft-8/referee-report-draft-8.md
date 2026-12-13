# Referee report: "An Adaptive-Hybrid New Keynesian Model", rebuilt draft 8

Hostile referee pass for a field journal. Read and report only: nothing in the repository was edited or pushed.

- Paper: `manuscript/rebuild/paper.tex` on branch `claude/project-thread-qvnx2c` at `8fff2e9` (28 pages).
- Judged on the intended terms: applied theory, behavioural expectations starting from inattention, illustrative results, no claim to explain reality, improves on the textbook model with a minimal friction.
- Date: 13 December 2026. Scripts behind every number of mine: `/mnt/project-files/adaptive-hybrid-nk/referee-checks/`.

Counts: 5 fatal, 14 referee-level, 15 polish.

## Verdict in one paragraph

The paper is honest in its body and oversold in its abstract, introduction and conclusion. The code is clean and every number reproduces. The proof is correct. The problems are in what the paper claims is new and in what it attributes to its friction. Three sentences of the abstract do not survive checking: the Taylor-principle sentence describes a model with credibility frozen and fails in the model with credibility moving; the "little disinflation, little inflation" sentences are produced by the fixed share of non-rational agents and not by switching; and the sentence about nonlinear Phillips curves is true only of the stylised kink the paper wrote. The claimed differences from Hommes and Lustenhouwer are thinner than stated, and one is wrong as written. The evidence section supports much less than the introduction says. All five fatal points can be repaired with code that already exists, and the repair leaves a paper with a real, smaller contribution: the policy experiments of Section 5 and the time-away results, in a model that is a parameterisation of a known family.

Journal: as written, none of JEDC, JMCB, EER or JME is safe. After the fatal points are fixed, JEDC is the best journal that would not desk reject. Details at the end.

## What was checked, and what holds

These are in the paper's favour and should be said in the paper where they are not.

1. **Replication.** Clean checkout, `pip install -r requirements.txt`, `python code/run_all.py` (46 scripts, about 3.5 minutes, no errors), then `make_numbers.py`. All 818 entries of `numbers.tex` and all 11 table bodies are byte-identical to the committed ones.
2. **Text against numbers.** I read every sentence of Sections 3 to 7 against `numbers.tex` and the tables. No number in the text contradicts its source. The problems below are about what the numbers are said to mean.
3. **Proof of Proposition 1.** Checked line by line: the reduction to (A.1) and (A.2), the characteristic polynomial, the coefficients A2, A1, A0, both coefficient sums, the bound S > R, the monotonicity of R in t, the factorisation R at t = 1 + u equal to (1 - u)(a - 1)(1 - au), the footnote on S = 0, and both boundary cases. All correct. The only step not verified is the statement of Woodford's Proposition C.2, which matches my memory of the book and still has to be read off the page, as the draft says.
4. **Uniqueness of the simulated paths.** The paper never asks whether the perfect-foresight fixed point is unique. I restarted the iteration from three other guesses for the path of shares (all on last inflation, all on the target, half and half) in 20 experiments (the paper's demand and cost-push shocks, four shock sizes, three values of the rational share, three sharper choice rules). The paths agree to 1e-11 in every case. No sign of multiple equilibria under an active rule.
5. **Sharpness of choice.** With the choice four and ten times sharper than in the calibration, the peaks after the paper's shocks move in the second decimal (4.50 to 4.45, 3.05 to 3.03).
6. **Waiting.** The result that waiting a year costs nothing in the anchored economy holds for cost-push shocks from half a point to six points (change in loss between -2.1 and +1.0 percent; the textbook model is +16.4 at every size).

A note on independence: summaries of the building thread's notes were shown to me automatically at the start. I did not open the notes, and every finding below comes from the paper, the code, the two PDFs and my own runs.

---

## Fatal

### F1. The contribution against the literature is not established, and one stated difference from Hommes and Lustenhouwer is wrong

**Prior work that is missing or under-described.**

- The two rules (trust the target, expect last inflation) with performance-based switching, and the reading of the share on the target as credibility, are older than Hommes and Lustenhouwer (2019). Brazier, Harrison, King and Yates (2008, International Journal of Central Banking 4(2)) have exactly these two heuristics ("One is based on lagged inflation, the other on an inflation target announced by the central bank"). De Grauwe (2011), which the draft cites only as a "related heterogeneous-expectations model", has inflation targeters and extrapolators who expect last period's inflation, and says the switching "can be interpreted as a procedure of agents to find out how credible the central bank's inflation targeting is". A referee from that literature will read the draft's sentence "We share the two rules and the definition of credibility" with Hommes and Lustenhouwer as an understatement.
- A rational fraction beside boundedly rational agents, and what it does to determinacy, is the subject of Branch and McGough (2009, JEDC), which the draft cites without saying so. Their abstract: "specifications that are determinate under rationality may possess multiple equilibria" under heterogeneity. Massaro (2013, JEDC) and Branch and McGough (2010, JEDC), both in Hommes and Lustenhouwer's reference list, are not cited.
- The paper "starts from inattention" and does not cite the literature on attention thresholds for inflation, which is the closest thing to direct evidence for its band: Pfäuti ("The Inflation Attention Threshold and Inflation Surges", arXiv 2308.09480, 2024 version: attention roughly doubles above about 4 percent inflation, and the threshold lengthens the last stretch of a disinflation and produces asymmetric dynamics), Bracha and Tang (Review of Economic Studies 92(3), 2025, "Inflation Levels and (In)Attention"), and Korenok, Munro and Chen on attention thresholds (title recalled; check). Pfäuti is a competitor on the "slow last mile", not only a source.
- Also absent: Hommes and Lustenhouwer's second paper (JEDC 101, 2019, 1-16, anchoring as the variance of a distribution of rules around the target); Gibbs and Kulish (European Economic Review 100, 2017, 157-174: credibility as the share relying on adaptive learning, and the sacrifice ratio as a function of it, which is Table 3 of the draft); Busetti, Delle Monache, Gerali and Locarno (ECB WP 1994, 2017: a long period of low inflation de-anchors expectations and delayed policy loses effect). From memory and to be checked before citing: Bomfim and Rudebusch (JMCB 2000; expectations as a credibility-weighted average of the target and past inflation, with credibility earned by performance), Orphanides and Williams (2004, 2005).

**The four stated differences.**

1. *Rational fraction.* Real, but it is Branch and McGough's setting, and it is what drives most of Section 4 (see F3).
2. *Attention cost and re-anchoring.* Wrong as written. The draft says that "with a symmetric choice the two rules tie at the target and credibility rests at one half" and that "without a cost difference nothing would pull agents back to the target rule". That is true at a steady state with no shocks. In Hommes and Lustenhouwer's stochastic simulations (their Section 5.2, white-noise shocks) the target rule beats the naive rule near the target, because the naive rule carries last period's noise forward, and they write: "Eventually, both inflation and output gap are brought back to their targets, and the central bank regains its credibility." Their model re-anchors without an attention cost. The draft needs the cost because its solution method has no shocks after the impulse (see R5). The attention cost is a legitimate modelling choice with a nice reading; it is not what separates a model that re-anchors from one that does not.
3. *Gradual switching.* Hommes and Lustenhouwer's simulations use a memory parameter of 0.5 (the draft says so), De Grauwe has one too, and asynchronous updating of a fraction of agents per period is a standard variant in the heuristic-switching literature (Diks and van der Weide 2005, from memory). Slow credibility is a parameterisation, not a new mechanism. See also R1: "time, not distance" follows from the Calvo assumption plus a choice rule that saturates one point from the target.
4. *Only inflation expectations behavioural.* A simplification. Hommes and Lustenhouwer's footnote 2 says their results hold when the two shares move together.

**What is left that is new**, as far as I can tell: the closed-form frontier at every share with a rational fraction (a modest extension, see F2 and R14); the time-away calculations; and the policy experiments of Section 5 (option to wait by credibility, what a sharp disinflation buys, no gain from undershooting). Section 5 is the paper's best claim to novelty, and the abstract does not mention it.

**Fix.** Rewrite the literature paragraph around what was known (two rules, credibility as a share, relaxed stability under credibility, re-anchoring in stochastic simulations, attention thresholds) and what is added. Delete the claim that symmetric choice cannot re-anchor. Lead with the policy results.

### F2. The Taylor-principle claim describes a model that is not the paper's model

Proposition 1 holds the share fixed. The abstract ("so the Taylor principle binds only when credibility is low"), the introduction ("once more than 24 percent of the boundedly rational agents are on the target, any policy rule is stable in our calibration") and the conclusion ("in closed form, even a rule that would be passive in the textbook model gives a unique stable outcome") state it without that qualification. Section 3.4 does add a warning in words, and shows no experiment.

I ran the paper's own model, share free, starting from the resting share of 0.92, where the proposition says every rule is stable (`passive.py`, `passive2.py`):

| Response to inflation | Cost-push 2 points, persistence 0.85 | Cost-push 4 points | Demand 8 points |
|---|---|---|---|
| 0.0 | no converged solution | no converged solution | no converged solution |
| 0.3 | no converged solution | no converged solution | no converged solution |
| 0.6 | no converged solution | no converged solution | no converged solution |
| 0.9 | converges | no converged solution | no converged solution |
| 1.0 | converges | converges | converges |
| 1.5 (baseline) | converges | converges | converges |

With a coefficient of 0.5 the solver converges for cost-push shocks up to 1.0 point and fails from 1.5 points, which is where the share is driven below about 0.2, the frozen-share frontier. So in the model with moving credibility a passive rule is safe only for shocks that keep inflation close to the band. For the shocks the paper studies everywhere else, the Taylor principle binds at full initial credibility. The abstract's sentence is the opposite of what the full model does.

Two further qualifications are missing. First, "any rule" means any response to inflation given the baseline response to output of 0.125 and a slope of 0.024: the term (1 - beta B) phi_y / kappa does the work. With no response to output the condition at the resting share is phi_pi > 0.40, and no level of credibility makes every rule stable, since B is never below the rational share. Second, the economics of the result is already in print: Gabaix's Proposition 12 gives a criterion relaxed by the weight on central-bank guidance, and his text attributes the 1970s to a weight that was "too low" and Japan to one that is "high enough"; Hommes and Lustenhouwer's Propositions 2 and 3 are the cases of half and of no credibility, with the same intuition. The draft cites both, fairly. It should then not present the result as a headline.

**Fix.** State the proposition as a frozen-share benchmark in the abstract and introduction. Add the corridor: the largest shock a passive rule survives, by coefficient. That turns the "warning" of Section 3.4 into a result that neither Gabaix nor Hommes and Lustenhouwer have, and it is one loop over existing code. Say that "any rule" is conditional on the response to output.

### F3. The benchmark is the wrong one: the headline results of Section 4 come from the fixed share of non-rational agents, not from switching

The paper compares the textbook model (everyone rational) with its own (65 percent boundedly rational, switching). It says the comparison "isolates what the friction contributes". It does not, because it changes two things at once. I froze the share on the target at its resting value, so that nobody ever switches (`robust.py`, part B):

| | Textbook | Share frozen at 0.92 | Switching (paper) |
|---|---|---|---|
| Rise in demand: peak | 6.93 | 3.07 | 3.05 |
| Fall in demand: trough | -2.93 | 0.93 | 0.95 |
| Cost-push, persistence 0.85: peak | 11.29 | 4.52 | 4.50 |
| Rise in demand: quarters more than half a point away | 22 | 8 | 19 |
| Cost-push: quarters above 3 percent | 14 | 7 | 14 |

The missing disinflation and the muted rise, two sentences of the abstract and the first "thing that stands out" in Section 4.2, are identical with and without switching. They are the consequence of assuming that 60 percent of agents expect the target whatever happens, that is, of the rational share of 0.35, a parameter the draft describes as "about a third" with no source. A model with a fixed weight on the target (Gabaix's extension) delivers them. What switching adds is the opposite of muting: it makes the episode last two to three times longer and leaves low credibility behind. That is the paper's real result and it is currently the third point of three.

The same applies to Table 2 (time away). The textbook entry is zero by construction, since a purely forward-looking model has no memory. The informative comparison is a hybrid curve with a fixed backward weight, where the cost of disinflation is positive and does not depend on T. The paper is named after that model and never runs it.

**Fix.** Three columns throughout Section 4 and in Table 2: textbook, fixed share (or fixed-weight hybrid at matched persistence), switching. Rewrite the abstract so that muting is attributed to anchoring and duration and state-dependence to switching. Source or bracket the rational share; Table 6 already varies it.

### F4. The evidence section does not support what the introduction and conclusion say about it

Introduction: "The rule tracks what households say they expect from the disinflation of the 1980s to the inflation of 2021 to 2023." Conclusion: "fits what households say they expect across two inflations forty years apart." Section 7 is more careful, but its own headline (0.78 against 1.23 and 1.00) does not mean what those sentences say (`evid.py`).

1. **Where the gain comes from.** Root mean squared errors by sub-period, households, estimated to 2007:

| | Fixed weight | Switching | Constant gain | Flat line at the 1978-2007 mean |
|---|---|---|---|---|
| 2008-2009 | 2.30 | 1.10 | 1.27 | 1.10 |
| 2010-2020 | 0.99 | 0.42 | 0.86 | 0.96 |
| 2021-2023 | 0.95 | 0.83 | 0.86 | 0.86 |
| 2024-2026 | 1.25 | 1.32 | 1.34 | 0.96 |

In the inflation of 2021 to 2023 the switching rule does no better than a flat line or than adaptive expectations. Its advantage is earned in 2008 to 2020, when it shrinks a noisy quarterly headline rate toward a constant (the regressor for 2009Q1 is an annualised -9.2 percent). That is a result about ignoring noise in calm times, which is the band, and it is worth stating as such. It is not "carrying what it learned from one episode to another forty years later".
2. **Significance.** Diebold-Mariano statistics for switching against each alternative on the 76 test quarters: -2.1 (fixed weight), -3.0 (constant gain), -1.5 (flat line). Against a flat line the advantage is not significant. None is reported in the paper.
3. **"Nothing in it is fitted."** The switching regression estimates an intercept (2.78) and a slope (0.58). The model says 2 and 1. The model's forecast as stated has an error of 1.34 in the long sample, worse than every alternative including the flat line.
4. **The benchmark is at the edge of its grid.** The gain chosen for adaptive expectations is 0.3, the largest value allowed.
5. **The contrast with professionals reverses.** In the second sample the switching rule is the best of the three for professionals (0.29 against 0.33 and 0.52, better than constant gain in 38 of 54 settings) and not for households (better than constant gain in 9 of 54). The introduction says the contrast "is what a model of inattention predicts". Half of the paper's own table says otherwise.
6. **The most direct test fails and is in a footnote.** The share of household answers near the target does not move as the learner says. For a paper whose state variable is that share, this belongs in the text.
7. **A 2 percent target before 2012.** The learner is run with a target of 2 percent from 1964. The Federal Reserve announced one in 2012. Robustness over 2, 2.5 and 3 percent does not address this.
8. Not a criticism of the test, but a referee will note it: last quarter's survey value has an error of 0.56, below all three models.

**Fix.** Either shrink the section to what it shows (the rule's regressor helps in calm times; nothing is learned from 2021-2023; professionals differ in one sample and not in the other; the distribution test fails) and remove the two sentences from the introduction and conclusion, or drop it. An applied-theory paper at JEDC does not need it; a wrong claim in the introduction hurts more than a missing section.

### F5. The draft is not in a state to be read by a journal

Three open-point boxes are printed in the PDF. The title footnote says "first complete draft". `references_new.bib` opens with "Typed from memory or from publisher listings". The proof rests on a proposition quoted from memory. The calibration paragraph's sources are flagged as unchecked by the draft itself. There are 25 references in a literature where the closest paper has 50. All known to the authors; listed because any one of them is a desk reject.

---

## Referee-level

**R1. The band and "time, not distance" are properties of a limit the paper says it cannot use.** Results 1 and 2 are stated for an infinitely sharp choice. Footnote 1 says that limit has no perfect-foresight solution in a sizeable share of experiments, and the simulations use gamma times epsilon = 2.5. Under that calibration the share on the target at steady inflation d points from target is (`band.py`): 0.92 at 0, 0.88 at 0.25, 0.79 at 0.4, 0.65 at 0.5, 0.49 at the "edge" of 0.58, 0.24 at 0.7, 0.01 at 1.0. So "inside which the target rule never loses followers, however long inflation stays there" (introduction) and "retains full credibility for ever" (Section 3.1) are false in the model that is simulated: at a steady 2.5 percent a third of the anchored agents leave. Section 5.3 leans on the band's edge of 1.42 to explain why 4 extra points help and 5 hurt; with the smooth rule there is no edge. Separately, Result 2 is the Calvo assumption restated (a tenth reconsider, so the share decays by a tenth), and "nothing depends on how far" holds because the choice rule saturates one point from the target. Present both as the limit of a smooth object, give the smooth formula, and stop calling them results.

**R2. No sensitivity analysis for parameters chosen "to be round".** Peaks are robust because the rational share fixes them (F3). The state is not (`robust.py`, part C). Lowest share on the target after the rise in demand: 0.26 in the baseline; 0.80 with a window of one quarter; 0.49 with two; 0.09 with six; 0.63 if a twentieth reconsider each quarter; 0.00 if a fifth do; 0.86 if the attention cost is four times larger. That last case is a band of about one point, the tolerance the draft itself says central banks announce. With it, "credibility is spent while inflation hardly moves" disappears. A table of this kind has to be in the paper.

**R3. The naive rule is scored on a forecast it does not make.** Agents forecast inflation in t+1 with inflation in t-1, a two-quarter-ahead naive forecast. The loss in equation (4) scores the one-quarter error (pi_s - pi_{s-1}) squared. Hommes and Lustenhouwer score the forecast that was actually made (their equation 8). The argument for Result 2 ("in the quarter of the move both rules make the same error") depends on this choice.

**R4. No microfoundation or aggregation argument.** The Phillips and IS curves are written with average expectations. With heterogeneous beliefs that needs either the axioms of Branch and McGough (2009) or an infinite-horizon derivation (Preston 2005, Massaro 2013); Hommes and Lustenhouwer supply one in an appendix. The draft also gives the same agents rational expectations of output and non-rational expectations of inflation, which a rational forecast of output would have to use. "A restriction imposed on purpose" will not be accepted as an answer. A paragraph and two citations would do. Minor and related: the code sets the natural rate to 2 percent a year with a discount factor of 0.99, which implies 4.

**R5. The solution concept needs a paragraph of defence.** Surprise shocks followed by perfect foresight is certainty equivalence in a model whose mechanism is a nonlinearity. One consequence is F1 point 2: with no noise after the impulse the naive rule is never punished, and re-anchoring rests entirely on the attention cost. Others: existence fails with hard switching (footnote 1) and with passive rules (F2); uniqueness is not discussed (my check found none of the multiplicity one might fear, see above, and the paper should report such a check); Appendix A says "the tables report converged runs only" without saying how many runs did not converge.

**R6. The comparison with the kinked Phillips curve is a straw man, and the abstract's sentence about it should go.** The kink is set to the textbook slope below one percent of output gap and ten times that above. That the fall in demand is "exactly as in the textbook model" is then true by construction. The literature on nonlinear Phillips curves addresses the missing disinflation with the flat segment of the same curve: Harding, Lindé and Trabandt, "Resolving the Missing Deflation Puzzle" (JME 126, 2022, 15-34) and, with the same curve, "Understanding Post-Covid Inflation Dynamics" (JME 140, 2023, S101-S118). "A nonlinear Phillips curve is a theory of inflation that is too high. It has nothing to say about the opposite case" is false of that literature. Benigno and Eggertsson's nonlinearity is in labour-market tightness and works through supply shocks; a kink in the output gap is a loose stand-in and should be called that. The useful version of the point survives: the two mechanisms are complements, and credibility adds a state that a curve does not have.

**R7. Policy section: say what is compared and soften three sentences.** The rules are not optimal, so "waiting is free" could mean that the baseline rule over-responds; the weight of 4 on output makes waiting a year better in every row, including the textbook model (-24 percent), and waiting two years better by 55 percent in the anchored economy. "Nobody can wait two years" is +12 percent in the anchored economy under the baseline weight and false under the other. "It gives up nothing" is +4 percent if the shock is transitory. The rational agents believe announced paths in full, in a paper about credibility. The disinflation starts from a history that is imposed, not generated. None of this sinks the section, which is the best in the paper and robust where I tested it; all of it should be stated.

**R8. Table 2 (time away) takes its histories as given.** Ten years at 10 percent with the baseline rule in place is not an outcome of the model. The paper says so. A referee will ask what shocks or policy would produce it and whether the rational agents' behaviour along that path is consistent with the starting state. "Convex for five years and then bounded" is the geometric decay reaching zero, which is worth saying in those words.

**R9. Section 6 weakens the paper.** The trend-rule table rests on paths with inflation at -46 percent and an output trough of -41 percent (`rising_inflation.csv`, T = 40), and its last column is not monotone (3.0 at T = 30, 2.5 at T = 40). The frozen-share thresholds it quotes are not monotone in credibility either (3.10, 3.55, 3.35 at shares of 0, 0.05, 0.10). The stabilisation paragraph reports a 27 percent fall in output and says not to believe it; the stable unit is "assumed here, not derived". A referee reads this as the model breaking. Keep the scar formula (clean, closed form) and the experience rule (one clear result, and the one that speaks to Japan). Move the trend rule to an appendix as a statement about the frozen-share frontier only, or cut it.

**R10. "What an econometrician would see" is one draw.** One seed, 200 quarters, demand shocks only, shares pinned by setting the switching speed to 0.001, no standard errors. The sentence that this is "what one structural curve with a moving share produces" describes an experiment that was not run. Make it a Monte Carlo with the share moving, or cut it.

**R11. "Long and variable lags" does not follow.** The experiment is a cost-push shock under three initial shares (13, 15, 17 quarters to return). No policy shock is involved, and four quarters of difference is not "long and variable".

**R12. The persistence check restates the Great Inflation.** The draft says so itself (t-statistic 3.5 for 1965 on, 1.2 after 1984). As a check it has no power. One sentence, or out.

**R13. The calibration does more than the text admits.** In the anchored state the Phillips curve has a weight of 0.35 on expected inflation and 0.05 on lagged inflation, against estimates in Galí and Gertler, the paper's namesake, in which the forward term dominates and the two sum to about one. The long-run curve is then far from vertical inside the band (a permanent one percent output gap buys about 0.16 points of annual inflation). That is the anchored-expectations Phillips curve and is defensible, but it has to be discussed, with Hazell et al. on the role of anchoring.

**R14. Proposition 1: correct, modest, and should say what it is.** It is the long-run Taylor principle (Woodford 2003; Bullard and Mitra 2002) for a hybrid curve in which the IS curve also uses average expectations, which is why the right-hand side is B and not one. Saying so costs nothing and pre-empts the referee. Remaining gaps in the write-up: check Woodford's statement and give the page; write out the case b = 0; say that boundedness is in the Blanchard-Kahn sense and that the knife-edge is excluded; note that the numerical check drops 6 of 40,000 draws near the frontier (the draft's count of 39,994 is the number checked).

---

## Polish

- P1. The literature section says twice that Gabaix relaxes the Taylor principle (end of the first paragraph, start of the second).
- P2. Section 7 writes the forecast with theta_t where Section 2 has theta_{t-1}.
- P3. "Any policy rule is stable" should read "any response to inflation, given the response to output".
- P4. One figure and twelve tables. Time away, the option to wait and the corridor of F2 would each be clearer as a figure.
- P5. "Taken up in Section 6" is typed, not a reference.
- P6. The abstract is about 250 words. Check the journal's limit.
- P7. Benigno and Eggertsson is cited as a 2023 NBER working paper; I could not confirm a journal version. Check, with every entry of both bibliography files.
- P8. The header of Table 7 (waiting) puts "Change in loss, percent" over three columns of which the first sits under another group; hard to read.
- P9. "Explanations of high inflation built on the supply side of the economy are silent there" (conclusion) is the claim of R6 again.
- P10. The distribution test belongs in the text, not a footnote (F4).
- P11. `costratio` is written to `numbers.tex` and never used. "0.001 percent of annual output" in the abstract invites the question of what three decimals mean in an illustration.
- P12. `three_model_comparison.py` starts from a share of 0.92 typed by hand; the other scripts compute 0.924.
- P13. `run_all.py` still runs the thesis exhibits (figures 1 to 13, two appendices, pickled outputs) that the rebuilt paper does not use. A replication package should run the paper.
- P14. The experiment of Section 4.3 with "a rise in demand followed by three cost-push shocks" uses hand-picked weights (0.7, 0.5, 0.6) and a policy coefficient of 1.1. Say that it is a constructed sequence or use the standard shocks.
- P15. "A period such as the Great Moderation is uninformative about the friction": the standard deviation ratio of 0.81 in the same paragraph says the two models are not that close; reconcile.

---

## Which journal

This is my judgement, not something I can check.

**As written.** JME and AEJ Macro: desk reject (Hommes and Lustenhouwer is in JME; the increment over it is not argued). JMCB and EER: likely desk reject on F1 and F5. JEDC: probably sent out, since the topic is at home there, and then rejected, because the referees would be the people who wrote Brazier et al., De Grauwe, Branch and McGough, Massaro and Hommes and Lustenhouwer, and F1 to F3 are the first things they would look for.

**After F1 to F5 are fixed.**

- **JEDC: the best journal that would not desk reject.** Heuristic switching in New Keynesian models is its home ground (Branch and McGough 2009 and 2010, Massaro 2013, Hommes and Lustenhouwer's second paper). Illustrative applied theory with a clean replication package fits. The price is the most informed referees on novelty.
- JMCB: a stretch. Possible if the paper leads with policy (wait, sharp disinflation, no undershooting, the corridor for passive rules) and the evidence section is either made honest or dropped.
- EER: similar odds to JMCB.
- Fallbacks with low desk-reject risk: Journal of Economic Behavior and Organization (publishes this literature), Macroeconomic Dynamics, Journal of Macroeconomics, International Journal of Central Banking (policy angle; Brazier et al. appeared there).

## Suggested order for the fix pass

1. F3 first, because it changes the tables everything else refers to: add the frozen-share column and a fixed-weight hybrid to Sections 3 and 4.
2. F2: the corridor experiment for passive rules; restate the proposition's place in the abstract and introduction.
3. F1: rewrite the literature section and the list of differences; add the missing references after reading them (Brazier et al., De Grauwe's inflation block, Branch and McGough 2009, Pfäuti, Bracha and Tang, Gibbs and Kulish, Harding, Lindé and Trabandt).
4. F4: cut the evidence section down to what it shows, or drop it; remove the two sentences in the introduction and conclusion.
5. R1, R2, R6: reword the band, add the sensitivity table, replace the kinked-curve claim.
6. R9: prune Section 6.
7. F5 and the polish list last.
