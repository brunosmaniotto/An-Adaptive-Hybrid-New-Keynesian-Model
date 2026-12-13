# Working notes of the rebuild (12 and 13 December 2026)

These are the notes kept while the paper was rebuilt, consolidated for whoever picks it up.
They record what was true when written. Check anything that might have changed before relying on it.
Times are U.S. Eastern.

## 1. Direction set by Bruno

- **Mode (12 Dec).** Claude works as a coauthor, not a research assistant: proposes changes to implementation and message, makes design calls and reports them. Work in waves: fix what is broken and rerun, then alternate taking down what does not hold and building up from what is left. Check with him at the end of each wave. Goal: the best journal possible without a desk reject. The paper is part of his forecasting portfolio, so expectation formation stays the main tone.
- **Shape (13 Dec, morning).** An applied theory paper, model-led with one evidence section. His statement of the contribution: inertia toward the central bank's goal, which works as a measure of credibility and partly explains why inflation is easy to control at some times and hard at others, compared with the textbook model. Framing rule: never say the model explains reality; the aim is to beat the standard model with minimal modifications that isolate the friction.
- **Illustrative.** "Macro theory, not physics." Japan and Brazil need no full simulations: it is enough to show that a long time at very high inflation, or near zero, makes inflation harder to move.
- **Position.** Behavioural expectations, closer to Brock and Hommes from another angle: start from inattention, the target is the anchor because it is easy to track, agents drift to backward-looking forecasts. Credibility is a by-product measure. Do not build the paper around the Taylor principle ("we don't hide it, but we also don't build around it"); the closed form is still "a must".
- **Name and labels.** Keep "An Adaptive-Hybrid New Keynesian Model" (link to Galí and Gertler). Drop the multi-armed-bandit label. No lower-bound analysis: what he wants from Japan is that one model covers inflation that is too high and too low. Extensions (third rule, long memory) welcome if space allows, not pushed.
- **Policy asks.** One result on the credibility buffer (a central bank with a long record of low inflation can wait to see what a shock is) and one on a sudden large tightening when credibility is low (Volcker): the output cost is repaid by a faster return. He also asked whether taking inflation below target for a while pays.
- **After the first referee report.** Go on the four-stage fix plan. His reading: the model explains both regimes and the dynamics between them, and when one happens instead of the other. On novelty: many papers have individual parts; the paper puts them in a single lens. He agreed that the Taylor principle is best stated as the exact local condition at the resting share plus insurance against large shocks, and chose a half-page honest evidence section over dropping it.
- **Professionals.** His view: not fitting professional forecasters is a plus, since it shows a behavioural bias in households. The later evidence test found the state-dependent regressor fits professionals better than households after 1992, so the draft does not make that claim.

## 2. History, with commits

| Step | Commit | What |
|---|---|---|
| Wave 1 | `f861b7c` | One extended-path solver (`code/models/solver.py`) replacing the thesis scripts; rerun of every thesis claim |
| Wave 2 | `cd908ae` | Logit switching as the baseline, loss weight in annual units, rebuilt Section 4 experiments, first survey test |
| Forecast race | `bd4a824` | Cross-country forecasting test of the switching rule |
| Wave 3 | `68cdda8` | Time-away tables, closed forms, kinked-curve comparison |
| Draft 1 | `6e067a0` | Sections 1 to 3 and the proof |
| Draft 2 | `ee53096` | Section 4 (too high and too low) |
| Draft 3 | `fd3c074` | Section 5 (policy) |
| Draft 4 | `6930842` | Undershooting |
| Draft 5 | `ff137b4` | Other rules |
| Draft 6 | `0b59f7b` | First complete draft, evidence section |
| Draft 7 | `b200c29` | Solution-method appendix, calibration |
| Draft 8 | `8fff2e9` | Rational shares, attention-cost appendix; refereed (first pass) |
| Draft 9 | `af79713` | Fix stage 1: fixed-share benchmark, shock table, sensitivity |
| Draft 10 | `a558add` | Fix stage 2: abstract, introduction, literature, conclusion |
| Draft 11 | `6870eae` | Fix stage 3: short evidence section, local determinacy, pruned extensions |
| Draft 12 | `ba046dd` | Fix stage 4: robustness, aggregation and solution paragraphs, references, figures; refereed (second pass) |

## 3. What the first waves found in the thesis version

- Design calls made in wave 1 (Bruno agreed to the recommendations built on them): attention cost epsilon = 6.25e-6 (one annual point squared; the thesis value was four points), true AR(1) shocks, logit switching (winner-takes-all switching has no perfect-foresight path in 110 of 400 policy cases), loss weight 0.25 on output relative to annual inflation.
- Survived: oil shocks, Great Moderation, missing disinflation (as a demand shock), Phillips-curve instability, re-anchoring, the Bayesian equivalence.
- Failed and dropped: the paradox of faster learning (thesis Table 3), "a mixed population has the highest peak" (peaks are monotone in the rational share), the old Section 4 on hyperinflation and Japan as written, the shock-regime figure. Policy results reverse under the loss weight as originally coded.
- Not possible in this solver: simulating a passive-policy explosion or a peg (no stable solution, results depend on the horizon).
- Forecasting: against the Atkeson and Ohanian benchmark the switching forecast is slightly better (median relative error 0.98 at one quarter, 0.92 at four), but a simple combination is as good. It validates the rule and cannot lead a forecasting paper. This is why the paper is model-led.
- Cross-section test on the Michigan answer bins: negative. Shares from the learner never beat a constant share. The evidence, such as it is, sits in the median.

## 4. The model and its closed forms

Quarterly, in decimals: target 0.005, natural rate 0.005, beta 0.99, sigma 1, kappa 0.024, phi_pi 1.5, phi_y 0.125, rational share lambda 0.35, reconsideration rate eta 0.10, window k 3, epsilon 6.25e-6, gamma 4e5 (gamma times epsilon 2.5). Credibility theta is the share of boundedly rational agents on the target rule; it rests at 0.924.

- Band: the target rule wins while the miss is below sqrt(epsilon / k) = 0.58 annual points (the limit of the smooth rule).
- Decay: share after T quarters outside the band = (1 - eta)^(T - 1) times the start.
- Proposition 1: a unique bounded solution exists iff phi_pi + (1 - beta B) phi_y / kappa > B, with B = 1 - (1 - lambda) theta. Proof in the appendix; checked against a Blanchard-Kahn count on random draws. At the resting share it is the exact local determinacy condition of the full model, because the share moves only at second order (`analytics_check.py`, check 7).
- Solver: surprise shock, perfect foresight after, horizon 160, fixed point on the share path. `WindowLearner(eta=0)` freezes the share; `score_lag=2` scores the last-inflation rule two quarters ahead; `params['start_guess']` changes the starting path.

## 5. Main results in draft 12 (all generated; see `numbers.tex`)

- Demand shock of 8 points: textbook peak 6.9, ours about 3.0 with the share down to 0.26. A share frozen at rest gives the same peak; switching adds length (19 against 8 quarters off target) and a state.
- Cost of time away from 10 percent: 0.09 / 0.26 / 0.66 / 1.97 percent of a year's output after 1 / 2 / 3 / 5 years, flat after ten.
- Waiting a year on a persistent cost-push shock: change in loss about -2 percent when anchored, +6 at share 0.5, +18 at share 0.2 (textbook +16).
- Disinflation: credibility returns after inflation does, so it is what a disinflation buys and not what makes it cheap. A large temporary tightening leaves the share at 0.57 against 0.11 five years on, and the next shock costs far less.
- Undershooting: faster up to a point, but below the band it loses credibility again.
- Rational share: lowest credibility after the demand shock is 0.71 / 0.26 / 0.14 at lambda 0 / 0.35 / 0.6.
- Sensitivity: peaks 3.0 to 3.5 in every variation; the lowest share ranges from 0.00 to 0.86. The draft says this is not settled.

## 6. Evidence (Section 7 and the exploratory scripts)

- Pass-through of last-year excess inflation into the Michigan median by the learner's state: 1978 to 2026, 0.28 / 0.32 / 0.65 (high, middle, low share); 1992 to 2026, 0.28 / 0.32 / 0.30. The two regimes come from before 1992.
- 2021 to 2023: households were 2 points above their 2015 to 2019 mean by 2021Q3 while the model share was still 0.79. Errors over 2021 to 2023 with parameters fixed in advance: flat line 1.56, survey's last value 0.53, model with a level shift 0.74 (peak 6.9 against 5.3). Faster switching is worse.
- Professionals fit the state-dependent regressor better than households after 1992 (t of 4.8 against 1.9).
- Second referee, after its report: a reconsideration rate that rises with the size of the miss was tested and makes the fit worse (1.41 to 3.02). The ratio statistic in the draft overstates the failure because it divides by four-quarter inflation while the model uses the last quarter. See `referee/draft-12/proposed-fixes-draft-12.md`.
- Scripts: `code/empirical/survey_test/evidence.py` (tracked, in the pipeline), `handoff/evidence-2021-23/` (exploratory).

## 7. Literature: level of reading

- Read in the published version: Hommes and Lustenhouwer (2019, JME 107), Gabaix (2020, AER), Branch and McGough (2009, JEDC 33(5)).
- Working paper or abstract only: Brazier, Harrison, King and Yates (2008, IJCB 4(2)); De Grauwe (2011, Economic Theory 47(2-3)); Massaro (2013, JEDC 37(3)); Hommes and Lustenhouwer (2019, JEDC 101); Pfäuti (arXiv 2308.09480); Bracha and Tang (2025, REStud 92(3)); Gibbs and Kulish (2017, EER 100); Harding, Lindé and Trabandt (2022, JME 126; 2023, JME 140).
- Described from memory: Erceg and Levin (2003), Goodfriend and King (2005), Hazell et al. (2022), Galí and Gertler (1999). Kappa = 0.024 is attributed to Woodford's calibration through Hommes and Lustenhouwer's text.
- Named by the referees, not yet read or cited: Beaudry, Carter and Lahiri (NBER WP 31741); Huh and Lansing (2000); Bomfim and Rudebusch (2000); Anufriev, Assenza, Hommes and Massaro (2013); Hommes, Huang and Wang (2005); Diks and van der Weide (2005); Busetti et al.; Preston (2005); Branch and McGough (2010); Orphanides and Williams.
- Facts worth keeping: Hommes and Lustenhouwer have the same two rules, a local condition at a steady state with half on the target (Prop. 2) and a global one equal to the rational-expectations region (Prop. 3), and non-fundamental steady states in between (Prop. 1, Fig. 1). Gabaix's Proposition 12 has a fixed weight on central bank guidance and a footnote saying it could be made to vary; our share is that weight made endogenous. Gobbi, Mazzocchi and Tamborini (2019) is not a precedent for time away.
- Bibliography: entries added in the fix pass were matched to RePEc or journal listings; standard carried-over entries were not all looked up. Blanchard and Galí's title was corrected.

## 8. Practical

- Data: the quarterly CPI series and the survey panel (Michigan and SPF medians) are tracked under `data/raw/`. From the cloud container used here, FRED and BLS downloads were blocked; the Philadelphia Fed, the Michigan survey site and the New York Fed were reachable.
- TeX Live on a fresh container: `apt-get update`, then `texlive-latex-base`, `-latex-recommended`, `-latex-extra`, `texlive-fonts-recommended`, `texlive-bibtex-extra`.
- `phillips_curve.py` runs 200 draws and takes about three minutes of the seven.
- `stability.threshold()` uses the recursion root and reports stable inside the indeterminate region; use `classify()` for the frontier.
- The distribution test in footnote 2 needs a hand-downloaded Michigan file and is not in the pipeline.
- Two Claude Docs from the early waves (a review of the thesis version and a rebuild log for waves 1 to 3) live in the old project and are not copied here. Their content is superseded by the paper and these notes.
