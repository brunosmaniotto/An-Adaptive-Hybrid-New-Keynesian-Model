# Proposed fixes for the fatal findings of the second referee report (draft 12)

Written 13 December 2026 after the report (`referee-report-draft-12.md`), from a discussion with Bruno. Nothing here has been applied to the paper. Numbers are from the scripts in `checks/` (`level_threshold.py`, `attention_size.py`, `average_expectation.py`), run on commit `ba046dd`.

## F1. The table of the largest shock a weak rule survives

**Proposal.** Replace the table as the carrier of the result with a closed form, and keep a shock table only as a labelled illustration.

- Under any rule that violates the Taylor principle the smooth model has two more steady states, where condition (9) holds with equality at the share implied by a constant miss d:
  B* = (phi_pi + phi_y / kappa) / (1 + beta phi_y / kappa), theta* = (1 - B*) / (1 - lambda), d* = sqrt{ (epsilon / k) [ 1 + ln((1 - theta*) / theta*) / (gamma epsilon) ] }.
  Baseline: target plus or minus 0.70 points (coefficient 0, share 0.24), 0.78 (0.5, share 0.11), 0.96 (0.9, share 0.01). A rule that satisfies the principle has none.
- The formula does not contain the reconsideration rate.
- Check run today: hold inflation x points from the target until the share settles, then remove all shocks. With a weak rule the algorithm finds a way back from misses up to about the second steady state and from none well beyond it, at reconsideration rates of 0.05, 0.10 and 0.20:

| Coefficient on inflation | Second steady state | Largest miss with a way back (rate 0.05 / 0.10 / 0.20) | First miss without one |
|---|---|---|---|
| 0 | 0.70 | 0.77 / 0.77 / 0.77 | 1.05 (next point on the grid) |
| 0.5 | 0.78 | 0.82 / 0.82 / 0.86 | 0.86 / 0.86 / 1.17 |
| 0.9 | 0.96 | 0.94 / 0.98 / 0.98 | 0.98 / 1.01 / 1.01 |
| 1.5 | none | back from 8 points in 23 to 25 quarters | none |

  The threshold is therefore close to the second steady state and not exactly at it (a way back exists from a few hundredths beyond, because rational agents who expect the return bring it about). Compare the shock table, where halving the rate moves the limit for a coefficient of zero from 0.50 to 5.75 points.
- Wording that can be defended: "A rule that violates the Taylor principle leaves a second resting point within a point of the target, with most credibility gone. A rule that satisfies it removes that point." Credit Hommes and Lustenhouwer (2019, JME), Proposition 1 and Figure 1, for the same structure without rational agents.
- If a shock table stays: define it as the largest shock that keeps the share above theta*, say that what follows a crossing is not determined by the algorithm, and put it in the sensitivity appendix.
- Still to do: the local stability type of the second steady states (needs the linearisation with the share's derivative, which is not zero there).

## F2. The lead

**Proposal.** Keep "one lens for both regimes" as the motivation and stop claiming the passage as the novelty.

- Lead with what the earlier switching papers do not have: a rational minority that knows the switching law. Table 7 shows it is what erodes credibility (lowest share 0.71 with no rational agents, 0.26 with a third, 0.14 with 60 percent). This is also what "hybrid" in the title means.
- Second, the policy results that need the share to move: a sharp tightening is repaid at the next shock, and undershooting loses credibility again.
- State as known, with citations: the two rules and credibility as a share (Brazier et al., De Grauwe, Hommes and Lustenhouwer), movement between regimes under shocks (De Grauwe, Brazier et al.), revision by a fixed fraction each quarter (asynchronous updating: Hommes, Huang and Wang 2005; Diks and van der Weide 2005), a cost on the demanding predictor (Brock and Hommes 1997), determinacy with a rational fraction (Branch and McGough 2009; Massaro 2013).
- Read and confront: Beaudry, Carter and Lahiri (NBER WP 31741) on looking through and pivoting; Huh and Lansing (2000); Bomfim and Rudebusch (2000).

## F3. Timing against the 2021 evidence

**Tested and rejected: a reconsideration rate that rises with the size of the miss.** The draft's Section 7 says this "would bring the two together". It does not. Root mean squared error of the model's formula for the household median in 2021 to 2023, level fixed on 1992 to 2019 (the draft's test):

| Reconsideration rate | Error | Model peak (survey 5.3) |
|---|---|---|
| A tenth (baseline) | 0.74 | 6.9 |
| A fifth | 1.41 | 8.9 |
| Doubles when inflation over the last year is above 4 percent (Pfäuti's estimate) | 1.41 | 8.9 |
| Scales with the squared miss over the attention cost | 3.02 | 11.3 |
| Survey's own last value | 0.53 | |

Households never passed more than about 40 percent of the excess into expectations at the peak, so any faster switching overshoots. The sentence proposing this extension should go.

**What the quarter-by-quarter comparison shows instead.** The baseline is about one point too low in the second quarter of 2021 (3.03 against 4.07) and within half a point in most later quarters (5.06 against 5.07 in 2022Q1, 4.80 against 4.77 in 2022Q4), with one miss of two points in 2022Q3 that comes from passing a single quarter of consumer prices through. The draft's ratio statistic (0.69 falling to 0.24 while the model's weight rises) divides by inflation over four quarters while the model uses the last quarter, so it overstates the failure. The report's F3 took the draft's reading at face value on this point.

**Proposal.**
1. Test the model's own object. The average expectation includes the rational third. With professionals standing in for them (weight 0.35), the error is 0.66 and the model peak 5.9 against 5.3; with no rational agents 0.74 and 6.9. The onset miss of about one point in 2021Q2 stays under every weight and should be reported as the failure it is.
2. Report the median for what it is in the model (a step: the target while 0.65 times the share exceeds one half), or use the mean; the model's formula fits the survey mean worse (1.34 to 1.57).
3. Put "wait a year" beside 2021 in the text. By the model's own learner the share was 0.79 to 0.88 through 2021Q3, 0.57 by 2022Q2 and between 0.40 and 0.53 from 2023 through 2024.
4. Keep, as evidence against: pass-through that does not depend on the state after 1992 (0.28, 0.32, 0.30), and a share that averages 0.70 in 1992 to 2019 where Section 4.1 has it at 0.90 or more.
5. Fallback if the section still reads as a rejection: state the Section 5 results by level of credibility, with the fixed-share rows added to Table 8.
