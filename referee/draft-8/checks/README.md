# Scripts behind the referee report on draft 8

Written for the referee pass of 13 December 2026 on branch claude/project-thread-qvnx2c at 8fff2e9.
Nothing in the repository was changed. In each script replace `REPO` with the path of a checkout
of that commit (after `python code/run_all.py`), then run with Python 3.

- band.py: share on the target rule at steady inflation under the smooth choice rule of the calibration (R1).
- multi.py: the perfect-foresight fixed point from four different starting guesses (R5).
- robust.py: waiting by shock size; frozen share against switching; sensitivity to eta, k, epsilon, lambda, kappa (F3, R2, R7).
- passive.py, passive2.py: passive policy rules in the full model with a moving share (F2).
- evid.py: extra benchmarks, Diebold-Mariano statistics and sub-period errors for the survey test (F4).
