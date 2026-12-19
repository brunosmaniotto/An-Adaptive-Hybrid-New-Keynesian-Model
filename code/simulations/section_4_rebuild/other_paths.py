"""Is the path back to the target the only one?

The algorithm of the paper iterates on the path of the shares, so it can only
reach a path that is stable under that iteration, and it returns one path. This
script asks a different question of the same model: from a given starting
point, how many paths satisfy every equilibrium condition and end at the
target? It stacks the conditions of all quarters into one system and solves it
by Newton's method from many starting guesses.

The experiment is the one behind the last columns of the table of second
steady states. Inflation has been held x points above the target until the
share has settled, and every shock is then removed. x is a multiple of the
distance of the second steady state. For each rule, rate of reconsideration
and rational share the script reports every distinct path back that it finds.

The stacked system is a second coding of the model. Every path it finds is
checked against the solver of the paper: the shares implied by the path are
passed to solver._path_solve, which must return the same inflation.

Run from the project root:
    python code/simulations/section_4_rebuild/other_paths.py
Writes output/simulations/section_4_rebuild/other_paths.csv
"""
import sys
import math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params          # noqa: E402
import solver as S                                  # noqa: E402

P0 = get_default_params()
PS, EPS, G, K = P0['pi_star'], P0['epsilon'], P0['gamma'], P0['k']
BETA, KAPPA, SIGMA, PHI_Y = P0['beta'], P0['kappa'], P0['sigma'], P0['phi_y']
REST = 1.0 / (1.0 + math.exp(-G * EPS))
H = 160
MULTS = (0.5, 0.9, 1.0, 1.05, 1.10, 1.15, 1.2, 1.5, 2.0, 3.0, 5.0)
# (label, response to inflation, share reconsidering, rational share)
CASES = (('baseline', 0.0, 0.10, 0.35), ('coefficient 0.5', 0.5, 0.10, 0.35), ('coefficient 0.9', 0.9, 0.10, 0.35),
         ('one in twenty', 0.0, 0.05, 0.35), ('one in five', 0.0, 0.20, 0.35), ('no rational agents', 0.0, 0.10, 0.0))
SWING = 0.25          # a path that goes more than this many points below the target is not a direct return


def second(phi, lam):
    """Distance of the second steady state in points, and the share on the target there."""
    B = (phi + PHI_Y / KAPPA) / (1 + BETA * PHI_Y / KAPPA)
    th = (1 - B) / (1 - lam)
    return 400 * math.sqrt(EPS / K * (1 + math.log((1 - th) / th) / (G * EPS))), th


def learner_at(x, eta):
    lr = S.WindowLearner(K, eta, EPS, PS, G, REST)
    lr.seed(PS + x / 400.0)
    for _ in range(400):
        lr.update(PS + x / 400.0)
    return lr


def shares(pi, pi0, th0, eta):
    """Shares at the end of quarters 1..H implied by inflation in quarters 1..H."""
    full = np.concatenate([np.full(K + 1, pi0), pi])
    et = np.cumsum((full - PS) ** 2)
    el = np.cumsum(np.concatenate([[0.0], np.diff(full) ** 2]))
    idx = np.arange(K + 1, len(full))
    x = np.clip(G * ((et[idx] - et[idx - K]) - (el[idx] - el[idx - K]) - EPS), -50.0, 50.0)
    p = 1.0 / (1.0 + np.exp(x))
    return lfilter([eta], [1.0, -(1.0 - eta)], p, zi=[(1.0 - eta) * th0])[0]


def residuals(z, pi0, th0, phi, eta, lam):
    """Phillips curve and demand equation of every quarter, in points at an annual rate.
    After the horizon inflation is at the target and the output gap is zero."""
    pi, y = z[:H], z[H:]
    th = shares(pi, pi0, th0, eta)
    th_lag = np.concatenate([[th0], th[:-1]])
    pi_lag = np.concatenate([[pi0], pi[:-1]])
    pi_next = np.concatenate([pi[1:], [PS]])
    y_next = np.concatenate([y[1:], [0.0]])
    ebar = lam * pi_next + (1 - lam) * (th_lag * PS + (1 - th_lag) * pi_lag)
    gap = PS + phi * (pi - PS) + PHI_Y * y          # policy rate less the natural rate
    f1 = pi - (1 - BETA) * PS - BETA * ebar - KAPPA * y
    f2 = y - y_next + SIGMA * (gap - ebar)
    return 400.0 * np.concatenate([f1, f2])


def newton(z0, f, max_iter=80, tol=1e-10):
    z = np.array(z0, float)
    with np.errstate(all='ignore'):
        f0 = f(z)
        for _ in range(max_iter):
            res = np.max(np.abs(f0))
            if not np.isfinite(res):
                return z, False
            if res < tol:
                break
            J = np.empty((len(z), len(z)))
            for j in range(len(z)):
                zz = z.copy(); zz[j] += 1e-8
                J[:, j] = (f(zz) - f0) / 1e-8
            try:
                step = np.linalg.solve(J, -f0)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(J, -f0, rcond=None)[0]
            s, n0 = 1.0, np.sum(f0 ** 2)
            while s > 1e-6:
                f1 = f(z + s * step)
                if np.all(np.isfinite(f1)) and np.sum(f1 ** 2) < n0:
                    break
                s *= 0.5
            else:
                return z, False
            z, f0 = z + s * step, f1
        return z, bool(np.max(np.abs(f0)) < 1e-8)


def guesses(x):
    """Starting paths for inflation, as gaps from the target in points; output starts at zero."""
    t = np.arange(1, H + 1)
    out = [('linear %d' % n, x * np.clip(1 - t / n, 0, 1)) for n in (8, 20, 60)]
    out += [('geometric %d' % n, x * (1 - 1.0 / n) ** t) for n in (10, 40)]
    out.append(('jump', np.zeros(H)))
    out.append(('stay 20', x * np.clip(2 - t / 20, 0, 1)))
    for low in (1.0, 2.5):                    # through the target to the other side, and back
        g = np.where(t <= 10, x - (x + low) * t / 10, np.where(t <= 30, -low, -low * np.clip(1 - (t - 30) / 20, 0, 1)))
        out.append(('below %g' % low, g))
    return out


def solver_gap(pi, pi0, lr0, phi, lam):
    """The same path in the solver of the paper: shares implied by the path, then its linear solve."""
    P = dict(beta=BETA, kappa=KAPPA, sigma=SIGMA, lam=lam, pi_star=PS, rn_bar=P0['rn_bar'],
             zlb=False, kappa_tight=None, y_kink=0.0, start_guess=None)
    coef, L = [lr0.coeffs()], lr0.copy()
    for s in range(H - 1):
        L.update(pi[s]); coef.append(L.coeffs())
    pi2, _ = S._path_solve(coef, pi0, pi0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, [phi] * H, [PHI_Y] * H, P)
    return 400 * float(np.abs(np.array(pi2) - pi).max())


def run_case(case):
    label, phi, eta, lam = case
    d, th_second = second(phi, lam)
    rows, prev = [], []
    for mult in MULTS:
        x = mult * d
        lr0 = learner_at(x, eta)
        pi0, th0 = PS + x / 400.0, lr0.theta
        f = lambda z: residuals(z, pi0, th0, phi, eta, lam)        # noqa: E731
        starts = [(name, np.concatenate([PS + g / 400.0, np.zeros(H)])) for name, g in guesses(x)]
        starts += [('previous miss', w) for w in prev]
        found = []
        for name, z0 in starts:
            z, ok = newton(z0, f)
            if not ok or np.max(np.abs(400 * (z[H - 20:H] - PS))) > 1e-3:
                continue
            if not any(np.max(np.abs(400 * (z[:H] - w[:H]))) < 1e-6 for w in found):
                found.append(z)
        prev = list(found)
        # the path that the algorithm of the paper returns, if it returns one
        p = dict(P0); p['phi_pi'] = phi; p['lambda_fire'] = lam
        with np.errstate(all='ignore'):
            r = S.solve(p, H + 1, learner=learner_at(x, eta), pi0=pi0, seed=False, horizon=300)
        alg_ok = bool(r.converged and np.all(np.isfinite(r.pi)) and abs(400 * (r.pi[-1] - PS)) < 0.05)
        base = dict(case=label, phi_pi=phi, eta=eta, rational_share=lam, second_distance=d, second_share=th_second,
                    multiple=mult, miss_points=x, share_at_start=th0, starts=len(starts), paths=len(found),
                    algorithm_finds_path=alg_ok)
        if not found:
            rows.append(dict(base, path=0))
        found.sort(key=lambda z: int((np.abs(400 * (z[:H] - PS)) >= 0.5).sum()))
        for j, z in enumerate(found, 1):
            pi, y = z[:H], z[H:]
            gap = 400 * (pi - PS)
            away = np.where(np.abs(gap) >= 0.5)[0]
            rows.append(dict(base, path=j, quarters_back=int(away[-1] + 2) if len(away) else 1,
                             highest_gap=float(gap.max()), lowest_gap=float(gap.min()),
                             lowest_share=float(shares(pi, pi0, th0, eta).min()),
                             output_gap_sum=float(100 * y.sum() / 4),
                             direct=bool(gap.min() > -SWING),
                             is_algorithm_path=bool(alg_ok and np.max(np.abs(400 * (r.pi[1:] - pi))) < 1e-5),
                             solver_gap=solver_gap(pi, pi0, lr0, phi, lam)))
    return rows


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=min(6, len(CASES))) as ex:
        rows = [r for part in ex.map(run_case, CASES) for r in part]
    D = pd.DataFrame(rows)
    D['horizon'] = H
    # every path found is a path of the paper's solver too
    assert D.solver_gap.dropna().max() < 1e-6, D.solver_gap.max()
    out = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
    out.mkdir(parents=True, exist_ok=True)
    D.to_csv(out / 'other_paths.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400)
    print(D[['case', 'multiple', 'miss_points', 'share_at_start', 'paths', 'path', 'quarters_back', 'highest_gap',
             'lowest_gap', 'lowest_share', 'direct', 'is_algorithm_path', 'algorithm_finds_path', 'solver_gap']]
          .round(3).to_string(index=False))
