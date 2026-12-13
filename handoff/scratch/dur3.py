import sys
sys.path.insert(0,'code/simulations/section_4_rebuild')
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import time_away as ta
P, PS, H = ta.P, ta.PS, ta.H
for T in (4, 8, 12, 14, 16, 18, 20, 30, 40):
    hist = [PS + 0.0025*(j+1) for j in range(T)]
    line = []
    need = None
    for phi in (1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
        p = dict(P); p['phi_pi'] = phi
        r = ta.after(hist, 'trend', p)
        ok = r['converged'] and r['back'] < H-1
        line.append(f"{phi}:{'Y' if ok else 'n'}({r['back']},{r['cum_y']:.1f},{r['peak']:.0f})")
    print(T, ' '.join(line))
