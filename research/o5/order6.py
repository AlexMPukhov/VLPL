# The seven-cell closure (numerics.closure = order6, docs/specs/overdense.md "order6") on the 2D matrix of the scheme (closure2d.py):
#   g = A (1 + 4/3 s + 71/45 s^2 + Q (2/3 + 17/15 s) + 17/45 Q^2),  s = sin^2(kx D/2), q = D^2 lam/4, Q = min(q A, 1),
#   A = (true ky^2) / lam.
# Printed: spectral radius and transient growth max_n ||G^n|| (n <= 200) over the Brillouin zone against o5, and the relative phase
# error w/(c k) - 1 of harmonics. The dispersion relation is that of the scheme (its matrix), not the formula above.
import sys
import numpy as np
sys.path.insert(0, ".")
import closure2d as c2
src = open("closure2d.py").read()
assert "C = lambda f: Cx(Cy(f))" in src
src = src.replace("C = lambda f: Cx(Cy(f))", "C = lambda f: f * _gfac").split('if __name__ == "__main__":')[0]
c2._gfac = 1.0
exec(compile(src, "closure2d_patched", "exec"), c2.__dict__)

def g_of(kind, D, h, kx, ky):
    s, lam = np.sin(kx * D / 2) ** 2, (2 / h * np.sin(ky * h / 2)) ** 2
    if lam < 1e-30: return 1.0 + (4 / 3 * s + (71 / 45 * s * s if kind == "order6" else 0) if kind != "box" else 0)
    if kind == "box": return 1.0
    q = D * D * lam / 4
    if kind == "o5": return (1 + 4 / 3 * s) * (1 + 2 / 3 * min(q, 1) + h * h * lam / 12)
    A = ky * ky / lam
    Q = min(q * A, 1.0)
    return A * (1 + 4 / 3 * s + 71 / 45 * s * s + Q * (2 / 3 + 17 / 15 * s) + 17 / 45 * Q * Q)

def make(D, h, kind):
    G0 = c2.make(D, h, 0, 0)
    def G(kx, ky):
        c2._gfac = g_of(kind, D, h, kx, ky)
        return G0(kx, ky)
    return G

if __name__ == "__main__":
    nk = 25
    what = sys.argv[1:] or ["3.2", "1.0", "0.5", "0.2", "0.1", "phase"]      # dy / dx of the stability scan, phase: the table of phase errors
    for hyo in [float(w) for w in what if w != "phase"]:
        for kind in ("box", "o5", "order6"):
            G = make(1.0, hyo, kind)
            M = np.array([G(kx, ky) for kx in np.linspace(0, np.pi, nk) for ky in np.linspace(0, np.pi / hyo, nk)])
            rho = np.abs(np.linalg.eigvals(M)).max()
            P, grow = np.broadcast_to(np.eye(6), M.shape).astype(complex), 1.0
            for _ in range(200):
                P = M @ P
                grow = max(grow, np.linalg.norm(P, 2, axis=(1, 2)).max())
            print("dy = %.1f dx  %-7s max |eig| - 1 = %+.1e   transient growth of the fields %6.3f (energy %6.2f)" % (hyo, kind, rho - 1, grow, grow ** 2), flush=True)
    for cells in (128, 32) if "phase" in what else ():
        D = 1.0 / cells
        for hyo in (3.2, 1.0):
            print("dx = lambda0/%d, dy = %.1f dx: relative phase error w/(c k) - 1\n    N theta %11s%11s%11s" % (cells, hyo, "box", "o5", "order6"))
            for N in ((7, 15, 30) if cells == 128 else (1, 3, 5)):
                K = 2 * np.pi * N
                for th in (0.2, 0.4, 0.6):
                    kx, ky = K * np.cos(th), K * np.sin(th)
                    print("   %2d  %.1f " % (N, th) + "".join("%+11.2e" % (c2.omega(make(D, hyo * D, k), kx, ky, D)[0] / K - 1) for k in ("box", "o5", "order6")), flush=True)
