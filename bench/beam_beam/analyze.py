#!/usr/bin/env python3
"""VLPL vs GUINEA-PIG at the IP (bench/beam_beam/README.md): the same quantities from both codes' final particles.

  analyze.py --vlpl OUT_DIR [--step N] --gp GP_DIR [--N 5e9] [--E 5000]

VLPL: OUT_DIR/particles/{eb,pb}_out_<step>_r*.bin (x y z ux uy uz w, code units; meta.txt), lumi_lumi.txt, qed.txt,
      qed_pairs.txt; axes: x beam, y horizontal (GUINEA-PIG x), z vertical (GUINEA-PIG y).
GUINEA-PIG: GP_DIR/beam1.dat, beam2.dat (E [GeV], x y [um], z [um], x' y' [urad]), coh1.dat, coh2.dat (coherent pair particles,
      E < 0 marks the charge opposite to the beam), acc.out (lumi_ee, lumi_ee_high, upsmax, de, coherent.sum).
Angles in urad: x' = horizontal, y' = vertical. Emittances: the rms of (r, r') of the particles as written, normalized with the
mean gamma (eps_n = <gamma> sqrt(<dr^2><dr'^2> - <dr dr'>^2)), all particles and those above 0.5 E0.
"""
import argparse, glob, os, re
import numpy as np

MEC2 = 0.51099895e-3   # GeV

def stats(E, xp, yp, x, y, E0, w=None):
    w = np.ones_like(E) if w is None else w
    out = {}
    for tag, sel in (("all", np.ones_like(E, bool)), ("E>0.5E0", E > 0.5 * E0)):
        ww = w[sel]; W = ww.sum()
        m = lambda a: (ww * a[sel]).sum() / W
        g = m(E / MEC2)
        res = {"frac": W / w.sum(), "E_mean": m(E), "dE": E0 - m(E)}
        for nm, r, rp in (("x", x, xp), ("y", y, yp)):
            dr, drp = r[sel] - m(r), rp[sel] - m(rp)
            s11, s22, s12 = (ww * dr * dr).sum() / W, (ww * drp * drp).sum() / W, (ww * dr * drp).sum() / W
            res["sig_" + nm + "p"] = np.sqrt(s22)                                  # urad
            res["eps_n" + nm] = g * np.sqrt(max(s11 * s22 - s12 * s12, 0)) * 1e-6  # um (r in um, r' in urad)
        out[tag] = res
    return out

def vlpl(d, step, E0):
    meta = dict(l.split(None, 1) for l in open(os.path.join(d, "particles", "meta.txt")) if " " in l)
    um = float(meta["length_um"])
    res = {}
    for sp in ("eb", "pb"):
        fs = sorted(glob.glob(os.path.join(d, "particles", f"{sp}_out_{step:06d}_r*.bin")))
        a = np.concatenate([np.fromfile(f).reshape(-1, 7) for f in fs])
        x, y, z, ux, uy, uz, w = a.T
        g = np.sqrt(1 + ux * ux + uy * uy + uz * uz)
        res[sp] = stats(g * MEC2, uy / np.abs(ux) * 1e6, uz / np.abs(ux) * 1e6, y * um, z * um, E0, w)
        res[sp]["n_macro"] = len(x)
    L = [l.split() for l in open(os.path.join(d, "lumi_lumi.txt")) if not l.startswith("#")]
    res["L"], res["L99"], res["L80"] = (float(L[-1][k]) for k in (3, 4, 5))
    return res

def gp(d, E0):
    res = {}
    acc = open(os.path.join(d, "acc.out")).read()
    num = lambda k: float(re.search(k + r"\s*=\s*([-0-9.eE+]+)", acc).group(1))
    for i in (1, 2):
        a = np.loadtxt(os.path.join(d, f"beam{i}.dat"))
        E, x, y, z, xp, yp = a.T
        res[f"beam{i}"] = stats(E, xp, yp, x, y, E0)
        res[f"beam{i}"]["n_macro"] = len(E)
    res["L"], res["L99"] = num("lumi_ee"), num("lumi_ee_high")
    res["upsmax"] = num("upsmax")
    for k in ("coherent.sum", "coherent.count", "coherent.total_energy"):
        if re.search(re.escape(k) + "=", acc): res[k] = num(re.escape(k))
    return res

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vlpl"); p.add_argument("--step", type=int, default=0); p.add_argument("--gp")
    p.add_argument("--E", type=float, default=5000.0)
    a = p.parse_args()
    if a.vlpl:
        st = a.step
        if not st:
            st = max(int(re.search(r"_(\d+)_r", f).group(1)) for f in glob.glob(os.path.join(a.vlpl, "particles", "eb_out_*_r*.bin")))
        print("VLPL", a.vlpl, "step", st)
        for k, v in vlpl(a.vlpl, st, a.E).items(): print(" ", k, v)
    if a.gp:
        print("GUINEA-PIG", a.gp)
        for k, v in gp(a.gp, a.E).items(): print(" ", k, v)

if __name__ == "__main__":
    main()
