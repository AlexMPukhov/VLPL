#!/usr/bin/env python3
"""Common initial particles of a beam-beam IP for GUINEA-PIG and VLPL (bench/beam_beam/README.md).

Gaussian bunches at the waist (time of the collision t_c: bunch centres at the IP), uncorrelated x-x', y-y', no energy
spread. Writes
  electron.ini, positron.ini : GUINEA-PIG load_beam = 3 (E [GeV] x y z [um] x' y' [urad]), at t_c
  beam_e.h5, beam_p.h5       : openPMD 1.1 for VLPL species.file, the transverse positions drifted back by the distance
                               d (the bunch centre at -d / +d from the IP at the start of the VLPL run): r(t0) = r(t_c) - r' d;
                               file axes (x, y, z) = GUINEA-PIG (x, y, z), z the beam's direction of motion (the
                               positron's file z and p_z reversed, so that VLPL places it moving along -x).
Usage: gen_beams.py --n 1e6 --N 5e9 --E 5000 --epsx 0.66e-6 --epsy 0.02e-6 --betx 5e-3 --bety 1e-4 --sigz 5e-6
                    --d 20e-6 --seed 1 --out DIR
"""
import argparse, os
import numpy as np
import h5py

ME, C, QE, MEC2_GEV = 9.1093837015e-31, 299792458.0, 1.602176634e-19, 0.51099895000e-3

def write_openpmd(fn, x, y, z, px, py, pz, w, q):
    with h5py.File(fn, "w") as f:
        f.attrs["openPMD"] = np.bytes_("1.1.0"); f.attrs["openPMDextension"] = np.uint32(0)
        f.attrs["basePath"] = np.bytes_("/data/%T/"); f.attrs["particlesPath"] = np.bytes_("particles/")
        f.attrs["iterationEncoding"] = np.bytes_("groupBased"); f.attrs["iterationFormat"] = np.bytes_("/data/%T/")
        g = f.create_group("data/0/particles/" + ("electrons" if q < 0 else "positrons"))
        for name, comps, unit in (("position", (x, y, z), 1.0), ("momentum", (px, py, pz), ME * C)):
            r = g.create_group(name)
            r.attrs["macroWeighted"] = np.uint32(0); r.attrs["weightingPower"] = 0.0
            for a, v in zip("xyz", comps):
                ds = r.create_dataset(a, data=v)
                ds.attrs["unitSI"] = unit
        ds = g.create_dataset("weighting", data=w); ds.attrs["unitSI"] = 1.0
        for name, val in (("charge", q * QE), ("mass", ME)):
            r = g.create_group(name); r.attrs["value"] = val; r.attrs["unitSI"] = 1.0; r.attrs["shape"] = np.array([len(x)], np.uint64)

def main():
    p = argparse.ArgumentParser()
    for k, v in (("n", 1e6), ("N", 5e9), ("E", 5000.0), ("epsx", 0.66e-6), ("epsy", 0.02e-6), ("betx", 5e-3),
                 ("bety", 1e-4), ("sigz", 5e-6), ("d", 20e-6), ("seed", 1)):
        p.add_argument("--" + k, type=float, default=v)
    p.add_argument("--out", default=".")
    a = p.parse_args()
    n = int(a.n); g = a.E / MEC2_GEV
    sx, sy = np.sqrt(a.epsx * a.betx / g), np.sqrt(a.epsy * a.bety / g)
    sxp, syp = a.epsx / (g * sx), a.epsy / (g * sy)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(int(a.seed))
    for name, q in (("electron", -1), ("positron", +1)):
        x, y, z = rng.normal(0, sx, n), rng.normal(0, sy, n), rng.normal(0, a.sigz, n)
        xp, yp = rng.normal(0, sxp, n), rng.normal(0, syp, n)
        E = np.full(n, a.E)
        np.savetxt(os.path.join(a.out, name + ".ini"), np.column_stack([E, x * 1e6, y * 1e6, z * 1e6, xp * 1e6, yp * 1e6]),
                   fmt="%.10g")
        pz = np.sqrt(g * g - 1) / np.sqrt(1 + xp * xp + yp * yp)      # u along the motion, |u| = sqrt(g^2 - 1)
        s = 1.0 if q < 0 else -1.0                                    # positron: moving along -z of the file
        write_openpmd(os.path.join(a.out, "beam_" + name[0] + ".h5"), x - xp * a.d, y - yp * a.d, s * z,
                      pz * xp, pz * yp, s * pz, np.full(n, a.N / n), q)
    with open(os.path.join(a.out, "beams.txt"), "w") as f:
        f.write(f"gamma {g:.10g}\nsigma_x {sx:.10g} m\nsigma_y {sy:.10g} m\nsigma_xp {sxp:.6g}\nsigma_yp {syp:.6g}\n"
                f"sigma_z {a.sigz:.6g} m\nN {a.N:.6g}\nmacro {n}\nd {a.d:.6g} m\nseed {int(a.seed)}\n")
    print(open(os.path.join(a.out, "beams.txt")).read())

if __name__ == "__main__":
    main()
