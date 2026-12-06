#!/usr/bin/env python3
"""The checks at the hand-over hydro -> PIC (docs/specs/plasma_state.md, decision 130): the plasma state file against
the first openPMD output of the VLPL run that loaded it, with the same selections on both sides.

    python3 tools/plasma_state_check.py STATE.h5 out/openpmd/data_000000.h5 [--origin X0 [Y0 [Z0]]] [--round]
            [--species Al=Al,...] [--electrons electrons] [--rcut R] [--min-density N] [--strict]

  --origin    the deck's plasma_state.<axis>_origin in um (RZ: z_origin; cartesian: x_origin y_origin z_origin)
  --species   VLPL species = file species (default: the file's species under their own names)
  --rcut      radius (um) of the axis selection: the disk r < rcut (RZ), the strip |y - y0| < rcut (2D), the square
              (3D); default one transverse PIC cell
  --round     the deck used charge_states = round (the electron density then deviates from sum Zbar n_i: reported)
  --min-density  the deck's min_density (n_c): the file side is cut the same way
  --strict    exit 1 if a check fails (the test)

Checks (contract section 4):
  areal ion density on the axis and integrated over the box, per species          < 1 %
  areal electron density on the axis and integrated (mix: vs sum Zbar n_i)         < 1 %
  position of n_c on the axis (within one PIC cell) and the scale length there     < 2 %
  neutrality of the loaded state                                                    sum q w / sum |q| w < 1e-6
  energy (1/2) m u^2 per species: PIC vs the file at the particle positions        < 4 sigma of the sampling noise
  flow momentum m u_z per species                                                   < 4 sigma
  mean charge state per PIC cell vs the file at the particles (mix)                 < 1e-5
The integrals of the file are midpoint sums over 8 sub-points per PIC cell and axis of the multilinear interpolant,
which is what the loader samples.
"""
import argparse
import sys

import h5py
import numpy as np

C = 299792458.0
ME = 9.1093837015e-31
QE = 1.602176634e-19
EPS0 = 8.8541878128e-12
MC2_EV = 510998.95
K_EV = 11604.518


def s_(v):
    return v.decode() if isinstance(v, bytes) else str(v)


class State:
    """The plasma state file: records on one grid, multilinear interpolation (zero outside; inside the first radius the
    values there), coordinates in m."""

    def __init__(self, path):
        f = h5py.File(path, "r")
        base = s_(f.attrs.get("basePath", "/data/%T/"))
        mp = s_(f.attrs.get("meshesPath", "meshes/"))
        data = base.split("%T")[0]
        its = sorted(f[data].keys(), key=int)
        it = f[data + its[0]]
        self.it = it
        self.m = it[mp]
        first = [k for k in self.m if k.endswith("_density") and k != "e_density"]
        if not first:
            sys.exit(f"{path}: no <species>_density mesh")
        r0 = self.m[first[0]]
        self.lab = [s_(x) for x in r0.attrs["axisLabels"]]
        sp = np.asarray(r0.attrs["gridSpacing"], float)
        off = np.asarray(r0.attrs.get("gridGlobalOffset", np.zeros(len(self.lab))), float)
        gu = float(r0.attrs.get("gridUnitSI", 1.0))
        pos = np.asarray(r0.attrs.get("position", np.zeros(len(self.lab))), float)
        gc = [s_(x) for x in r0.attrs["gridCoordinates"]] if "gridCoordinates" in r0.attrs else [""] * len(self.lab)
        if s_(r0.attrs.get("dataOrder", "C")) == "F":
            self.lab, sp, off, pos, gc = self.lab[::-1], sp[::-1], off[::-1], pos[::-1], gc[::-1]
        self.x = []
        for k, n in enumerate(r0.shape):
            if gc[k]:
                self.x.append((off[k] + f[gc[k]][()]) * gu)
            else:
                self.x.append((off[k] + (np.arange(n) + pos[k]) * sp[k]) * gu)
        self.species = [k[:-len("_density")] for k in first]

    def rec(self, name):
        d = self.m[name]
        return d[()].astype(float) * float(d.attrs.get("unitSI", 1.0))

    def has(self, name):
        return name in self.m

    def interp(self, v, q):
        """v: data array; q: dict label -> coordinates (m), same shape; returns the interpolated values."""
        shape = np.shape(next(iter(q.values())))
        idx, wts, inside = [], [], np.ones(shape, bool)
        for k, l in enumerate(self.lab):
            x = self.x[k]
            c = np.asarray(q[l], float)
            if l == "r":
                c = np.maximum(c, x[0])
            inside &= (c >= x[0]) & (c <= x[-1])
            j = np.clip(np.searchsorted(x, c, side="right") - 1, 0, len(x) - 2)
            t = np.clip((c - x[j]) / (x[j + 1] - x[j]), 0, 1)
            idx.append(j)
            wts.append(t)
        out = np.zeros(shape)
        na = len(self.lab)
        for m in range(1 << na):
            w = np.ones(shape)
            ii = []
            for k in range(na):
                b = (m >> k) & 1
                ii.append(idx[k] + b)
                w = w * (wts[k] if b else 1 - wts[k])
            out += w * v[tuple(ii)]
        return np.where(inside, out, 0.0)


class Pic:
    """The first output of VLPL: geometry from the rho / E mesh, particles per species."""

    def __init__(self, path):
        f = h5py.File(path, "r")
        it = f["data"][sorted(f["data"].keys(), key=int)[0]]
        self.f = f
        self.it = it
        mesh = None
        for k in ("rho", "E"):
            if k in it["meshes"]:
                mesh = it["meshes"][k]
                break
        if mesh is None:
            sys.exit(f"{path}: needs a field mesh (output.openpmd_fields with rho or E) for the box")
        comp = mesh if isinstance(mesh, h5py.Dataset) else mesh[list(mesh.keys())[0]]
        g = s_(mesh.attrs["geometry"])
        gu = float(mesh.attrs["gridUnitSI"])
        sp = np.asarray(mesh.attrs["gridSpacing"], float) * gu
        off = np.asarray(mesh.attrs["gridGlobalOffset"], float) * gu
        if g == "thetaMode":
            self.geo = "rz"
            nr, nz = comp.shape[-2], comp.shape[-1]
            self.h = {"z": sp[1], "r": sp[0]}
            self.box = {"z": (off[1], off[1] + nz * sp[1]), "r": (0.0, nr * sp[0])}
            if "rippic_r_nodes" in mesh.attrs:
                sys.exit("stretched radial grid: not supported by this script")
        else:
            nz, ny, nx = comp.shape
            self.geo = "2d" if nz == 1 else "3d"
            self.h = {"x": sp[2], "y": sp[1], "z": sp[0]}
            self.box = {"x": (off[2], off[2] + nx * sp[2]), "y": (off[1], off[1] + ny * sp[1]), "z": (off[0], off[0] + nz * sp[0])}
        self.lam = None

    def species(self, name):
        p = self.it["particles"][name]

        def rec(r, c=None):
            o = p[r] if c is None else p[r][c]
            if "value" in o.attrs:
                n = int(np.prod(o.attrs["shape"]))
                return np.full(n, float(o.attrs["value"])) * float(o.attrs.get("unitSI", 1.0))
            return o[()].astype(float) * float(o.attrs.get("unitSI", 1.0))
        P = {a: rec("position", a) + rec("positionOffset", a) for a in "xyz"}
        u = {a: p["momentum"][a][()].astype(float) for a in "xyz"}      # code units: u = gamma v / c
        w = p["weighting"][()].astype(float)
        q = rec("charge") / QE
        m = rec("mass") / ME
        Z = p["charge_state"][()].astype(float) if "charge_state" in p else None
        if Z is not None:
            q = q * Z
        if self.geo == "rz":                                        # openPMD x, y transverse, z the axis
            pos = {"z": P["z"], "r": np.hypot(P["x"], P["y"]), "x": P["x"], "y": P["y"]}
            uz, ur = u["z"], (u["x"] * P["x"] + u["y"] * P["y"]) / np.maximum(np.hypot(P["x"], P["y"]), 1e-300)
            U = {"z": uz, "r": ur, "all": u}
        else:
            pos = {"x": P["x"], "y": P["y"], "z": P["z"]}
            U = {"z": u["x"], "all": u}
        return dict(pos=pos, u=U, w=w, q=q, m=m, Z=Z)


def run(a):
    S = State(a.state)
    P = Pic(a.output)
    nc_lam = s_(S.it.attrs.get("laserWavelength", "")) if "laserWavelength" in S.it.attrs else None
    lam = a.lambda0 * 1e-6
    om = 2 * np.pi * C / lam
    nc = EPS0 * ME * om ** 2 / QE ** 2
    o = [x * 1e-6 for x in a.origin] + [0.0] * (3 - len(a.origin))
    smap = dict(x.split("=") for x in a.species.split(",")) if a.species else {s: s for s in S.species}
    ions = list(smap.items())
    geo = P.geo
    res, ok = [], True

    def rep(name, val, lim, passed, note=""):
        nonlocal ok
        ok = ok and passed
        res.append(f"  {'ok  ' if passed else 'FAIL'} {name:58s} {val:>14s}   {lim}{('  ' + note) if note else ''}")

    # the file at run points: run coordinates (m) -> file coordinates
    def fileq(pt):
        if geo == "rz":
            return {"z": pt["z"] - o[0], "r": pt["r"]}
        q = {"z": pt["x"] - o[0], "x": pt["y"] - o[1]}
        if geo == "3d":
            q["y"] = pt["z"] - o[2]
        return q

    dens = {fs: S.rec(fs + "_density") for _, fs in ions}
    zbar = {fs: S.rec(fs + "_charge_state") for _, fs in ions}
    Te, Ti = S.rec("T_e") / K_EV, S.rec("T_i") / K_EV
    vel = {}
    if "velocity" in S.m:
        for c in S.m["velocity"]:
            d = S.m["velocity"][c]
            vel[c] = d[()].astype(float) * float(d.attrs.get("unitSI", 1.0)) / C
    znuc = {fs: float(S.it.attrs.get(fs + "_nuclearCharge", 100)) for _, fs in ions}

    def zload(fs, zb):
        zb = np.clip(zb, 0, znuc[fs])
        return np.floor(zb + 0.5) if a.round else zb

    # midpoint grid of the box: 8 sub-points per PIC cell along each axis (longitudinal and transverse)
    sub = a.sub
    if geo == "rz":
        z0, z1 = P.box["z"]; r0, r1 = P.box["r"]
        nz, nr = int(round((z1 - z0) / P.h["z"])) * sub, int(round((r1 - r0) / P.h["r"])) * sub
        zc = z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz
        rc = r0 + (np.arange(nr) + 0.5) * (r1 - r0) / nr
        Zg, Rg = np.meshgrid(zc, rc, indexing="ij")
        dV = 2 * np.pi * Rg * (z1 - z0) / nz * (r1 - r0) / nr
        grid = {"z": Zg, "r": Rg}
        axis_sel = Rg < (a.rcut * 1e-6 if a.rcut else P.h["r"])
        area = np.pi * (a.rcut * 1e-6 if a.rcut else P.h["r"]) ** 2
        zline, dzl = zc, (z1 - z0) / nz
        slab = 1.0
    else:
        ax_ = ["x", "y"] + (["z"] if geo == "3d" else [])
        cs, ds = [], []
        for k in ax_:
            lo, hi = P.box[k]
            n = int(round((hi - lo) / P.h[k])) * sub
            cs.append(lo + (np.arange(n) + 0.5) * (hi - lo) / n)
            ds.append((hi - lo) / n)
        G = np.meshgrid(*cs, indexing="ij")
        grid = dict(zip(ax_, G))
        dV = np.prod(ds) * np.ones(G[0].shape)
        slab = P.h["z"] if geo == "2d" else 1.0
        dV = dV * slab
        rc_ = a.rcut * 1e-6 if a.rcut else P.h["y"]
        axis_sel = np.abs(grid["y"] - o[1]) < rc_
        area = 2 * rc_ * slab
        if geo == "3d":
            axis_sel &= np.abs(grid["z"] - o[2]) < rc_
            area = (2 * rc_) ** 2
        zline, dzl = cs[0], ds[0]
    Q = fileq(grid)
    ni_f = {fs: S.interp(dens[fs], Q) for _, fs in ions}
    zb_f = {fs: S.interp(zbar[fs], Q) for _, fs in ions}
    ne_f = sum(ni_f[fs] * zload(fs, zb_f[fs]) for _, fs in ions)
    ne_mix = sum(ni_f[fs] * np.clip(zb_f[fs], 0, znuc[fs]) for _, fs in ions)
    keep = ne_f >= a.min_density * nc if a.min_density > 0 else np.ones(ne_f.shape, bool)

    # PIC particles
    parts = {vs: P.species(vs) for vs, _ in ions}
    parts["e"] = P.species(a.electrons)

    def pic_axis(p):
        pos = p["pos"]
        if geo == "rz":
            sel = pos["r"] < (a.rcut * 1e-6 if a.rcut else P.h["r"])
            zz = pos["z"]
        else:
            rc_ = a.rcut * 1e-6 if a.rcut else P.h["y"]
            sel = np.abs(pos["y"] - o[1]) < rc_
            if geo == "3d":
                sel &= np.abs(pos["z"] - o[2]) < rc_
            zz = pos["x"]
        return sel, zz

    # 1. integrated and axis areal densities per ion species
    for vs, fs in ions:
        p = parts[vs]
        Nf = float(np.sum((ni_f[fs] * dV)[keep]))
        Np = float(np.sum(p["w"]))
        e = Np / Nf - 1 if Nf > 0 else 0.0
        rep(f"ions {vs}: number in the box, PIC / file - 1", f"{e:+.3e}", "< 1e-2", abs(e) < 1e-2,
            f"({Np:.6e} particles)")
        sel, _ = pic_axis(p)
        Af = float(np.sum((ni_f[fs] * dV)[keep & axis_sel])) / area
        Ap = float(np.sum(p["w"][sel])) / area
        e = Ap / Af - 1 if Af > 0 else 0.0
        rep(f"ions {vs}: areal density on the axis, PIC / file - 1", f"{e:+.3e}", "< 1e-2", abs(e) < 1e-2,
            f"({Ap:.6e} m^-2)")
    # 2. electrons
    pe = parts["e"]
    Nf = float(np.sum((ne_f * dV)[keep]))
    Np = float(np.sum(pe["w"]))
    e = Np / Nf - 1
    rep("electrons: number in the box, PIC / file sum Z n_i - 1", f"{e:+.3e}", "< 1e-2", abs(e) < 1e-2, f"({Np:.6e})")
    sel, ze = pic_axis(pe)
    Af = float(np.sum((ne_f * dV)[keep & axis_sel])) / area
    Ap = float(np.sum(pe["w"][sel])) / area
    e = Ap / Af - 1
    rep("electrons: areal density on the axis, PIC / file - 1", f"{e:+.3e}", "< 1e-2", abs(e) < 1e-2, f"({Ap:.6e} m^-2)")
    if a.round:
        Nm = float(np.sum((ne_mix * dV)[keep]))
        Am = float(np.sum((ne_mix * dV)[keep & axis_sel])) / area
        rep("round: electrons vs sum Zbar n_i (deviation, reported)", f"{Np / Nm - 1:+.3e}", "(report)", True,
            f"axis {Ap / Am - 1:+.3e}")
    if S.has("e_density"):
        neh = S.interp(S.rec("e_density"), Q)
        Nh = float(np.sum((neh * dV)[keep]))
        Ah = float(np.sum((neh * dV)[keep & axis_sel])) / area
        rep("hydro e_density vs sum Z n_i of the file (reported)", f"{Nh / Nf - 1:+.3e}", "(report)", True,
            f"axis {Ah / Af - 1:+.3e}")
    # 3. n_c and the scale length on the axis: density per PIC cell along z in the axis selection
    hz = P.h["z"] if geo == "rz" else P.h["x"]
    zlo = P.box["z"][0] if geo == "rz" else P.box["x"][0]
    nb = int(round(((P.box["z"][1] if geo == "rz" else P.box["x"][1]) - zlo) / hz))
    bins = zlo + np.arange(nb + 1) * hz
    ne_bin_p = np.histogram(ze[sel], bins=bins, weights=pe["w"][sel])[0] / (area * hz)
    fz = (ne_f * dV * (keep & axis_sel))
    fz = fz.reshape(fz.shape[0], -1).sum(axis=1)
    ne_bin_f = np.add.reduceat(fz, np.arange(0, len(fz), sub)) / (area * hz)

    def crossing(n):
        k = np.where(n >= 1.0 * nc)[0]
        if len(k) == 0 or k[0] == 0:
            return float("nan"), float("nan")
        i = k[0]
        t = (nc - n[i - 1]) / (n[i] - n[i - 1])
        zc_ = bins[i - 1] + (t + 0.5) * hz
        if i - 2 < 0 or i + 1 >= len(n) or min(n[i - 2], n[i + 1]) <= 0:
            return zc_, float("nan")
        g0 = (np.log(n[i]) - np.log(n[i - 2])) / (2 * hz)
        g1 = (np.log(n[i + 1]) - np.log(n[i - 1])) / (2 * hz)
        g = (1 - t) * g0 + t * g1
        return zc_, (1 / g if g > 0 else float("nan"))
    zp, Lp = crossing(ne_bin_p)
    zf, Lf = crossing(ne_bin_f)
    if np.isfinite(zp) and np.isfinite(zf):
        rep("position of n_c on the axis, PIC - file [PIC cells]", f"{(zp - zf) / hz:+.3f}", "< 1", abs(zp - zf) < hz,
            f"(z = {zp * 1e6:.4f} um)")
        if np.isfinite(Lp) and np.isfinite(Lf):
            rep("scale length at n_c, PIC / file - 1", f"{Lp / Lf - 1:+.3e}", "< 2e-2", abs(Lp / Lf - 1) < 2e-2,
                f"(L = {Lp * 1e6:.4f} um)")
    else:
        rep("n_c on the axis", "not reached", "", np.isfinite(zp) == np.isfinite(zf))
    # 4. neutrality
    qs = sum(float(np.sum(p["q"] * p["w"])) for p in parts.values())
    qa = sum(float(np.sum(np.abs(p["q"]) * p["w"])) for p in parts.values())
    rep("neutrality: sum q w / sum |q| w", f"{qs / qa:+.3e}", "< 1e-6", abs(qs / qa) < 1e-6)
    # 5. energies and flow per species: PIC against the file at the particle positions (sampling noise), and against
    # the file integral (quadrature)
    for key, (vs, fs) in [("e", (a.electrons, None))] + [(vs, (vs, fs)) for vs, fs in ions]:
        p = parts[key]
        T = S.interp(Te if fs is None else Ti, fileq(p["pos"])) / MC2_EV / p["m"]     # theta = T / m c^2 per particle
        qp = fileq(p["pos"])
        vz = S.interp(vel["z"], qp) if "z" in vel else 0 * T
        vt = S.interp(vel["r" if geo == "rz" else "x"], qp) if ("r" if geo == "rz" else "x") in vel else 0 * T
        vy = S.interp(vel["y"], qp) if geo == "3d" and "y" in vel else 0 * T
        g2 = 1 / (1 - vz ** 2 - vt ** 2 - vy ** 2)
        uf2 = g2 * (vz ** 2 + vt ** 2 + vy ** 2)
        ua = p["u"]["all"]
        u2 = ua["x"] ** 2 + ua["y"] ** 2 + ua["z"] ** 2
        mc2 = p["m"] * ME * C ** 2
        Kp = float(np.sum(p["w"] * 0.5 * u2 * mc2))
        expect = 0.5 * (3 * T + uf2)
        Ke = float(np.sum(p["w"] * expect * mc2))
        var = float(np.sum((p["w"] * mc2) ** 2 * 0.5 * (3 * T ** 2 + 2 * T * uf2)))   # Var(u^2 / 2) of the Gaussian
        sig = np.sqrt(var)
        rep(f"{vs}: energy m u^2/2, PIC - file at the particles [sigma]", f"{(Kp - Ke) / max(sig, 1e-300):+.2f}", "< 4",
            abs(Kp - Ke) < 4 * sig + 1e-12 * abs(Ke), f"(E = {Kp:.5e} J{'/m' if geo == '2d' else ''}, rel {Kp / Ke - 1:+.2e})")
        Pp = float(np.sum(p["w"] * p["u"]["z"] * mc2 / C))
        Pe = float(np.sum(p["w"] * np.sqrt(g2) * vz * mc2 / C))
        sp = np.sqrt(float(np.sum((p["w"] * mc2 / C) ** 2 * T)))
        rep(f"{vs}: flow momentum m u_z, PIC - file at the particles [sigma]", f"{(Pp - Pe) / max(sp, 1e-300):+.2f}",
            "< 4", abs(Pp - Pe) < 4 * sp + 1e-12 * abs(Pe), f"(P = {Pp:.5e})")
        # the file integral of the thermal energy (3/2) n T (reported: quadrature of the PIC points vs the fine grid)
        if fs is None:
            nfg, Tg = ne_f, S.interp(Te, Q)
        else:
            nfg, Tg = ni_f[fs], S.interp(Ti, Q)
        Eth = float(np.sum((1.5 * nfg * Tg * QE * dV)[keep]))
        rep(f"{vs}: thermal energy (3/2) int n T dV, file (reported)", f"{Eth:.5e}", "(report)", True,
            f"PIC (3/2) sum w theta m c^2 = {float(np.sum(p['w'] * 1.5 * T * mc2)):.5e}")
    # 6. charge state per PIC cell
    for vs, fs in ions:
        p = parts[vs]
        if p["Z"] is None:
            continue
        qp = fileq(p["pos"])
        zf_p = np.clip(S.interp(zbar[fs], qp), 0, znuc[fs])
        if geo == "rz":
            iz = np.floor((p["pos"]["z"] - P.box["z"][0]) / P.h["z"]).astype(int)
            ir = np.floor(p["pos"]["r"] / P.h["r"]).astype(int)
            cell = iz * 100000 + ir
        else:
            ix = np.floor((p["pos"]["x"] - P.box["x"][0]) / P.h["x"]).astype(int)
            iy = np.floor((p["pos"]["y"] - P.box["y"][0]) / P.h["y"]).astype(int)
            iz = np.floor((p["pos"]["z"] - P.box["z"][0]) / P.h["z"]).astype(int)
            cell = (ix * 100000 + iy) * 100000 + iz
        u_, inv = np.unique(cell, return_inverse=True)
        W = np.bincount(inv, p["w"])
        zp_c = np.bincount(inv, p["w"] * p["Z"]) / W
        zf_c = np.bincount(inv, p["w"] * zf_p) / W
        d = np.abs(zp_c - zf_c)
        if a.round:
            nem = np.bincount(inv, p["w"] * zf_p)
            ner = np.bincount(inv, p["w"] * p["Z"])
            rep(f"{vs} round: n_e of the ions per cell vs Zbar n_i, max |rel|", f"{np.max(np.abs(ner / nem - 1)):.3e}",
                "(report)", True, f"integrated {ner.sum() / nem.sum() - 1:+.3e}, max |Z - Zbar| {d.max():.3f}")
        else:
            rep(f"{vs} mix: mean charge state per cell vs the file, max |dZ|", f"{d.max():.2e}", "< 1e-5", d.max() < 1e-5,
                f"({len(W)} cells, <Z> = {np.sum(W * zp_c) / np.sum(W):.4f})")
    print(f"plasma state check: {a.state} -> {a.output} ({geo}, charge states {'round' if a.round else 'mix'})")
    print("\n".join(res))
    print("all checks passed" if ok else "SOME CHECKS FAILED")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("state")
    p.add_argument("output")
    p.add_argument("--origin", type=float, nargs="+", default=[0.0])
    p.add_argument("--lambda0", type=float, default=0.8, help="the run's lambda0 in um (n_c)")
    p.add_argument("--species", default="")
    p.add_argument("--electrons", default="electrons")
    p.add_argument("--rcut", type=float, default=0.0)
    p.add_argument("--round", action="store_true")
    p.add_argument("--min-density", type=float, default=0.0)
    p.add_argument("--sub", type=int, default=8)
    p.add_argument("--strict", action="store_true")
    a = p.parse_args()
    ok = run(a)
    sys.exit(0 if ok or not a.strict else 1)


if __name__ == "__main__":
    main()
