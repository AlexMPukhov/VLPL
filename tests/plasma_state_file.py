#!/usr/bin/env python3
"""Writes the plasma state files of tests/plasma_state.sh (docs/specs/plasma_state.md): a pre-expanded foil as a hydro
code would hand it over, in the openPMD layout of the contract. RZ (axes z, r) and Cartesian 2D (axes z, x).

    python3 tests/plasma_state_file.py <dir>

Foil: ion density n_s = 5 n_c for 0 <= z <= 0.5 um, an exponential front of scale length L = 0.25 um in front of the
surface z_s(t) = -0.4 um exp(-(t / 3 um)^2) (t = r or |x|), cut at 1e-4 n_s; aluminium with the mean charge state
Z = 3 + 5 (1 - n / n_s)^(1/2) (corona more ionized), plus a hydrogen contaminant (n_H = 0.2 n_s, Z_H = 1 - 0.3 n / n_s:
partly neutral); T_e = 50 + 450 (1 - n / n_s) eV, T_i = 0.3 T_e; flow v_z = -1.5e-3 c (1 - n / n_s), v_t = 1e-4 c t/um
(1 - n / n_s). The hydro electron density e_density = sum Z n_i (exact here). Laser history (group laserHistory): a Gaussian
pulse of 20 fs (intensity FWHM) at the focus z = 1 um, peak 1e18 W/cm^2 at 60 fs after the cut, waist 2 um.
"""
import os
import sys

import h5py
import numpy as np

C = 299792458.0
LAM = 0.8e-6
NC = 8.8541878128e-12 * 9.1093837015e-31 * (2 * np.pi * C / LAM) ** 2 / 1.602176634e-19 ** 2


def state(z, t):
    ns = 5.0
    zs = -0.4 * np.exp(-(t / 3.0) ** 2)
    n = np.where(z < zs, ns * np.exp((z - zs) / 0.25), np.where(z <= 0.5, ns, 0.0))
    n = np.where(n < 1e-4 * ns, 0.0, n)
    f = n / ns
    corona = np.where(n > 0, 1 - f, 0.0)
    out = {
        "Al_density": n * NC, "Al_charge_state": 3 + 5 * np.sqrt(np.maximum(1 - f, 0)),
        "H_density": 0.2 * n * NC, "H_charge_state": 1 - 0.3 * f,
        "T_e": 50 + 450 * corona, "vz": -1.5e-3 * C * corona, "vt": 1e-4 * C * t * corona,
    }
    out["T_i"] = 0.3 * out["T_e"]
    out["e_density"] = out["Al_density"] * out["Al_charge_state"] + out["H_density"] * out["H_charge_state"]
    return out


# laser history (group laserHistory): a Gaussian of intensity FWHM HFW at the focus, peak at HTP after the cut, on a floor
# of 1e-12; sampled every HFW / 100 (log-linear interpolation: 7e-5 of I); peak 1e18 W/cm^2, waist 2 um, focus 1 um
HFW, HTP, HIPK, HW0, HXF = 20e-15, 60e-15, 1e22, 2e-6, 1e-6


def history(it):
    t = np.arange(0.0, 200e-15 + 1e-21, HFW / 100)
    I = HIPK * (1e-12 + np.exp(-4 * np.log(2) * ((t - HTP) / HFW) ** 2))
    g = it.create_group("laserHistory")
    g.create_dataset("time", data=t).attrs["unitSI"] = 1.0
    g.create_dataset("intensity", data=I).attrs["unitSI"] = 1.0
    g.attrs.update(peakIntensity=HIPK, wavelength=LAM, waist=HW0, focus=HXF, timeToPeak=HTP, polarization="linear",
                   pulseModel="test: Gaussian")


def write(path, labels, axes):
    """axes: coordinates in um per data dimension (z first)."""
    G = np.meshgrid(*axes, indexing="ij")
    S = state(G[0], np.abs(G[1]))
    with h5py.File(path, "w") as f:
        for k, v in dict(openPMD="1.1.0", basePath="/data/%T/", meshesPath="meshes/", iterationEncoding="fileBased",
                         iterationFormat="state_%T.h5", software="tests/plasma_state_file.py").items():
            f.attrs[k] = v
        f.attrs["openPMDextension"] = np.uint32(0)
        it = f.create_group("data/0")
        it.attrs.update(time=0.0, dt=0.0, timeUnitSI=1.0, timeToPeak=2e-12, laserWavelength=LAM, species="Al,H")
        for s, el, a, zn in (("Al", "Al", 26.98, 13.0), ("H", "H", 1.008, 1.0)):
            it.attrs[s + "_element"] = el
            it.attrs[s + "_massNumber"] = a
            it.attrs[s + "_nuclearCharge"] = zn
        history(it)
        m = it.create_group("meshes")

        def attrs(o, ud, usi):
            o.attrs["geometry"] = "cartesian"
            o.attrs["dataOrder"] = "C"
            o.attrs["axisLabels"] = np.array(labels, dtype="S")
            o.attrs["gridSpacing"] = np.array([a[1] - a[0] for a in axes])
            o.attrs["gridGlobalOffset"] = np.array([a[0] for a in axes])
            o.attrs["gridUnitSI"] = 1e-6
            o.attrs["timeOffset"] = 0.0
            u = np.zeros(7)
            u[:len(ud)] = ud
            o.attrs["unitDimension"] = u
            if usi is not None:
                o.attrs["unitSI"] = usi
                o.attrs["position"] = np.zeros(len(labels))
        for k, ud, usi in (("Al_density", [-3], 1.0), ("Al_charge_state", [], 1.0), ("H_density", [-3], 1.0),
                           ("H_charge_state", [], 1.0), ("T_e", [0, 0, 0, 0, 1], 11604.518),
                           ("T_i", [0, 0, 0, 0, 1], 11604.518), ("e_density", [-3], 1.0)):
            d = m.create_dataset(k, data=S[k])
            attrs(d, ud, usi)
            if k.endswith("_density") and k != "e_density":
                d.attrs["element"] = k.split("_")[0]
        g = m.create_group("velocity")
        attrs(g, [1, 0, -1], None)
        for c, k in (("z", "vz"), (labels[1], "vt")):
            d = g.create_dataset(c, data=S[k] if c == "z" else S[k] * (1 if labels[1] == "r" else np.sign(G[1])))
            d.attrs["unitSI"] = 1.0
            d.attrs["position"] = np.zeros(len(labels))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    z = np.round(np.arange(-4.0, 1.0 + 1e-9, 0.02), 10)
    write(os.path.join(out, "state_rz.h5"), ["z", "r"], [z, np.round(np.arange(0.0, 6.0 + 1e-9, 0.1), 10)])
    write(os.path.join(out, "state_2d.h5"), ["z", "x"], [z, np.round(np.arange(-6.0, 6.0 + 1e-9, 0.1), 10)])
    print("wrote", os.path.join(out, "state_rz.h5"), os.path.join(out, "state_2d.h5"))


if __name__ == "__main__":
    main()
