// Validity of the collisional Drude medium of the hybrid markers (decision 143, docs/specs/fi_transport.md): per marker, at
// its nearest cell, the drift of the medium electrons that carry the return current, v_d = |J| / n_e (code units: J / wp^2),
// against the ion sound speed c_s = sqrt((Z T_e + 3 T_i) / M) (ion-acoustic micro-turbulence possible for v_d > c_s, T_e >> T_i)
// and the electron thermal speed v_te = sqrt(T_e) (Buneman, v_d > v_te), and the electron Hall parameter omega_ce / nu = |B| / nu
// (magnetized transport, not in the Drude medium, for > 1). Neither anomalous resistivity nor the Hall term is modelled; these
// numbers say where the medium leaves its validity (Alexander, 2026-12-20: "yes, implement 1 and 3").
#include <algorithm>
#include <cmath>
#include <cstdio>
#include "hybrid.hpp"
#include "medium.hpp"
#include "sim.hpp"

void hybrid_regime(Simulation& s, double out[7]) {
    Hybrid& H = *s.hybrid;
    const Domain& d = s.dom;
    for (int a = 0; a < 7; ++a) out[a] = 0;
    double mx[3] = {0, 0, 0}, fr[4] = {0, 0, 0, 0};   // max v_d / c_s, v_d / v_te, Hall; marker ions with each > 1, all
    if (H.mk.size() > 0 && s.medium && s.fields) {
        const std::vector<double> X = H.mk.get(Species::X), Y = H.mk.get(Species::Y), Z = H.mk.get(Species::Z), W = H.mk.get(Species::W);
        const std::vector<double> te = H.mk.get(H.ste), ti = H.mk.get(H.sti), nl = H.mk.get(H.snl), zb = H.mk.get(H.szb);
        const Medium& M = *s.medium;
        const Fields& F = *s.fields;
        const std::vector<double> jx = M.J[0].host(), jy = M.J[1].host(), jz = M.J[2].host(), nu = M.nu[0].host();
        const std::vector<double> bx = F.bx.host(), by = F.by.host(), bz = F.bz.host();
        const int nx = d.n[0], ny = d.n[1], nz = d.flat ? 1 : d.n[2];
        for (size_t p = 0; p < W.size(); ++p) {
            const int i = int(std::floor((X[p] - d.lo(0)) / d.h[0])), j = int(std::floor((Y[p] - d.lo(1)) / d.h[1]));
            const int k = d.flat ? 0 : int(std::floor((Z[p] - d.lo(2)) / d.h[2]));
            if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) continue;
            const size_t q = M.J[0].idx(i, j, k);
            const double ne = zb[p] * nl[p];
            if (!(ne > 0)) continue;
            const double vd = std::sqrt(jx[q] * jx[q] + jy[q] * jy[q] + jz[q] * jz[q]) / ne;
            const double cs = std::sqrt(std::max(zb[p] * te[p] + 3 * ti[p], 1e-30) / H.cfg.M), vte = std::sqrt(std::max(te[p], 1e-30));
            const size_t qb = F.bx.idx(i, j, k);
            const double b = std::sqrt(bx[qb] * bx[qb] + by[qb] * by[qb] + bz[qb] * bz[qb]);
            const double hall = nu[q] > 0 ? b / nu[q] : 0;
            const double r[3] = {vd / cs, vd / vte, hall};
            for (int a = 0; a < 3; ++a) {
                mx[a] = std::max(mx[a], r[a]);
                if (r[a] > 1) fr[a] += W[p];
            }
            fr[3] += W[p];
        }
    }
    for (int a = 0; a < 3; ++a) mx[a] = s.comm.allreduce_max(mx[a]);
    s.comm.allreduce_sum(fr, 4);
    for (int a = 0; a < 3; ++a) {
        out[a] = mx[a];
        out[3 + a] = fr[3] > 0 ? fr[a] / fr[3] : 0;
    }
    out[6] = fr[3];
    // one warning per kind and run (rank 0)
    static const char* what[3] = {"the return-current drift exceeds the ion sound speed (ion-acoustic micro-turbulence possible)",
                                  "the return-current drift exceeds the electron thermal speed (Buneman instability possible)",
                                  "the electron Hall parameter omega_ce / nu exceeds 1 (magnetized transport)"};
    for (int a = 0; a < 3; ++a)
        if (out[3 + a] > 0 && !(H.regime_warned & (1 << a))) {
            H.regime_warned |= 1 << a;
            if (s.comm.rank == 0)
                std::fprintf(stderr, "warning: hybrid markers, step %ld: %s in %.2g %% of the marker ions (max ratio %.3g); "
                                     "not in the Drude medium (anomalous resistivity / Hall term not modelled; hybrid.txt columns)\n",
                             s.istep, what[a], 100 * out[3 + a], out[a]);
        }
}
