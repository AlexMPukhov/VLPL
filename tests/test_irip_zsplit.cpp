// iRIP with ranks along x, y and z (decision 144, docs/specs/implicit_rip.md "MPI along y and z").
// Z1. The transforms between cells and modes on every rank grid: the modes of a random array against the plain 2D DFT sum, and
//     back to the array; boxes with few cells per rank reach every layout of src/ysplit.hpp.
// Z2. The same box on the same ranks, split along x only and over px x py x pz grids: energies, Gauss law, particle numbers; periodic
//     and CPML axes (also only one of the two), closure o5, projection filter.
// On one rank only the references run (tests/mpi.sh runs this group on 4 and 8 ranks).
#include <cmath>
#include <string>
#include <vector>
#include "common.hpp"
#include "sim.hpp"
#include "xlines.hpp"

namespace {
double value(int i, int j, int k) { return std::sin(1.3 * i + 0.7 * j * j + 2.1 * k + 0.37 * j * k) + 0.2 * i; }

void transforms(Comm& comm, int nx, int Ny, int Nz, int px, int py, int pz) {
    Domain d;
    d.N[0] = nx * px; d.N[1] = Ny; d.N[2] = Nz;
    for (int a = 0; a < 3; ++a) { d.h[a] = 1; d.periodic[a] = true; }
    d.ng = 1;
    const int want[3] = {px, py, pz};
    comm.decompose(d, want);
    xlines::LineWork W;
    W.setup(d, comm);
    const int n0 = d.n[0], n1 = d.n[1], n2 = d.n[2];
    std::vector<double> h(W.w.size(), 0.0);
    for (int k = 0; k < n2; ++k)
        for (int j = 0; j < n1; ++j)
            for (int i = 0; i < n0; ++i) h[2 * size_t((long(k) * n1 + j) * n0 + i)] = value(i + d.off[0], j + d.off[1], k + d.off[2]);
    W.w.from_host(h.data(), 0, h.size());
    xlines::to_modes(W, d, comm, nullptr, nullptr);
    std::vector<double> m(W.w.size());
    W.w.to_host(m.data(), 0, m.size());
    double e = 0, cnt = double(W.ys.nm());
    for (long q = 0; q < W.ys.nm(); ++q) {
        const int qy = W.ys.qy0 + int(q % W.ys.nqy), qz = W.ys.qz0 + int(q / W.ys.nqy);
        for (int i = 0; i < n0; i += 3) {
            double re = 0, im = 0;
            for (int k = 0; k < Nz; ++k)
                for (int j = 0; j < Ny; ++j) {
                    const double ph = -2 * M_PI * (double((long(qy) * j) % Ny) / Ny + double((long(qz) * k) % Nz) / Nz);
                    const double v = value(i + d.off[0], j, k);
                    re += v * std::cos(ph); im += v * std::sin(ph);
                }
            const size_t s = 2 * size_t(q * n0 + i);
            e = std::max(e, std::hypot(m[s] - re, m[s + 1] - im));
        }
    }
    e = comm.allreduce_max(e) / (double(Ny) * Nz);
    comm.allreduce_sum(&cnt, 1);
    xlines::from_modes(W, d, comm, nullptr, nullptr);
    W.w.to_host(m.data(), 0, m.size());
    double b = 0;
    for (size_t q = 0; q < size_t(2 * d.owned()); ++q) b = std::max(b, std::abs(m[q] / (double(Ny) * Nz) - h[q]));
    b = comm.allreduce_max(b);
    check("irip Z1: transforms " + std::to_string(nx) + " x " + std::to_string(Ny) + " x " + std::to_string(Nz) + " on " +
              std::to_string(px) + " x " + std::to_string(py) + " x " + std::to_string(pz) + " ranks = DFT sum",
          e < 1e-13 && b < 1e-13 && cnt == double(px) * Ny * Nz, fmt("modes %.1e, back %.1e", e, b));
}

struct ZRun {
    std::vector<double> w;
    double gauss = 0, np = 0;
};
ZRun zrun(Comm& comm, Config c, int px, int py, int pz) {
    c.mpi[0] = px; c.mpi[1] = py; c.mpi[2] = pz;
    c.check();
    Simulation s(c, comm);
    s.init();
    ZRun r;
    while (!s.finished()) {
        s.step();
        double e[2] = {s.fields->energy(), 0};
        for (const auto& sp : s.species) e[1] += sp.kinetic_energy();
        comm.allreduce_sum(e, 2);
        r.w.push_back(e[0]); r.w.push_back(e[1]);
        r.gauss = std::max(r.gauss, s.gauss_drift());
    }
    for (const auto& sp : s.species) r.np += double(sp.size());
    comm.allreduce_sum(&r.np, 1);
    return r;
}
}  // namespace

void test_irip_zsplit(Comm& comm) {
    const int P = comm.size;
    for (int py = 1; py <= P; ++py)
        for (int pz = 1; pz <= P / py; ++pz) {
            if (P % (py * pz)) continue;
            const int px = P / (py * pz);
            transforms(comm, 6, 24, 40, px, py, pz);                       // whole lines by blocks of the other axis
            if (py * pz > 1) {
                transforms(comm, 5, 40, std::max(pz, 3), px, py, pz);      // N_z < ranks of the slab: planes, modes by qy
                transforms(comm, 3, std::max(py, 2), 24, px, py, pz);      // fewer y cells per rank than ranks along z
                transforms(comm, 3, std::max(py, 3), std::max(pz, 3), px, py, pz);   // both: modes by qy and qz, empty planes
            }
        }
    struct Case { const char* tag; bool py, pz, o5; int filt; };
    const Case cases[] = {{"periodic", false, false, false, 0},
                          {"periodic, projection filter", false, false, false, 1},
                          {"CPML in y and z, closure o5", true, true, true, 0},
                          {"CPML in z only", false, true, false, 0},
                          {"CPML in y only", true, false, false, 0}};
    for (const Case& k : cases) {
        Config c;
        c.N[0] = 6 * P; c.N[1] = 24; c.N[2] = 32;
        c.h[0] = 0.5; c.h[1] = 0.4; c.h[2] = 0.4;
        c.solver = Solver::IRip;
        c.o5 = k.o5;
        c.order = 2;
        c.filter_passes = k.filt;
        const bool on[3] = {false, k.py, k.pz};
        for (int a = 1; a < 3; ++a)
            if (on[a]) { c.pml.on[a] = true; c.periodic[a] = false; }
        if (k.py || k.pz) { c.pml.cells = 6; c.absorber_mode = 0; }
        c.t_end = 16 * c.h[0];
        for (int sp = 0; sp < 2; ++sp) {
            SpeciesConfig e;
            e.name = sp ? "p" : "e"; e.q = sp ? 1 : -1; e.m = sp ? 10 : 1; e.density = 0.5;
            e.ppc[0] = e.ppc[1] = e.ppc[2] = 1;
            for (int a = 0; a < 3; ++a) { e.uth[a] = sp ? 0.05 : 0.3; e.rmin[a] = -1e300; e.rmax[a] = 1e300; }
            c.species.push_back(e);
        }
        const ZRun ref = zrun(comm, c, P, 1, 1);
        if (P == 1) { check(std::string("irip Z2: ") + k.tag + ", one rank (the reference): Gauss law", ref.gauss < 1e-12, fmt("%.1e", ref.gauss)); continue; }
        for (int py = 1; py <= P; ++py)
            for (int pz = 2; pz <= P / py; ++pz) {
                if (P % (py * pz) || 24 / py < 5 || 32 / pz < 5) continue;
                const ZRun r = zrun(comm, c, P / (py * pz), py, pz);
                double e = 0;
                for (size_t q = 0; q < r.w.size(); ++q) e = std::max(e, std::abs(r.w[q] - ref.w[q]) / std::abs(ref.w[q]));
                check(std::string("irip Z2: ") + k.tag + ", " + std::to_string(P / (py * pz)) + " x " + std::to_string(py) + " x " +
                          std::to_string(pz) + " vs " + std::to_string(P) + " x 1 x 1",
                      r.w.size() == ref.w.size() && e < 1e-11 && r.gauss < 1e-12 && r.np == ref.np,
                      fmt("energies %.1e, max|dGauss| %.1e", e, r.gauss));
            }
    }
}
