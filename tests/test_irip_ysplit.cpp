// iRIP with ranks along x and y (decision 144, docs/specs/implicit_rip.md "MPI along y"): the y transforms run after an
// all-to-all within each column of ranks along y. The same box on the same ranks, split along x only (decision 39) and
// over px x py rank grids, must give the same energies (round-off) and the Gauss law at round-off. On one rank only the
// reference runs (the comparison needs ranks: tests/mpi.sh runs this group on 4 and 8 ranks).
// The theta scheme of a stiff Drude medium (decision 145) with ranks along y: theta per cell differs from 1/2 at the y cuts and
// varies across them; the energy K and the dissipated energy of the medium, each relative to itself.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include "common.hpp"
#include "medium.hpp"
#include "sim.hpp"

namespace {
struct YRun {
    std::vector<double> w;     // per step: field energy, kinetic energy
    double gauss = 0, divb = 0;
    long np = 0;
    std::vector<double> m;     // with a medium, per step: K, the dissipated energy
    double th0 = 1, th1 = 0;   // theta next to the y cuts: the largest along x and z (the filled cells; the partly filled ones at the
                               // edge of the medium have less), of the cut side where it is smallest and where it is largest
    double jump = 0;           // the largest change of theta across a y cut (neighbours of the same x, z)
};

// theta (as the step computes it, from the wp2 of each rank) in the cells on both sides of the cuts j = Ny r / py
void ysplit_theta(Comm& comm, const Simulation& s, int py, YRun& r) {
    const Medium& M = *s.medium;
    const Domain& d = s.dom;
    const size_t nx = size_t(d.N[0]), nz = size_t(d.N[2]);
    std::vector<double> t(size_t(2 * py) * nx * nz * 3, 0.0);   // [component][z][cut][below / above][x]: 0 = no medium
    for (int c = 0; c < 3; ++c) {
        const std::vector<double> w = M.wp2[c].host();
        for (int q = 0; q < 2 * py; ++q) {
            const int cut = int(long(d.N[1]) * (q / 2) / py), J = q % 2 ? cut : (cut + d.N[1] - 1) % d.N[1], j = J - d.off[1];
            if (j < 0 || j >= d.n[1]) continue;
            for (int k = 0; k < d.n[2]; ++k)
                for (int i = 0; i < d.n[0]; ++i) {
                    const double wp2 = w[M.wp2[c].idx(i, j, k)];
                    if (wp2 > 0)
                        t[((size_t(c) * nz + size_t(k + d.off[2])) * size_t(2 * py) + size_t(q)) * nx + size_t(i + d.off[0])] =
                            medium_theta_cell(M.theta, M.theta_a0, wp2, d.dt());
                }
        }
    }
    comm.allreduce_sum(t.data(), int(t.size()));
    for (int c = 0; c < 3; ++c)
        for (int q = 0; q < 2 * py; ++q) {
            double top = 0;
            for (size_t k = 0; k < nz; ++k)
                for (size_t i = 0; i < nx; ++i) {
                    const size_t at = ((size_t(c) * nz + k) * size_t(2 * py) + size_t(q)) * nx + i;
                    top = std::max(top, t[at]);
                    if (q % 2 == 1 && t[at] > 0 && t[at - nx] > 0) r.jump = std::max(r.jump, std::abs(t[at] - t[at - nx]));
                }
            if (top > 0) { r.th0 = std::min(r.th0, top); r.th1 = std::max(r.th1, top); }
        }
}

YRun ysplit_run(Comm& comm, Config c, int px, int py) {
    c.mpi[0] = px; c.mpi[1] = py; c.mpi[2] = 1;
    c.check();
    Simulation s(c, comm);
    s.init();
    YRun r;
    if (s.medium) ysplit_theta(comm, s, py, r);
    while (!s.finished()) {
        s.step();
        double e[2] = {s.fields->energy(), 0};
        for (const auto& sp : s.species) e[1] += sp.kinetic_energy();
        comm.allreduce_sum(e, 2);
        r.w.push_back(e[0]); r.w.push_back(e[1]);
        if (s.medium) { r.m.push_back(s.medium_energy()); r.m.push_back(s.medium->dissipated); }
        r.gauss = std::max(r.gauss, s.gauss_drift());
        r.divb = std::max(r.divb, comm.allreduce_max(s.fields->max_div_b()));
    }
    double n = 0;
    for (const auto& sp : s.species) n += double(sp.size());
    comm.allreduce_sum(&n, 1);
    r.np = long(n);
    return r;
}

// A hot neutral plasma (u_th = 0.3, transverse moves of more than one cell) in a box of 8 cells per rank along x.
Config ysplit_box(Comm& comm, int ny, int nz, bool flat, bool pml, bool o5, bool open_x) {
    Config c;
    c.N[0] = 8 * comm.size; c.N[1] = ny; c.N[2] = nz;
    c.h[0] = 0.5; c.h[1] = 0.2; c.h[2] = flat ? 0.6 : 0.2;
    c.flat = flat;
    c.solver = Solver::IRip;
    c.o5 = o5;
    c.order = 2;
    c.periodic[0] = !open_x;
    if (pml) { c.pml.on[1] = true; c.periodic[1] = false; c.pml.cells = 6; c.absorber_mode = 0; }
    c.t_end = 24 * c.h[0];
    for (int sp = 0; sp < 2; ++sp) {
        SpeciesConfig e;
        e.name = sp ? "p" : "e"; e.q = sp ? 1 : -1; e.m = sp ? 10 : 1; e.density = 0.5;
        e.ppc[0] = e.ppc[1] = e.ppc[2] = 1;
        for (int a = 0; a < 3; ++a) { e.uth[a] = sp ? 0.05 : 0.3; e.rmin[a] = -1e300; e.rmax[a] = 1e300; }
        if (!sp) e.u0[0] = 0.5;                       // a drift along x: the current crosses the x and y cuts
        c.species.push_back(e);
    }
    return c;
}

// A stiff Drude medium (omega_p dt 9 .. 18, nu dt 1.5) whose density varies along y, in the hot plasma of ysplit_box.
// flat: CPML in y, the medium between the layers with its edges on the cuts of 4 ranks along y (sharp density steps).
Config ysplit_medium_box(Comm& comm, bool flat, double theta) {
    Config c = ysplit_box(comm, flat ? 40 : 64, flat ? 1 : 8, flat, flat, false, false);
    MediumConfig m;
    m.density = 800; m.nu = 3;
    const double Lx = c.N[0] * c.h[0], Ly = c.N[1] * c.h[1];
    char t[300];
    std::snprintf(t, sizeof t, "(x > %.17g && x < %.17g && y > %.17g && y < %.17g) * (1 + 0.6 * sin(%.17g * y + 0.5))", 0.2 * Lx, 0.8 * Lx,
                  flat ? 0.25 * Ly : -1e30, flat ? 0.75 * Ly : 1e30, 2 * M_PI / Ly);
    m.profile = Expr(t, {"x", "y", "z"}, [](const std::string&, double&) { return false; });
    c.media.push_back(m);
    c.medium_theta = theta;
    c.t_end = 12 * c.h[0];
    c.medium_tol = 1e-13;
    return c;
}

double ysplit_rel(const std::vector<double>& a, const std::vector<double>& b) {   // largest |a - b| / |b|, entry by entry
    if (a.size() != b.size() || b.empty()) return 1e300;
    double w = 0;
    for (size_t q = 0; q < b.size(); ++q) w = std::max(w, std::abs(a[q] - b[q]) / std::max(std::abs(b[q]), 1e-300));
    return w;
}

void ysplit_medium(Comm& comm) {
    for (bool flat : {false, true})
        for (double theta : {-1.0, 1.0}) {
            const std::string tag = std::string("irip ranks x y: stiff Drude medium, n(y), theta = ") + (theta < 0 ? "auto" : "1") +
                                    (flat ? ", 2D, CPML in y" : ", 3D periodic");
            const Config c = ysplit_medium_box(comm, flat, theta);
            const YRun ref = ysplit_run(comm, c, comm.size, 1);
            if (comm.size == 1) {
                const YRun cn = ysplit_run(comm, ysplit_medium_box(comm, flat, 0.5), 1, 1);
                const double far = std::abs(cn.m.back() - ref.m.back()) / std::abs(ref.m.back());   // the dissipated energy at the end
                check(tag + ", one rank: not Crank-Nicolson (the dissipated energy differs)", far > 1e-3, fmt("relative %.2e", far));
                continue;
            }
            for (int py : {2, 4, 8}) {
                if (comm.size % py || c.N[1] / py < 5) continue;
                const YRun r = ysplit_run(comm, c, comm.size / py, py);
                const double we = ysplit_rel(r.w, ref.w), wm = ysplit_rel(r.m, ref.m);
                const bool th = r.th0 > 0.6 && (theta > 0 || flat || r.jump > 1e-3);   // theta really above 1/2 at the cuts, and varying
                check(tag + ", " + std::to_string(comm.size / py) + " x " + std::to_string(py) + " vs " + std::to_string(comm.size) + " x 1",
                      we < 1e-9 && wm < 1e-9 && r.gauss < 1e-12 && r.divb < 1e-12 && r.np == ref.np && th,
                      fmt("energies %.1e", we) + fmt(", K and dissipated %.1e", wm) + fmt(", max|dGauss| %.1e", r.gauss) +
                          fmt(", max|divB| %.1e", r.divb) + fmt("; theta at the y cuts %.3f", r.th0) + fmt(" .. %.3f", r.th1) +
                          fmt(", largest step across a cut %.3f", r.jump));
            }
        }
}
}  // namespace

void test_irip_ysplit(Comm& comm) {
    struct Case { const char* tag; int ny, nz; bool flat, pml, o5, open; };
    const Case cases[] = {
        {"3D periodic, ny = 64, nz = 8 (whole y lines by blocks of qz)", 64, 8, false, false, false, false},
        {"3D, CPML in y, closure o5, nz = 6 (dense y basis; 8 ranks along y: two transposes)", 48, 6, false, true, true, false},
        {"3D open x, ny = 40 (mixed radix), nz = 6", 40, 6, false, false, false, true},
        {"2D (flat), CPML in y (two transposes: blocks of i, then of qy)", 40, 1, true, true, false, false},
    };
    const int gw = 5;                                 // the guard width of these boxes: 2 + ceil(dx / dy)
    for (const Case& k : cases) {
        const Config c = ysplit_box(comm, k.ny, k.nz, k.flat, k.pml, k.o5, k.open);
        const YRun ref = ysplit_run(comm, c, comm.size, 1);
        if (comm.size == 1) {
            check(std::string("irip ranks x y: ") + k.tag + ", one rank (the reference): Gauss law and div B",
                  ref.gauss < 1e-12 && ref.divb < 1e-12, fmt("max|dGauss| %.1e", ref.gauss) + fmt(", max|divB| %.1e", ref.divb));
            continue;
        }
        for (int py : {2, 4, 8}) {
            if (comm.size % py || k.ny / py < gw) continue;
            const YRun r = ysplit_run(comm, c, comm.size / py, py);
            double worst = 0;
            for (size_t q = 0; q < r.w.size(); ++q)
                worst = std::max(worst, std::abs(r.w[q] - ref.w[q]) / std::max(std::abs(ref.w[q]), 1e-14 * std::abs(ref.w[q & ~size_t(1)])));
            check(std::string("irip ranks x y: ") + k.tag + ", " + std::to_string(comm.size / py) + " x " + std::to_string(py) +
                      " vs " + std::to_string(comm.size) + " x 1",
                  r.w.size() == ref.w.size() && worst < 1e-11 && r.gauss < 1e-12 && r.divb < 1e-12 && r.np == ref.np,
                  fmt("energies %.1e", worst) + fmt(", max|dGauss| %.1e", r.gauss) + fmt(", max|divB| %.1e", r.divb));
        }
    }
    ysplit_medium(comm);
}
