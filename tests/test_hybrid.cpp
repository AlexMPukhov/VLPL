// Hybrid fluid markers (src/hybrid.hpp, docs/specs/hybrid.md, decision 132): the deck block, the centred rarefaction of a gamma = 5/3
// slab against the analytic simple wave, the radiation pressure of a pulse reflected by a lossless overdense slab against
// (1 + R) W0 / c, and the Ohmic heat of a collisional slab in the markers' thermal energy (energy balance).
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <random>
#include "common.hpp"
#include "deck.hpp"
#include "atomic.hpp"
#include "collision_kernels.hpp"
#include "hybrid.hpp"
#include "lee_more.hpp"
#include "impact.hpp"
#include "medium.hpp"
#include "sim.hpp"

namespace {
Config hdeck(const std::string& text, const std::string& path) {
    if (FILE* f = std::fopen(path.c_str(), "w")) { std::fputs(text.c_str(), f); std::fclose(f); }
    Deck dk = Deck::read(path);
    return Config::from_deck(dk);
}
// the field energy (E^2 + B^2) / 2 dV of the cells with x < xb (all of them: xb = 1e300)
double field_energy_below(Simulation& s, double xb) {
    const Domain& d = s.dom;
    const Fields& F = *s.fields;
    H ex(F.ex), ey(F.ey), ez(F.ez), bx(F.bx), by(F.by), bz(F.bz);
    double w = 0;
    for (int k = 0; k < d.n[2]; ++k)
        for (int j = 0; j < d.n[1]; ++j)
            for (int i = 0; i < d.n[0]; ++i) {
                if (d.lo(0) + i * d.h[0] >= xb) continue;
                w += 0.5 * (ex(i, j, k) * ex(i, j, k) + ey(i, j, k) * ey(i, j, k) + ez(i, j, k) * ez(i, j, k) + bx(i, j, k) * bx(i, j, k) +
                            by(i, j, k) * by(i, j, k) + bz(i, j, k) * bz(i, j, k)) * d.cell_volume();
            }
    s.comm.allreduce_sum(&w, 1);
    return w;
}
}  // namespace

// H1. Centred rarefaction: a slab n_i = 4 n_c, T_e = 20 keV, Z = 1, protons, gamma = 5/3 at x >= x0 expands into vacuum at x < x0.
//     Simple wave, xi = (x - x0) / t: n / n0 = (3/4 + xi / (4 c0))^3 for -3 c0 <= xi <= c0, v = (3/4)(xi - c0). The mass that
//     crossed x0 is (3/4)^4 n0 c0 t, its momentum n0 c0^2 t int_{-3}^{0} (3/4 + u/4)^3 (3/4)(u - 1) du.
static void hybrid_rarefaction(Comm& comm) {
    const int rf = std::getenv("HYB_RES") ? std::atoi(std::getenv("HYB_RES")) : 1;
    const std::string t =
        "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = " + std::to_string(400 * rf) + "\n ny = 4\n dx = " + fmt("%.6g", 0.05 / rf) +
        " um\n dy = " + fmt("%.6g", 0.05 / rf) + " um\n boundary_x = open\n t_end = 840 fs\n}\n"
        "numerics {\n solver = irip\n shape = 2\n}\n"
        "hybrid {\n mass = 1836.15267343\n density = 4\n T_e = 20 keV\n every = 20\n ppc_x = 4\n ppc_y = 1\n profile = (x >= 6 um) * (x < 19 um)\n}\n"
        "output {\n dir = hybrid_tmp_out\n}\n";
    Config c = hdeck(t, tmp_deck("hybrid_tmp.deck"));
    Simulation sim(c, comm);
    sim.init();
    while (!sim.finished()) sim.step();
    const double k0 = 2 * M_PI / 1e-6 * 1e-6, x0 = 6 * k0, n0 = 4, T = sim.t;   // lengths in 1/k0 (lambda0 = 1 um: k0 = 2 pi / um)
    const HybridConfig& h = sim.cfg.hybrid;
    const double c0 = std::sqrt(h.gamma * h.Te / (h.M + 1)), area = sim.dom.L(1) * sim.dom.h[2];
    const std::vector<double> X = sim.hybrid->mk.get(Species::X), V = sim.hybrid->mk.get(Species::UX), W = sim.hybrid->mk.get(Species::W);
    // the profile on bins of 2 cells (linear weights) against the simple wave, between 4 c0 t before and 2 c0 t behind x0
    const double bw = 2 * sim.dom.h[0], xa = x0 - 4 * c0 * T, xb = x0 + 2 * c0 * T;
    const int nb = int((xb - xa) / bw);
    std::vector<double> bin(size_t(nb), 0.0);
    double m = 0, p = 0;
    for (size_t q = 0; q < X.size(); ++q) {
        if (X[q] < x0) { m += W[q]; p += W[q] * V[q]; }
        const double sb = (X[q] - xa) / bw - 0.5;        // linear weights to the bin centres (point counts are quantized in
        const int b = int(std::floor(sb));                // steps of one marker, n0 / 8 here)
        const double f = sb - b;
        if (b >= 0 && b < nb) bin[size_t(b)] += (1 - f) * W[q] / (bw * area);
        if (b + 1 >= 0 && b + 1 < nb) bin[size_t(b + 1)] += f * W[q] / (bw * area);
    }
    double v[2] = {m, p};
    comm.allreduce_sum(v, 2);
    comm.allreduce_sum(bin.data(), nb);
    auto na = [&](double x) {
        const double xi = (x - x0) / T;
        if (xi < -3 * c0) return 0.0;
        if (xi > c0) return n0;
        return n0 * std::pow(0.75 + xi / (4 * c0), 3);
    };
    std::vector<double> bv(size_t(nb), 0.0), bt(size_t(nb), 0.0), bm(size_t(nb), 0.0);
    if (std::getenv("HYB_DBG")) {                         // diagnostics: velocity and T_e per bin
        const std::vector<double> TE = sim.hybrid->mk.get(sim.hybrid->ste);
        for (size_t q = 0; q < X.size(); ++q) {
            const int b = int(std::floor((X[q] - xa) / bw));
            if (b >= 0 && b < nb) { bv[size_t(b)] += W[q] * V[q]; bt[size_t(b)] += W[q] * TE[q]; bm[size_t(b)] += W[q]; }
        }
    }
    double l1 = 0, ref = 0;
    for (int b = 0; b < nb; ++b) {
        double a = 0;                                     // the analytic profile under the same triangle kernel
        for (int s = 0; s < 40; ++s) {
            const double u = (s + 0.5) / 20 - 1;
            a += na(xa + (b + 0.5 + u) * bw) * (1 - std::abs(u)) / 20;
        }
        l1 += std::abs(bin[size_t(b)] - a) * bw;
        ref += a * bw;
        if (std::getenv("HYB_DBG") && comm.rank == 0) {
            const double xc = xa + (b + 0.5) * bw, xi = (xc - x0) / T / c0, n = bin[size_t(b)];
            const double va = xi < -3 ? 0.0 : xi > 1 ? 0.0 : 0.75 * (xi - 1);
            std::printf("  dbg xi %+.3f n %.4f n_a %.4f v/c0 %+.4f v_a %+.4f T/T0 %.4f T_a %.4f\n", xi, n, a, bm[size_t(b)] > 0 ? bv[size_t(b)] / bm[size_t(b)] / c0 : 0.0, va,
                        bm[size_t(b)] > 0 ? bt[size_t(b)] / bm[size_t(b)] / h.Te : 0.0, std::pow(std::max(a, 0.0) / n0, 2.0 / 3.0));
        }
    }
    double pm = 0;
    for (int s = 0; s < 3000; ++s) {
        const double u = -3 + (s + 0.5) * 3.0 / 3000;
        pm += std::pow(0.75 + u / 4, 3) * 0.75 * (u - 1) * 3.0 / 3000;
    }
    const double mA = std::pow(0.75, 4) * n0 * c0 * T, pA = n0 * c0 * c0 * T * pm;
    const double em = v[0] / area / mA - 1, ep = v[1] / area / pA - 1;
    check("hybrid H1: centred rarefaction (gamma = 5/3) vs the simple wave: mass and momentum through x0, the profile",
          std::abs(em) < 0.03 && std::abs(ep) < 0.05 && l1 / ref < 0.05,
          fmt("mass %+.2e", em) + fmt(", momentum %+.2e", ep) + fmt(", L1 of n %.2e", l1 / ref) + fmt(" (c0 t = %.0f cells)", c0 * T / sim.dom.h[0]));
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}

// H2 / H3. A 2-lambda pulse (Ey = Bz = a exp(-((x - x0)/w)^2) cos(x - x0), a = 0.01) hits a 30 n_c slab of markers 3 lambda thick
//     (no pressure; gamma = 1: no adiabatic heating without its pressure work). nu = 0: the markers' momentum after the
//     reflection = (1 + R) W0 (c = 1), R = W(x < xs) / W0. nu = 0.3: the Ohmic heat is in the markers' thermal energy, W_field + K_medium + kinetic + thermal + pending heat + rebuild = W0.
//     Momentum: second order in dx (the 0.6-cell skin depth at 30 n_c): -2.5 % at dx = lambda/20, -0.6 % at lambda/40 (HYB_RES = 2).
static void hybrid_pressure(Comm& comm) {
    for (int lossy = 0; lossy < 2; ++lossy) {
        const double lam = 1.0, w = 2 * lam, x0 = 3.5 * w, xs = 7 * w;   // um
        const int rf = std::getenv("HYB_RES") ? std::atoi(std::getenv("HYB_RES")) : 1;
        const std::string t =
            "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = " + std::to_string(420 * rf) + "\n ny = 4\n dx = " + fmt("%.6g", 0.05 / rf) +
            " um\n dy = " + fmt("%.6g", 0.05 / rf) + " um\n boundary_x = open\n t_end = 1 ps\n}\n"
            "numerics {\n solver = irip\n shape = 2\n medium_tol = 1e-12\n}\n"
            "hybrid {\n mass = 1836.15267343\n density = 30\n pressure = false\n gamma = 1\n every = 10\n ppc_x = 2\n ppc_y = 2\n" +
            std::string(lossy ? " collision_frequency = 0.3\n" : "") + " profile = (x >= 14 um) * (x < 17 um)\n}\n"
            "output {\n dir = hybrid_tmp_out\n}\n";
        Config c = hdeck(t, tmp_deck("hybrid_tmp.deck"));
        Simulation sim(c, comm);
        sim.init();
        const Domain& d = sim.dom;
        const double k0 = 2 * M_PI;                           // 1/um
        {
            H ey(sim.fields->ey), bz(sim.fields->bz);
            for (int j = 0; j < d.n[1]; ++j)
                for (int i = 0; i < d.n[0]; ++i) {
                    const double x = d.lo(0) + i * d.h[0], g = 0.01 * std::exp(-std::pow((x - x0 * k0) / (w * k0), 2)) * std::cos(x - x0 * k0);
                    ey(i, j, 0) = g; bz(i, j, 0) = g;
                }
            ey.put(sim.fields->ey); bz.put(sim.fields->bz);
        }
        comm.exchange(d, {&sim.fields->ey, &sim.fields->bz});
        const double W0 = field_energy_below(sim, 1e300);
        const int steps = int(std::round(2 * (xs - x0) * k0 / d.h[0]));
        for (int n = 0; n < steps; ++n) sim.step();
        sim.hybrid->advance(d, comm, *sim.medium);         // the impulse and heat of the last steps
        const double R = field_energy_below(sim, xs * k0) / W0, Wf = field_energy_below(sim, 1e300);
        double kin, th, p[3];
        sim.hybrid->sums(kin, th, p);
        double v[3] = {kin, th, p[0]};
        comm.allreduce_sum(v, 3);
        const double K = sim.medium_energy();
        if (!lossy) {
            const double e = v[2] / ((1 + R) * W0) - 1;
            check("hybrid H2: radiation pressure on a lossless 30 n_c slab of markers: momentum (1 + R) W0 / c",
                  std::abs(e) < 0.03 && std::abs(R - 1) < 1e-3, fmt("p / ((1 + R) W0) - 1 = %+.2e", e) + fmt(", R %.6f", R));
        } else {
            const double bal = (Wf + K + v[0] + v[1] + sim.hybrid->rebuild) / W0 - 1;
            const double hq = sim.hybrid->heat / sim.medium->dissipated - 1;   // thermal = heat up to the adiabatic factor
            const double e = v[2] / ((1 + R) * W0) - 1;   // incident W0 / c minus reflected -R W0 / c (absorption lowers R)
            check("hybrid H3: Ohmic heat of a collisional slab (nu = 0.3) given to the markers; energy balance; momentum",
                  std::abs(bal) < 1e-6 && std::abs(hq) < 1e-10 && std::abs(e) < 0.03 && sim.medium->dissipated > 0.05 * W0,
                  fmt("balance %+.1e", bal) + fmt(", heat / dissipated - 1 = %+.1e", hq) + fmt(", absorbed %.3f", sim.medium->dissipated / W0) +
                      fmt(", momentum %+.2e", e));
        }
    }
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}

// H4. Tilted facets: the pulse of H2 (w = 1.5 lambda) on a blazed sawtooth grating of markers, front x = 17 um + 0.2845 y (15.9 deg)
//     in a periodic strip Ly = 3.8 lambda (the facets reflect into the order m = 2), 5 lambda thick at the back; s-polarized (E along
//     z, lossless) and p-polarized (E in the plane of the facet normal) with nu = 0.3. p with nu = 0 is not a test: the deposit edge
//     passes through n_c, the undamped resonance there shrinks to the grid scale and its discrete force does not cancel (+0.3 W0 of
//     spurious impulse over 6 periods). HYB_RES = 2 halves dx, dy (H1 - H4: the resolution study). The markers' momentum (both components) against the field momentum lost, P(0) - P(t), P = sum E x B dV over the grid (Px is
//     collocated on the RIP-CC grid; for Py, Bz and Bx are shifted from j + 1/2 to j by a Fourier shift along the periodic y),
//     measured after all orders have left the slab. Exact bookkeeping, independent of the geometry: the markers received the grid
//     impulse of the medium force (their momentum = Hybrid::impulse) and no impulse sat at nodes without marker mass (Hybrid::lost).
static void field_momentum(Simulation& s, double P[2]) {
    const Domain& d = s.dom;
    const Fields& F = *s.fields;
    H ex(F.ex), ey(F.ey), ez(F.ez), bx(F.bx), by(F.by), bz(F.bz);
    const int ny = d.n[1];
    using C = std::complex<double>;
    auto shift = [&](const std::vector<double>& a, std::vector<double>& o) {   // samples at (l + 1/2) dy -> values at j dy
        std::vector<C> c(static_cast<size_t>(ny));
        for (int m = -ny / 2; m < (ny + 1) / 2; ++m)
            for (int l = 0; l < ny; ++l) c[size_t(m + ny / 2)] += a[size_t(l)] * std::exp(C(0, -2 * M_PI * m * l / ny));
        for (int j = 0; j < ny; ++j) {
            double v = 0;
            for (int m = -ny / 2; m < (ny + 1) / 2; ++m) {
                const double ph = 2 * M_PI * m * j / ny - M_PI * m / ny;
                const C cm = c[size_t(m + ny / 2)];
                v += (2 * m == -ny ? cm.real() * std::cos(ph) : (cm * std::exp(C(0, ph))).real()) / ny;
            }
            o[size_t(j)] = v;
        }
    };
    P[0] = P[1] = 0;
    const size_t nyz = static_cast<size_t>(ny);
    std::vector<double> az(nyz), ax(nyz), sz(nyz), sx(nyz);
    for (int i = 0; i < d.n[0]; ++i) {
        for (int j = 0; j < ny; ++j) { az[size_t(j)] = bz(i, j, 0); ax[size_t(j)] = bx(i, j, 0); }
        shift(az, sz);
        shift(ax, sx);
        for (int j = 0; j < ny; ++j) {
            P[0] += (ey(i, j, 0) * bz(i, j, 0) - ez(i, j, 0) * by(i, j, 0)) * d.cell_volume();
            P[1] += (ez(i, j, 0) * sx[size_t(j)] - ex(i, j, 0) * sz[size_t(j)]) * d.cell_volume();
        }
    }
    s.comm.allreduce_sum(P, 2);
}

static void hybrid_facets(Comm& comm, bool spol, double nu) {
    const double x0 = 12.5, w = 1.5, xf = 17;             // um
    const int rf = std::getenv("HYB_RES") ? std::atoi(std::getenv("HYB_RES")) : 1;
    const std::string t =
        "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = " + std::to_string(480 * rf) + "\n ny = " + std::to_string(76 * rf) +
        "\n dx = " + fmt("%.6g", 0.05 / rf) + " um\n dy = " + fmt("%.6g", 0.05 / rf) + " um\n boundary_x = open\n t_end = 1 ps\n}\n"
        "numerics {\n solver = irip\n shape = 2\n medium_tol = 1e-12\n}\n"
        "hybrid {\n mass = 1836.15267343\n density = 30\n pressure = false\n every = 10\n ppc_x = 2\n ppc_y = 2\n collision_frequency = " + fmt("%g", nu) + "\n profile = (x >= 17 um + 0.2845 * y) * (x < 22 um)\n}\n"
        "output {\n dir = hybrid_tmp_out\n}\n";
    Config c = hdeck(t, tmp_deck("hybrid_tmp.deck"));
    Simulation sim(c, comm);
    sim.init();
    const Domain& d = sim.dom;
    const double k0 = 2 * M_PI;
    {
        Field& fe = spol ? sim.fields->ez : sim.fields->ey;   // p: (Ey, Bz) in the plane of the facet normal; s: (Ez, -By)
        Field& fb = spol ? sim.fields->by : sim.fields->bz;
        H ey(fe), bz(fb);
        for (int j = 0; j < d.n[1]; ++j)
            for (int i = 0; i < d.n[0]; ++i) {
                const double x = d.lo(0) + i * d.h[0], g = 0.01 * std::exp(-std::pow((x - x0 * k0) / (w * k0), 2)) * std::cos(x - x0 * k0);
                ey(i, j, 0) = g; bz(i, j, 0) = spol ? -g : g;
            }
        ey.put(fe); bz.put(fb);
    }
    comm.exchange(d, {&sim.fields->ey, &sim.fields->bz, &sim.fields->ez, &sim.fields->by});
    const double W0 = field_energy_below(sim, 1e300);
    double P0[2];
    field_momentum(sim, P0);
    // the incident tail (x0 - 3 w) leaves the facets (up to xf + 1.08 um) at t ~ 10 lambda / c, the steepest order (sin = 0.79,
    // v_x = 0.61 c) is out of x >= xf - 0.5 um by ~ 13 lambda / c; the order m = 0 (head at xf at t = 0) is still in the box at 14
    const double tm = 14 * k0;
    while (sim.t < tm) sim.step();
    sim.hybrid->advance(d, comm, *sim.medium);
    double P1[2], kin, th, p[3];
    field_momentum(sim, P1);
    const double Win = field_energy_below(sim, (xf - 0.5) * k0), Wf = field_energy_below(sim, 1e300);
    sim.hybrid->sums(kin, th, p);
    comm.allreduce_sum(p, 3);
    const double* I = sim.hybrid->impulse;
    const double* L = sim.hybrid->lost;
    const double dx = P0[0] - P1[0], dy = P0[1] - P1[1], pn = std::hypot(dx, dy);
    const double ex = (p[0] - dx) / pn, ey = (p[1] - dy) / pn;
    const double eb = std::hypot(p[0] - I[0], p[1] - I[1]) / pn, el = std::hypot(L[0], L[1]) / pn;
    // s: discretisation of the 0.6-cell skin depth (second order, as H2: -2.2 % at dx = lambda/20, -0.5 % at lambda/40); p: the
    // resonance layer is the 1-2 cell edge of the deposit (absorption 0.31 at lambda/20, 0.26 at lambda/40; y error 4.7 %, 2.3 %)
    const double tol = spol ? 0.03 : 0.06;
    check(std::string("hybrid H4: tilted facets (sawtooth grating), ") + (spol ? "s" : "p") + fmt("-polarized, nu = %g: markers' momentum (x, y) = field momentum lost; grid impulse given exactly, none lost", nu),
          std::abs(ex) < tol && std::abs(ey) < tol && eb < 1e-10 && el < 1e-12 && (Wf - Win) / W0 < 1e-2 && (nu > 0 || std::abs(Wf / W0 - 1) < 1e-3),
          fmt("p = (%.4f", p[0] / W0) + fmt(", %.4f) W0", p[1] / W0) + fmt(", P(0) - P(t) = (%.4f", dx / W0) + fmt(", %.4f) W0", dy / W0) +
              fmt(", errors %+.2e", ex) + fmt(" %+.2e", ey) + fmt("; P(0) / W0 = %.4f", P0[0] / W0) + fmt("; markers - impulse %.1e", eb) +
              fmt(", lost %.1e", el) + fmt("; field left in the slab %.1e W0", (Wf - Win) / W0) + fmt(", W(t) / W0 %.5f", Wf / W0));
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}

// H5a. Collisions of PIC particles with the markers (hybrid_collide): an electron beam, beta = 0.05, in a cold background of
//      marker protons and electrons (n_e = n_i = 30 n_c, lnL = 10 fixed). Momentum loss against the NRL slowing-down rate of a
//      fast test particle in a cold background, nu_s = k0 r_e lnL / beta^3 [2 n_e + Z^2 n_i (1 + m / M)] (omega0 units; the
//      electron-electron term with the reduced mass factor 1 + m/m = 2), with |v| falling only by the energy loss to the
//      electrons (nu_0^ee).
//      The particles' momentum and energy changes equal minus what the background receives (dP, dE) to round-off.
static void hybrid_collide_rate(Comm& comm) {
    if (comm.rank != 0) return;
    const size_t N = 100000;
    const double lam = 1e-6, kre = 2 * M_PI / lam * 2.8179403262e-15, lnL = 10, b0 = 0.05, Mp = 1836.15267343;
    HybridBg bg;
    bg.ne = 30; bg.ni = 30; bg.zb = 1; bg.M = Mp; bg.te = bg.ti = 1e-8; bg.npic = 1;
    const double A = kre * lnL * (2 * bg.ne + bg.ni * (1 + 1 / Mp));
    const double u0 = b0 / std::sqrt(1 - b0 * b0), dt = 0.05;
    const int K = 10;
    std::vector<double> ux(N, u0), uy(N, 0.0), uz(N, 0.0), w(N, 1.0), q(N, -1.0);
    double dP[2][3] = {{0, 0, 0}, {0, 0, 0}}, dE[2] = {0, 0}, p0 = N * u0, e0 = N * std::sqrt(1 + u0 * u0);
    for (int k = 0; k < K; ++k) hybrid_collide(bg, N, ux.data(), uy.data(), uz.data(), w.data(), q.data(), 1.0, dt, lnL, lam, 1234 + k, dP, dE);
    double px = 0, en = 0;
    for (size_t p = 0; p < N; ++p) { px += ux[p]; en += std::sqrt(1 + ux[p] * ux[p] + uy[p] * uy[p] + uz[p] * uz[p]); }
    // |v| falls only by the energy loss to the electrons (nu_eps / 2 = nu_0^ee: |v|^3 = beta0^3 - 3 A_e t; the heavy ions only
    // deflect), the parallel momentum at nu_s(|v|) = A / |v|^3: v_par / v0 = (1 - 3 A_e t / beta0^3)^(A / (3 A_e))
    const double Ae = kre * lnL * bg.ne, ft = std::pow(1 - 3 * Ae * K * dt / (b0 * b0 * b0), A / (3 * Ae));
    const double loss = 1 - px / p0, want = 1 - ft;
    check("H5a hybrid collisions: slowing down of an electron beam in cold markers = NRL nu_s", std::abs(loss / want - 1) < 0.05,
          fmt("momentum loss %.4f, NRL %.4f", loss, want));
    const double cp = std::abs(px - p0 + dP[0][0] + dP[1][0]) / (p0 - px), ce = std::abs(en - e0 + dE[0] + dE[1]) / std::abs(en - e0);
    check("H5a hybrid collisions: particles + background conserve momentum and energy", cp < 1e-9 && ce < 1e-9, fmt("%.1e, %.1e", cp, ce));
}

// H5b. The markers take what the collisions give (full run): hot PIC electrons and cold protons in a uniform marker plasma
//      (force, pressure, heat off): after one marker step the markers' momentum and kinetic + thermal energy changed by exactly
//      the collision momentum and energy of hybrid.txt.
static void hybrid_collide_markers(Comm& comm) {
    const std::string t =
        "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 64\n ny = 16\n dx = 0.05 um\n dy = 0.05 um\n t_end = 100 fs\n}\n"
        "numerics {\n solver = irip\n mover = implicit\n shape = 2\n}\n"
        "hybrid {\n mass = 1836.15267343\n density = 30\n T_e = 10 eV\n T_i = 10 eV\n every = 10\n ppc_x = 2\n ppc_y = 2\n force = false\n pressure = false\n gamma = 1\n}\n"
        "species electrons {\n charge = -1\n mass = 1\n density = 1\n ppc_x = 4\n ppc_y = 4\n uth_x = 0.05\n uth_y = 0.05\n uth_z = 0.05\n ux = 0.02\n}\n"
        "species protons {\n charge = 1\n mass = 1836.15267343\n density = 1\n ppc_x = 4\n ppc_y = 4\n}\n"
        "output {\n dir = hybrid_tmp_out\n}\n";
    Config c = hdeck(t, tmp_deck("hybrid_tmp.deck"));
    Simulation sim(c, comm);
    sim.init();
    double k0, t0, p0[3];
    sim.hybrid->sums(k0, t0, p0);
    double s0[5] = {k0, t0, p0[0], p0[1], p0[2]};
    comm.allreduce_sum(s0, 5);
    for (int k = 0; k < 10; ++k) sim.step();
    double k1, t1, p1[3];
    sim.hybrid->sums(k1, t1, p1);
    double s1[5] = {k1, t1, p1[0], p1[1], p1[2]};
    comm.allreduce_sum(s1, 5);
    const Hybrid& H = *sim.hybrid;
    const double dp = std::abs(s1[2] - s0[2] - H.coll_impulse[0]) / std::abs(H.coll_impulse[0]);
    const double de = std::abs(s1[0] + s1[1] - s0[0] - s0[1] - H.coll_energy - H.coll_deficit) / std::abs(H.coll_energy);
    check("H5b hybrid collisions: the markers' momentum and energy change = what the collisions gave", H.msteps == 1 && dp < 1e-9 &&
          de < 1e-9 && H.coll_impulse[0] > 0 && H.coll_energy > 0, fmt("momentum %.1e, energy %.1e", dp, de));
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}

// H5c. The diagnostics force_work and pressure_work of hybrid.txt (decision 137): a drifting PIC electron beam through a marker slab
//      (collisions off, gamma = 1: the temperatures stay) gives the medium force, the slab edges the pressure. Over 3 marker steps the
//      markers' kinetic energy changes by exactly force_work + pressure_work; with pressure = false by force_work alone, pressure_work
//      staying 0. Both are nonzero in the first case.
static void hybrid_work_diag(Comm& comm) {
    for (int press = 1; press >= 0; --press) {
        const std::string t =
            "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 64\n ny = 16\n dx = 0.05 um\n dy = 0.05 um\n t_end = 100 fs\n}\n"
            "numerics {\n solver = irip\n mover = implicit\n shape = 2\n}\n"
            "hybrid {\n mass = 1836.15267343\n density = 30\n T_e = 100 eV\n T_i = 10 eV\n every = 10\n ppc_x = 2\n ppc_y = 2\n collisions = false\n gamma = 1\n"
            " profile = (x >= 1 um) * (x < 2.2 um)\n pressure = " + std::string(press ? "true" : "false") + "\n}\n"
            "species electrons {\n charge = -1\n mass = 1\n density = 1\n ppc_x = 4\n ppc_y = 4\n uth_x = 0.05\n uth_y = 0.05\n uth_z = 0.05\n ux = 0.1\n}\n"
            "species protons {\n charge = 1\n mass = 1836.15267343\n density = 1\n ppc_x = 4\n ppc_y = 4\n}\n"
            "output {\n dir = hybrid_tmp_out\n}\n";
        Config c = hdeck(t, tmp_deck("hybrid_tmp.deck"));
        Simulation sim(c, comm);
        sim.init();
        double k0, t0, p0[3];
        sim.hybrid->sums(k0, t0, p0);
        comm.allreduce_sum(&k0, 1);
        for (int k = 0; k < 30; ++k) sim.step();
        double k1, t1, p1[3];
        sim.hybrid->sums(k1, t1, p1);
        comm.allreduce_sum(&k1, 1);
        const Hybrid& H = *sim.hybrid;
        const double dk = k1 - k0, e = std::abs(dk - H.work_force - H.work_pressure) / std::abs(dk);
        if (press)
            check("H5c hybrid diagnostics: the markers' kinetic energy change = force_work + pressure_work", H.msteps == 3 && e < 1e-9 &&
                  H.work_force != 0 && H.work_pressure != 0, fmt("rel. error %.1e", e) + fmt(" (force %.2e", H.work_force) +
                  fmt(", pressure %.2e)", H.work_pressure));
        else
            check("H5c hybrid diagnostics: pressure = false: the change = force_work, pressure_work = 0", H.msteps == 3 && e < 1e-9 &&
                  H.work_pressure == 0 && H.work_force != 0, fmt("rel. error %.1e", e) + fmt(" (force %.2e)", H.work_force));
    }
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}

// H5d. numerics.filter_passes with the implicit mover (decision 137): the medium force uses T^t E, the field the particles
//     feel. E_x(y) = g y + a (-1)^j (a smooth gradient plus the Nyquist mode in y), P_y uniform, u = 0, one accumulation:
//     the impulse at the J_y nodes is dt P_y dE_x/dy. Two binomial passes keep the linear part and remove the Nyquist mode
//     exactly, so it must be dt P_y g on every interior node; without the filter it alternates by 2 a / dy around it. motional = false:
//     the charge form has no force where div P = 0 (it is refused with the filter).
static void hybrid_filter_force(Comm& comm) {
    double dev[2] = {0, 0}, ref = 0;
    for (int fp = 0; fp <= 2; fp += 2) {
        const std::string t =
            "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 16\n ny = 32\n dx = 0.05 um\n dy = 0.05 um\n t_end = 1 fs\n}\n"
            "numerics {\n solver = irip\n mover = implicit\n shape = 2\n filter_passes = " + std::to_string(fp) + "\n}\n"
            "hybrid {\n mass = 1836.15267343\n density = 30\n T_e = 100 eV\n motional = false\n ppc_x = 2\n ppc_y = 2\n collisions = false\n}\n"
            "output {\n dir = hybrid_tmp_out\n}\n";
        Config c = hdeck(t, tmp_deck("hybrid_tmp.deck"));
        Simulation sim(c, comm);
        sim.init();
        Hybrid& H = *sim.hybrid;
        const Domain& d = sim.dom;
        const double g = 0.7, a = 0.3, P = 0.02, D = d.dt();
        Fields& F = *sim.fields;
        Field* zero[5] = {&F.ey, &F.ez, &F.bx, &F.by, &F.bz};
        for (Field* z : zero) z->fill(0);
        std::vector<double> ex = F.ex.host(), py = sim.medium->P[1].host();
        std::fill(py.begin(), py.end(), 0.0);
        for (int j = 0; j < d.n[1]; ++j)
            for (int i = 0; i < d.n[0]; ++i) {
                const int jg = d.off[1] + j;
                ex[F.ex.idx(i, j, 0)] = g * jg * d.h[1] + a * (jg % 2 ? -1 : 1);
                py[sim.medium->P[1].idx(i, j, 0)] = P;
            }
        F.ex.upload(ex);
        sim.medium->P[1].upload(py);
        sim.medium->P[0].fill(0);
        sim.medium->P[2].fill(0);
        for (int b = 0; b < 3; ++b) sim.medium->u[b].fill(0);
        for (int b = 0; b < 9; ++b) H.f[b].fill(0);
        H.prev = false;
        H.accumulate(d, comm, *sim.medium, F);
        const std::vector<double> fy = H.f[3].host();
        ref = D * P * g;
        double m = 0;
        for (int j = 0; j < d.n[1]; ++j) {
            const int jg = d.off[1] + j;
            if (jg < 6 || jg > d.N[1] - 8) continue;        // the filter's Neumann ends and the open edges
            for (int i = 0; i < d.n[0]; ++i) {
                const int ig = d.off[0] + i;
                if (ig >= 4 && ig <= d.N[0] - 6) m = std::max(m, std::abs(fy[H.f[3].idx(i, j, 0)] / ref - 1));
            }
        }
        dev[fp / 2] = comm.allreduce_max(m);
    }
    check("H5d filter_passes = 2: the medium force from T^t E (Nyquist mode of E removed, gradient kept)", dev[1] < 1e-10 && dev[0] > 1,
          fmt("max rel dev %.1e", dev[1]) + fmt(" (unfiltered %.1f, the Nyquist mode)", dev[0]));
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}

// H6. collision_frequency = spitzer: (a) hybrid_spitzer_nu against the NRL formulary, nu_ei = 2.91e-6 Z n_e[cm^-3] lnL
//     T_e[eV]^-3/2 s^-1 (lnL = 5 fixed; Al, Z = 12, 10 n_c, 280 eV at 0.8 um); (b) the cap of cold solid Al (Z = 2.44, 84.5 n_c,
//     0.025 eV) against v_e / r_a in SI (v_F = hbar (3 pi^2 n_e)^1/3 / m_e); (c) a uniform marker slab: the medium's nu at the
//     nodes inside = the marker value; (d) the automatic lnL = that of the binary collision of a particle electron (coll_pair).
static void hybrid_spitzer(Comm& comm) {
    const double lam = 0.8e-6, w0 = 2 * M_PI * 299792458.0 / lam, nccm = 1.1148542e21 / 0.64;
    {
        const double ne = 10, z = 12, T = 280;
        const double got = hybrid_spitzer_nu(ne, ne / z, z, T / 510998.95, T / 510998.95, lam, 5.0);
        const double want = 2.91e-6 * z * ne * nccm * 5 * std::pow(T, -1.5) / w0;
        check("H6a Spitzer nu of a marker = NRL 2.91e-6 Z n_e lnL T^-3/2", std::abs(got / want - 1) < 2e-3, fmt("%.4f vs NRL %.4f", got, want));
    }
    {
        const double z = 2.44, ne = 84.5, ni = ne / z;
        const double hbar = 1.054571817e-34, me = 9.1093837015e-31, nm3 = ne * nccm * 1e6, nim3 = ni * nccm * 1e6;
        const double vf = hbar * std::cbrt(3 * M_PI * M_PI * nm3) / me, te = 0.025 * 1.602176634e-19;
        const double ve = std::sqrt(3 * te / me + vf * vf), ra = std::cbrt(3 / (4 * M_PI * nim3));
        const double want = ve / ra / w0, got = hybrid_spitzer_nu(ne, ni, z, 0.025 / 510998.95, 0.025 / 510998.95, lam, 0.0);
        check("H6b Spitzer nu of cold solid Al capped at v_e / r_a", std::abs(got / want - 1) < 1e-6, fmt("%.4f vs %.4f", got, want));
    }
    {
        // n_i [n_c], Z, T_e, T_i [eV]: classical and quantum b_min, lambda_D and the interatomic distance as the limit, the floor 2
        const double k0 = 2 * M_PI / lam, cs[6][4] = {{5, 11, 300, 30}, {1.0 / 11, 11, 1000, 200}, {0.9, 11, 500, 100}, {34.5, 3, 40, 8}, {1, 1, 3000, 1000}, {0.01, 12, 100, 2000}};
        double dev = 0, lo = 1e9, hi = 0;
        for (auto& a : cs) {
            const double te = a[2] / 510998.95, ti = a[3] / 510998.95, ne = a[0] * a[1], M = 49184, kre = k0 * 2.8179403262e-15;
            CollParams P;
            P.kre = kre; P.bq = 0.5 * 3.8615926796e-13 * k0; P.lt = 0; P.lnL = 0; P.angle = 0;
            const double r = std::cbrt(3 * kre / ne), d2 = std::max(1 / (ne / te + a[0] * a[1] * a[1] / ti), r * r);
            double u1[3] = {std::sqrt(3 * te), 0, 0}, u2[3] = {0, 0, 0}, L = 0;
            coll_pair(u1, u2, 1, M, -1, a[1], 0, 1, 1, d2, P, 0.5, 0.5, false, false, L);
            const double got = hybrid_coulomb_log(ne, a[0], a[1], te, ti, lam);
            dev = std::max(dev, std::abs(got / L - 1)); lo = std::min(lo, got); hi = std::max(hi, got);
        }
        // a mixture: sum Z^2 n_i / T_i of H + C
        const double mix = hybrid_coulomb_log(0.35, 0.1, 6, 500 / 510998.95, 100 / 510998.95, lam, 0.05 + 0.05 * 36), one = hybrid_coulomb_log(0.35, 0.05139, 6, 500 / 510998.95, 100 / 510998.95, lam);
        check("H6d the automatic lnL of the markers = that of the binary collisions (v^2 = 3 T_e / m)", dev < 5e-3 && lo == 2 && hi > 6 && std::abs(mix / one - 1) < 1e-4,
              fmt("max rel dev %.1e", dev) + fmt(", lnL %.2f .. %.2f", lo, hi) + fmt("; H + C %.4f = %.4f", mix, one));
    }
    const std::string t =
        "grid {\n geometry = cartesian2d\n lambda0 = 0.8 um\n nx = 64\n ny = 8\n dx = 0.02 um\n dy = 0.02 um\n t_end = 1 fs\n}\n"
        "numerics {\n solver = irip\n shape = 2\n}\n"
        "hybrid {\n density = 10\n element = Al\n charge_state = 12\n T_e = 280 eV\n T_i = 100 eV\n collision_frequency = spitzer\n ppc_x = 2\n ppc_y = 2\n"
        " profile = (x >= 0.3 um) * (x < 1 um)\n}\n"
        "output {\n dir = hybrid_tmp_out\n}\n";
    Config c = hdeck(t, tmp_deck("hybrid_tmp.deck"));
    Simulation sim(c, comm);
    sim.init();
    const double want = hybrid_spitzer_nu(10, 10.0 / 12, 12, 280 / 510998.95, 100 / 510998.95, lam, 0.0);
    const std::vector<double> nu = sim.medium->nu[0].host();
    double dev = 0;
    int cnt = 0;
    for (int j = 0; j < sim.dom.n[1]; ++j)
        for (int i = 0; i < sim.dom.n[0]; ++i) {
            const double x = (sim.dom.off[0] + i) * 0.02;   // Jx node, um
            if (x < 0.4 || x > 0.9) continue;
            dev = std::max(dev, std::abs(nu[sim.medium->nu[0].idx(i, j, 0)] / want - 1));
            ++cnt;
        }
    dev = comm.allreduce_max(dev);
    check("H6c the medium's nu inside a uniform slab = the marker value", dev < 1e-10, fmt("max rel dev %.1e (nu %.4f)", dev, want));
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}

// H6e. coulomb_log_form = multifs: (a) the medium's nu in a uniform Al slab (10 n_c, Z = 11, 500 eV) = the Braginskii rate with the
//     logarithm 4.38842433 of an independent implementation (as C10); (b) hybrid_collide: electrons take the logarithm with the
//     ions, positrons keep the automatic one or the fixed one; (c) not together with a fixed coulomb_log.
static void hybrid_log_multifs(Comm& comm) {
    const double lam = 0.8e-6, te = 500 / 510998.95, ti = 100 / 510998.95;
    auto text = [](const std::string& x) {
        return "grid {\n geometry = cartesian2d\n lambda0 = 0.8 um\n nx = 64\n ny = 8\n dx = 0.02 um\n dy = 0.02 um\n t_end = 1 fs\n}\n"
               "numerics {\n solver = irip\n shape = 2\n}\n"
               "hybrid {\n density = 10\n element = Al\n charge_state = 11\n T_e = 500 eV\n T_i = 100 eV\n collision_frequency = spitzer\n ppc_x = 2\n"
               " ppc_y = 2\n coulomb_log_form = multifs\n" + x + " profile = (x >= 0.3 um) * (x < 1 um)\n}\noutput {\n dir = hybrid_tmp_out\n}\n";
    };
    double dev = 0;
    {
        Config c = hdeck(text(""), tmp_deck("hybrid_tmp.deck"));
        Simulation sim(c, comm);
        sim.init();
        const double want = hybrid_spitzer_nu(10, 10.0 / 11, 11, te, ti, lam, 4.38842433);
        const std::vector<double> nu = sim.medium->nu[0].host();
        for (int j = 0; j < sim.dom.n[1]; ++j)
            for (int i = 0; i < sim.dom.n[0]; ++i) {
                const double x = (sim.dom.off[0] + i) * 0.02;
                if (x < 0.4 || x > 0.9) continue;
                dev = std::max(dev, std::abs(nu[sim.medium->nu[0].idx(i, j, 0)] / want - 1));
            }
        dev = comm.allreduce_max(dev);
    }
    double dp[4];
    int k = 0;
    for (const double q : {-1.0, 1.0})
        for (const int v : {0, 1}) {                  // v = 0: lnL 5 and lnl_ei = 8; 1: what it must equal
            HybridBg bg;
            bg.ni = 1; bg.zb = 11; bg.M = 49184; bg.ti = ti; bg.npic = 1;   // ions only
            std::vector<double> ux(200, 0.05), uy(200, 0.0), uz(200, 0.0), w(200, 1.0), qq(200, q);
            double dP[2][3] = {{0, 0, 0}, {0, 0, 0}}, dE[2] = {0, 0};
            if (v == 0) hybrid_collide(bg, 200, ux.data(), uy.data(), uz.data(), w.data(), qq.data(), 1.0, 0.1, 5, lam, 77, dP, dE, nullptr, 8);
            else hybrid_collide(bg, 200, ux.data(), uy.data(), uz.data(), w.data(), qq.data(), 1.0, 0.1, q < 0 ? 8 : 5, lam, 77, dP, dE);
            dp[k++] = dP[1][0];
        }
    bool refused = false;
    try { hdeck(text(" coulomb_log = 5\n"), tmp_deck("hybrid_tmp.deck")); } catch (const std::exception&) { refused = true; }
    check("H6e coulomb_log_form = multifs of the markers: nu of the medium, electrons on marker ions, not with a fixed log",
          dev < 1e-4 && dp[0] == dp[1] && dp[2] == dp[3] && dp[0] != dp[2] && dp[0] != 0 && refused, fmt("max rel dev of nu %.1e", dev) + fmt(", dP %.6e = %.6e", dp[0], dp[1]));
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}

// the total of hybrid.txt: W_field + K_medium + kinetic + thermal + rebuild + (dissipated - heat)
static double hybrid_total(Simulation& s) {
    double kin, th, p[3];
    s.hybrid->sums(kin, th, p);
    double v[2] = {kin, th};
    s.comm.allreduce_sum(v, 2);
    return field_energy_below(s, 1e300) + s.medium_energy() + v[0] + v[1] + s.hybrid->rebuild + s.medium->dissipated - s.hybrid->heat;
}
static void set_marker_vx(Simulation& s, double vx) {
    std::vector<double> u = s.hybrid->mk.get(Species::UX);
    for (double& x : u) x = vx;
    s.hybrid->mk.set(Species::UX, u);
    s.hybrid->deposit_medium(s.dom, s.comm, *s.medium);   // V of the motional terms (wp^2 unchanged)
}

// H7a. hybrid.motional (decision 138): a slab of markers |y - 1.6 um| < 0.6 um, uniform and periodic in x, moving with v_x = V
//     through a uniform static B_z = b0 (nu = 0.3 damps the plasma oscillation). The Drude electrons feel E + V x B, so the slab
//     polarizes until E_y = V b0 inside (E + V x B = 0: the moving conductor). The field energy and the Ohmic heat come from the
//     markers' kinetic energy through the u x B force: the total of hybrid.txt is conserved (2.4e-5 of the energy moved, the
//     same at dx / 2: the time levels, B^n in the drive and (B^n + B^{n+1}) / 2 in the force). The surface charges ride with the
//     slab (the convective current: surface currents sigma V along x): Gauss law at round-off. Without motional nothing happens.
static void hybrid_motional_slab(Comm& comm) {
    for (int mot = 1; mot >= 0; --mot) {
        const double V = 0.01, b0 = 1.0;
        const std::string t =
            "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 16\n ny = 64\n dx = 0.05 um\n dy = 0.05 um\n t_end = 100 fs\n}\n"
            "numerics {\n solver = irip\n shape = 2\n medium_tol = 1e-13\n}\n"
            "hybrid {\n mass = 1836.15267343\n density = 30\n collision_frequency = 0.3\n pressure = false\n gamma = 1\n every = 10\n ppc_x = 2\n ppc_y = 2\n"
            " collisions = false\n profile = (y >= 1 um) * (y < 2.2 um)\n motional = " + std::string(mot ? "true" : "false") + "\n}\n"
            "output {\n dir = hybrid_tmp_out\n}\n";
        Config c = hdeck(t, tmp_deck("hybrid_tmp.deck"));
        Simulation sim(c, comm);
        sim.init();
        const Domain& d = sim.dom;
        set_marker_vx(sim, V);
        {
            H bz(sim.fields->bz);
            for (int j = 0; j < d.n[1]; ++j)
                for (int i = 0; i < d.n[0]; ++i) bz(i, j, 0) = b0;
            bz.put(sim.fields->bz);
        }
        comm.exchange(d, {&sim.fields->bz});
        const double T0 = hybrid_total(sim), WB = field_energy_below(sim, 1e300);
        double g = 0;
        for (int n = 0; n < 300; ++n) { sim.step(); g = std::max(g, sim.gauss_drift()); }
        if (sim.hybrid->nacc > 0) sim.hybrid->advance(d, comm, *sim.medium);
        const double moved = field_energy_below(sim, 1e300) - WB + sim.medium->dissipated;
        const double bal = (hybrid_total(sim) - T0) / moved;
        double ey = 0;                                     // E_y in the middle of the slab (Ey at y = (j + 1/2) dy)
        int cnt = 0;
        {
            H e(sim.fields->ey);
            for (int j = 0; j < d.n[1]; ++j) {
                const double y = (d.lo(1) + (j + 0.5) * d.h[1]) / (2 * M_PI);
                if (std::abs(y - 1.6) < 0.3)
                    for (int i = 0; i < d.n[0]; ++i) { ey += e(i, j, 0); ++cnt; }
            }
        }
        double s[2] = {ey, double(cnt)};
        comm.allreduce_sum(s, 2);
        ey = s[0] / std::max(s[1], 1.0);
        const double ee = ey / (V * b0) - 1;
        if (mot)
            check("hybrid H7a: motional: a slab moving through B_z polarizes to E_y = V B_z (E + V x B = 0); energy from the markers; Gauss",
                  std::abs(ee) < 1e-3 && std::abs(bal) < 1e-4 && g < 1e-11 && sim.hybrid->work_force < 0,
                  fmt("E_y / (V B) - 1 = %+.1e", ee) + fmt(", energy %+.1e of the field energy + heat", bal) + fmt(", Gauss %.1e", g) +
                      fmt(", force work %.3e", sim.hybrid->work_force) + fmt(", moved %.3e", moved));
        else
            check("hybrid H7a: without motional the moving slab does not polarize", std::abs(ey) < 1e-12, fmt("E_y %.1e", ey));
    }
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}

// H7c. hybrid.motional_form (decision 138): an expanding polarized layer. A dilute slab of markers (|x - 1.6 um| < 0.6 um,
//     periodic in y; wp dt small over the run, so the Drude current hardly moves charge) carries P_x = E0 inside, E_x = E0 - P_x
//     (D = E + P = E0 uniform: Gauss holds, surface charges -+E0 at the two edges), and expands, v_x = alpha (x - 1.6 um). The
//     charge form moves the surface charges with the edges: d int P_x dx = E0 dL, L the extent of the markers (exact for a
//     linear V: the rho-weighted V of each smeared edge is V at its centroid). Measured 0.926 at L / L0 - 1 = 0.34: the
//     central transport of the sharp edge charge (R at the charges, mj their mean) is dispersive (P ripples 0.7 - 1.3 within 8
//     cells of the edges), and some charge reaches the first cell beyond the markers, where V = 0, and stays: the deficit of
//     7 %. Dense media screen this (the Drude current). The dipole form
//     conserves int P_x dx (it transports P as a density: the charges lag behind the edges), the old behaviour that stalled the
//     corona. Both conserve the total energy (to 2 % of the force work: the time levels) and the Gauss law.
static void hybrid_motional_expansion(Comm& comm) {
    for (int form = 1; form >= 0; --form) {
        const double E0 = 1e-4, Ve = 0.02;
        const std::string t =
            "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 64\n ny = 4\n dx = 0.05 um\n dy = 0.05 um\n t_end = 100 fs\n}\n"
            "numerics {\n solver = irip\n shape = 2\n medium_tol = 1e-13\n}\n"
            "hybrid {\n mass = 1836.15267343\n density = 1e-6\n collision_frequency = 0.3\n pressure = false\n gamma = 1\n every = 10\n ppc_x = 4\n ppc_y = 2\n"
            " collisions = false\n profile = (x >= 1 um) * (x < 2.2 um)\n motional = true\n motional_form = " +
            std::string(form ? "charge" : "dipole") + "\n}\n"
            "output {\n dir = hybrid_tmp_out\n}\n";
        Config c = hdeck(t, tmp_deck("hybrid_tmp.deck"));
        Simulation sim(c, comm);
        sim.init();
        const Domain& d = sim.dom;
        const double xc = 1.6 * 2 * M_PI, alpha = Ve / (0.6 * 2 * M_PI);   // k0 units
        auto extent = [&]() {
            const std::vector<double> x = sim.hybrid->mk.get(Species::X);
            double lo = 1e300, hi = -1e300;
            for (double v : x) { lo = std::min(lo, v); hi = std::max(hi, v); }
            lo = -comm.allreduce_max(-lo); hi = comm.allreduce_max(hi);
            return hi - lo;
        };
        {
            const std::vector<double> x = sim.hybrid->mk.get(Species::X);
            std::vector<double> u(x.size());
            for (size_t p = 0; p < x.size(); ++p) u[p] = alpha * (x[p] - xc);
            sim.hybrid->mk.set(Species::UX, u);
            sim.hybrid->deposit_medium(d, comm, *sim.medium);
        }
        {
            H w(sim.medium->wp2[0]), P(sim.medium->P[0]), e(sim.fields->ex);
            for (int j = 0; j < d.n[1]; ++j)
                for (int i = 0; i < d.n[0]; ++i) {
                    P(i, j, 0) = w(i, j, 0) > 0 ? E0 : 0.0;
                    e(i, j, 0) = E0 - P(i, j, 0);
                }
            P.put(sim.medium->P[0]);
            e.put(sim.fields->ex);
        }
        comm.exchange(d, {&sim.medium->P[0], &sim.fields->ex});
        auto pint = [&]() {
            H P(sim.medium->P[0]);
            double s = 0;
            for (int j = 0; j < d.n[1]; ++j)
                for (int i = 0; i < d.n[0]; ++i) s += P(i, j, 0);
            comm.allreduce_sum(&s, 1);
            s *= d.h[0] / d.N[1];
            return s;
        };
        const double L0 = extent(), I0 = pint(), T0 = hybrid_total(sim);
        double g = 0;
        for (int n = 0; n < 200; ++n) { sim.step(); g = std::max(g, sim.gauss_drift()); }
        if (sim.hybrid->nacc > 0) sim.hybrid->advance(d, comm, *sim.medium);
        const double dL = extent() - L0, grow = dL / L0, gi = (pint() - I0) / (E0 * dL);   // d int P / (E0 dL)
        const double bal = hybrid_total(sim) - T0, fw = sim.hybrid->work_force;
        const double W = E0 * E0 / 2 * L0;                 // the energy scale: the field energy the layer screens, per unit y
        if (form)
            check("hybrid H7c: charge form: the surface charges of an expanding polarized layer ride with its edges, d int P = E0 dL; energy, Gauss",
                  std::abs(gi - 1) < 0.1 && std::abs(bal) < 0.05 * std::abs(fw) && g < 1e-11,
                  fmt("L / L0 - 1 = %.4f", grow) + fmt(", d int P / (E0 dL) = %.4f", gi) + fmt("; energy %+.1e", bal) +
                      fmt(", force work %+.1e", fw) + fmt(" (E0^2 L0 / 2 = %.1e)", W) + fmt(", Gauss %.1e", g));
        else
            check("hybrid H7c: dipole form: int P stays (the charges lag behind the expanding edges); Gauss",
                  std::abs(gi) < 0.05 && std::abs(bal) < 0.05 * std::abs(fw) && g < 1e-11,
                  fmt("L / L0 - 1 = %.4f", grow) + fmt(", d int P / (E0 dL) = %.4f", gi) + fmt("; energy %+.1e", bal) +
                      fmt(", force work %+.1e", fw) + fmt(", Gauss %.1e", g));
    }
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}

// H7b. A pulse reflected by the lossless 30 n_c slab of H2 moving with v_x = +-beta (receding / approaching). The work of the
//     radiation pressure goes into the markers' kinetic energy; with motional the field pays it: the total of hybrid.txt is
//     conserved (3e-4 / 6e-4 W0 against a force work of 4e-2 W0: the time levels, halved at dx / 2); without, the total
//     changes by the force work. The reflected energy is that of a moving mirror, R0 W0 (1 - beta) / (1 + beta), because the
//     markers carry the Drude current (motional_current = markers, 10 sweeps): R / Doppler - 1 = -1.4e-3 / -3.1e-3. With
//     motional_current = grid the current stays while wp^2 moves, the re-deposit of wp^2 (rebuild) returns about the force
//     work to the medium and the mirror reflects ~R0 W0 (+3.6e-2 at beta = +0.02).
static void hybrid_motional_mirror(Comm& comm) {
    const double lam = 1.0, w = 2 * lam, x0 = 3.5 * w, xs = 7 * w;   // um
    const int rf = std::getenv("HYB_RES") ? std::atoi(std::getenv("HYB_RES")) : 1;
    double R0 = 0;
    for (int run = 0; run < 5; ++run) {   // 0: at rest; 1, 2: motional, beta = +0.02, -0.02; 3: +0.02, current on the grid; 4: without
        const double beta = run == 0 ? 0.0 : run == 2 ? -0.02 : 0.02;
        const bool mot = run >= 1 && run <= 3;
        const std::string t =
            "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = " + std::to_string(420 * rf) + "\n ny = 4\n dx = " + fmt("%.6g", 0.05 / rf) +
            " um\n dy = " + fmt("%.6g", 0.05 / rf) + " um\n boundary_x = open\n t_end = 1 ps\n}\n"
            "numerics {\n solver = irip\n shape = 2\n medium_tol = 1e-12\n}\n"
            "hybrid {\n mass = 1836.15267343\n density = 30\n pressure = false\n gamma = 1\n every = 10\n ppc_x = 2\n ppc_y = 2\n collisions = false\n"
            " profile = (x >= 14 um) * (x < 17 um)\n motional = " + std::string(mot ? "true" : "false") + (run == 3 ? "\n motional_current = grid" : "") + "\n}\n"
            "output {\n dir = hybrid_tmp_out\n}\n";
        Config c = hdeck(t, tmp_deck("hybrid_tmp.deck"));
        Simulation sim(c, comm);
        sim.init();
        const Domain& d = sim.dom;
        if (beta != 0) set_marker_vx(sim, beta);
        const double k0 = 2 * M_PI;
        {
            H ey(sim.fields->ey), bz(sim.fields->bz);
            for (int j = 0; j < d.n[1]; ++j)
                for (int i = 0; i < d.n[0]; ++i) {
                    const double x = d.lo(0) + i * d.h[0], g = 0.01 * std::exp(-std::pow((x - x0 * k0) / (w * k0), 2)) * std::cos(x - x0 * k0);
                    ey(i, j, 0) = g; bz(i, j, 0) = g;
                }
            ey.put(sim.fields->ey); bz.put(sim.fields->bz);
        }
        comm.exchange(d, {&sim.fields->ey, &sim.fields->bz});
        const double W0 = field_energy_below(sim, 1e300), T0 = hybrid_total(sim);
        const int steps = int(std::round(2 * (xs - x0) * k0 / d.h[0]));
        for (int n = 0; n < steps; ++n) sim.step();
        if (sim.hybrid->nacc > 0) sim.hybrid->advance(d, comm, *sim.medium);
        const double R = field_energy_below(sim, xs * k0) / W0, bal = (hybrid_total(sim) - T0) / W0, fw = sim.hybrid->work_force / W0;
        if (run == 0) { R0 = R; continue; }
        const double dop = R / (R0 * (1 - beta) / (1 + beta)) - 1, rb = sim.hybrid->rebuild / W0;
        const std::string nm = fmt("hybrid H7b: mirror at beta = %+.2f", beta);
        if (run == 3)
            check(nm + ", motional_current = grid: total conserved, but no Doppler shift (the current stays on the grid)",
                  std::abs(bal) < 0.02 * std::abs(fw) && std::abs(dop) > 2e-2,
                  fmt("total %+.2e W0", bal) + fmt(", force work %+.2e W0", fw) + fmt("; R / Doppler - 1 = %+.1e", dop) +
                      fmt(", rebuild %+.2e W0", rb));
        else if (mot)
            check(nm + ", motional: the field pays the work of the medium force (total conserved); reflection of a moving mirror",
                  std::abs(bal) < 0.02 * std::abs(fw) && std::abs(dop) < 5e-3,
                  fmt("total %+.2e W0", bal) + fmt(", force work %+.2e W0", fw) + fmt("; R / Doppler - 1 = %+.1e", dop) +
                      fmt(", rebuild %+.2e W0", rb));
        else
            check(nm + ", without motional: the total changes by the force work", std::abs(bal - fw) < 0.1 * std::abs(fw),
                  fmt("total %+.2e W0", bal) + fmt(", force work %+.2e W0", fw) + fmt(", R / Doppler - 1 = %+.1e", dop) + fmt(", rebuild %+.2e W0", rb));
    }
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}

// H7d. Stability of motional_current = markers: a uniform periodic medium (30 n_c and 0.5 n_c) in a static B_z = 0.1 whose
//     markers move ballistically with random velocities (v_th = 0.02), so they cross cells all the time and drive E + V x B,
//     seeded with E_y noise (1e-3), 0.5 ps (3000 steps, 1500 plasma periods at 30 n_c). The electric + medium energy must not
//     grow (max of the last quarter < 2 x that of the first), the total stays (< 1e-4 of the kinetic energy). Fitting u from 0
//     in every step made it stable: with u kept from the last step it grew x3 per 1200 steps (8.7e7 x W0 after 2 ps at
//     30 n_c, total +0.8 K0). 2 ps: markers flat at 170-230 W0 (30 n_c) and 15-30 W0 (0.5 n_c); the current on the grid grows
//     linearly to 5200 / 770 W0, without motional to 14 / 4 W0. HYB_STAB_ALL=1 adds the grid and off runs, HYB_STAB_T the time.
static void hybrid_motional_stability(Comm& comm) {
    const char* lab[3] = {"markers", "grid", "off"};
    const char* tps = std::getenv("HYB_STAB_T") ? std::getenv("HYB_STAB_T") : "0.5";
    const int nrun = std::getenv("HYB_STAB_ALL") ? 3 : 1;
    for (double dens : {30.0, 0.5})
    for (int run = 0; run < nrun; ++run) {
        const std::string t =
            "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 64\n ny = 8\n dx = 0.05 um\n dy = 0.05 um\n t_end = " +
            std::string(tps) + " ps\n}\n"
            "numerics {\n solver = irip\n shape = 2\n medium_tol = 1e-12\n}\n"
            "hybrid {\n mass = 1836.15267343\n density = " + fmt("%g", dens) + "\n pressure = false\n gamma = 1\n every = 10\n ppc_x = 2\n ppc_y = 2\n"
            " collisions = false\n motional = " + std::string(run < 2 ? "true" : "false") + (run == 1 ? "\n motional_current = grid" : "") +
            "\n}\n"
            "output {\n dir = hybrid_tmp_out\n}\n";
        Config c = hdeck(t, tmp_deck("hybrid_tmp.deck"));
        Simulation sim(c, comm);
        sim.init();
        const Domain& d = sim.dom;
        std::mt19937_64 rng(12345u + 977u * unsigned(comm.rank));
        {
            std::normal_distribution<double> g(0.0, 0.02);
            std::vector<double> ux = sim.hybrid->mk.get(Species::UX), uy = sim.hybrid->mk.get(Species::UY);
            for (size_t p = 0; p < ux.size(); ++p) { ux[p] = g(rng); uy[p] = g(rng); }
            sim.hybrid->mk.set(Species::UX, ux);
            sim.hybrid->mk.set(Species::UY, uy);
            sim.hybrid->deposit_medium(d, comm, *sim.medium);
        }
        {
            std::normal_distribution<double> g(0.0, 1e-3);
            H ey(sim.fields->ey), bz(sim.fields->bz);
            for (int j = 0; j < d.n[1]; ++j)
                for (int i = 0; i < d.n[0]; ++i) { ey(i, j, 0) = g(rng); bz(i, j, 0) = 0.1; }
            ey.put(sim.fields->ey); bz.put(sim.fields->bz);
        }
        comm.exchange(d, {&sim.fields->ey, &sim.fields->bz});
        auto we = [&]() {   // electric + medium energy
            H ex(sim.fields->ex), ey(sim.fields->ey), ez(sim.fields->ez);
            double w = 0;
            for (int j = 0; j < d.n[1]; ++j)
                for (int i = 0; i < d.n[0]; ++i) w += 0.5 * (ex(i, j, 0) * ex(i, j, 0) + ey(i, j, 0) * ey(i, j, 0) + ez(i, j, 0) * ez(i, j, 0));
            comm.allreduce_sum(&w, 1);
            return w + sim.medium_energy();
        };
        double kin, th, p[3];
        sim.hybrid->sums(kin, th, p);
        comm.allreduce_sum(&kin, 1);
        const double T0 = hybrid_total(sim), W0 = we(), dt = d.dt();
        const long nt = long(std::llround(c.t_end / dt));
        long n = 0;
        std::string series;
        double wmax[4] = {0, 0, 0, 0};
        while (!sim.finished()) {
            sim.step();
            ++n;
            const double w = we();
            const int q = std::min(3, int(4 * n / std::max(1L, nt)));
            wmax[q] = std::max(wmax[q], w);
            if (n % std::max(1L, nt / 10) == 0) series += fmt(" %.2e", w / W0);
        }
        double k1, th1, p1[3];
        sim.hybrid->sums(k1, th1, p1);
        comm.allreduce_sum(&k1, 1);
        const double bal = hybrid_total(sim) - T0;
        if (run == 0)
            check(fmt("hybrid H7d: motional_current = markers stable at %g n_c (B_z, thermal markers, E noise)", dens),
                  wmax[3] < 2 * wmax[0] && std::abs(bal) < 1e-4 * kin && std::isfinite(wmax[3]),
                  fmt("%.0f steps: max (E + medium) last / first quarter %.2f", double(n), wmax[3] / wmax[0]) +
                      fmt(", total %+.1e K0", bal / kin));
        if (comm.rank == 0 && (nrun > 1 || std::getenv("HYB_STAB_T")))
            std::printf("H7d n %g %s: %ld steps (dt %.3g), W0 %.3e, K0 %.3e; (E + medium) / W0 every tenth:%s; max per quarter / W0 "
                        "%.2e %.2e %.2e %.2e; total %+.2e W0, K / K0 - 1 %+.2e, rebuild %+.2e W0\n",
                        dens, lab[run], n, dt, W0, kin, series.c_str(), wmax[0] / W0, wmax[1] / W0, wmax[2] / W0, wmax[3] / W0,
                        bal / W0, k1 / kin - 1, sim.hybrid->rebuild / W0);
    }
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}

// ---------------------------------------------------------------- H8: ionization of the markers (hybrid.ionization)
namespace {
const double LAM8 = 1e-6, KRE8 = 2 * M_PI / LAM8 * 2.8179403262e-15, MC2EV = 510998.95;
// <sigma_k v> over a Maxwell-Juettner distribution at T (m c^2), independent of hybrid_rate_table: an integral over the momentum
// u (d^3u = 4 pi u^2 du, weight exp(-(gamma - 1) / T)), Simpson on a uniform grid of u up to (gamma - 1) = I + 60 T
double sv_ref(int Z, const std::vector<double>& ipv, int k, double T, int N = 4000) {
    const double ik = ipv[size_t(k)] / MC2EV, emax = ik + 60 * T, umax = std::sqrt(emax * (emax + 2)), h = umax / N;
    double num = 0, den = 0;
    for (int i = 0; i <= N; ++i) {
        const double u = i * h, g = std::sqrt(1 + u * u), e = g - 1, wt = (i == 0 || i == N) ? 1.0 : (i % 2 ? 4.0 : 2.0);
        const double f = u * u * std::exp(-e / T);
        den += wt * f;
        if (e > ik) num += wt * f * impact_cross_section(Z, ipv, KRE8, k, e) * u / g;
    }
    return num / den;
}
// code units of S (rate per ion = n_e [n_c] S, omega0 = 1) to cm^3 / s
double sv_cgs(double S) {
    const double c = 299792458.0, w0 = 2 * M_PI * c / LAM8, nc = 8.8541878128e-12 * 9.1093837015e-31 * w0 * w0 / (1.602176634e-19 * 1.602176634e-19);
    return S * w0 / nc * 1e6;
}
// Voronov, At. Data Nucl. Data Tables 65, 1 (1997): fits to measured electron-impact ionization rate coefficients [cm^3 / s]
double voronov(double dE, double P, double A, double X, double K, double TeV) {
    const double U = dE / TeV;
    return A * (1 + P * std::sqrt(U)) * std::pow(U, K) * std::exp(-U) / (X + U);
}
}  // namespace

// H8a. The thermal rate table <sigma_k v>(T_e) (hybrid_rate_table, interpolated by hybrid_rate) against the independent integral
//      over the momentum, for H, He and the levels of Al at several temperatures; and the RBEB rates of H and He against the
//      measured ones (Voronov's fits).
static void hybrid_ion_rates(Comm& comm) {
    if (comm.rank != 0) return;
    double dev = 0, devv = 0;
    std::string vs;
    for (const char* sym : {"H", "He", "Al"}) {
        const Element* el = find_element(sym);
        std::vector<double> S;
        hybrid_rate_table(el->Z, el->ip_eV, KRE8, S);
        for (int k = 0; k < el->Z; k += (el->Z > 2 ? 4 : 1))
            for (double TeV : {3.0, 20.0, 137.0, 1000.0, 20000.0}) {
                const double T = TeV / MC2EV, ref = sv_ref(el->Z, el->ip_eV, k, T);
                if (!(ref > 1e-30 * sv_ref(el->Z, el->ip_eV, k, 1e4 / MC2EV))) continue;   // the exp(-I/T) tail far below
                dev = std::max(dev, std::abs(hybrid_rate(S, k, el->Z, T) / ref - 1));
            }
        if (el->Z <= 2)
            for (double TeV : {10.0, 30.0, 100.0, 300.0}) {
                const double v = el->Z == 1 ? voronov(13.6, 0, 2.91e-8, 0.232, 0.39, TeV) : voronov(24.6, 0, 1.75e-8, 0.180, 0.35, TeV);
                const double r = sv_cgs(hybrid_rate(S, 0, el->Z, TeV / MC2EV)) / v - 1;
                devv = std::max(devv, std::abs(r));
                vs += std::string(" ") + sym + fmt(" %g eV: %+.2f", TeV, r) + ";";
            }
    }
    check("H8a ionization: thermal RBEB rate table vs the momentum integral (H, He, Al levels 0, 4, 8, 12; 3 eV .. 20 keV)", dev < 2e-3,
          fmt("max rel dev %.1e", dev));
    check("H8a ionization: thermal RBEB rates of H and He vs measured (Voronov 1997 fits, 10 .. 300 eV)", devv < 0.3,
          "rel dev" + vs);
}

// H8b. hybrid_thermal_ionize against the rate equations: (1) hydrogen, one level, n_i = 100 n_c, Z0 = 0.1, T_e = 20 eV: dZ/dt =
//      Z n_i <sigma v>(T_e) (1 - Z), 3/2 Z T_e = 3/2 Z0 T0 - (Z - Z0) I (RK4, rates from sv_ref): Z and T_e after 30, 100, 300
//      omega0^-1, the energy exact. (2) carbon, Z0 = 2, 300 eV, n_i = 10 n_c: the mean charge of the average-ion model (the mix
//      of floor / ceil) against the full populations N_k (RK4, energy from sum N_k C(k)), t = 100, 1000 omega0^-1.
static void hybrid_ion_thermal(Comm& comm) {
    if (comm.rank != 0) return;
    {
        const Element* el = find_element("H");
        std::vector<double> S, ip{el->ip_eV[0] / MC2EV}, ipc{0, el->ip_eV[0] / MC2EV};
        hybrid_rate_table(1, el->ip_eV, KRE8, S);
        const double ni = 100, z0 = 0.1, t0 = 20 / MC2EV, I = ip[0];
        auto temp = [&](double z) { return (1.5 * z0 * t0 - (z - z0) * I) / (1.5 * z); };
        auto dzdt = [&](double z) { const double T = temp(z); return T > 0 ? z * ni * sv_ref(1, el->ip_eV, 0, T, 2000) * (1 - z) : 0.0; };
        double zr = z0, t = 0, zm = z0, tm = t0, dev = 0, de = 0;
        std::string info;
        for (double tt : {30.0, 100.0, 300.0}) {
            const int ns = 400;
            const double h = (tt - t) / ns;
            for (int s = 0; s < ns; ++s) {
                const double k1 = dzdt(zr), k2 = dzdt(zr + 0.5 * h * k1), k3 = dzdt(zr + 0.5 * h * k2), k4 = dzdt(zr + h * k3);
                zr += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
            }
            const double c0 = hybrid_ion_cum(ipc, ip, zm), e0 = 1.5 * zm * tm;
            const double dc = hybrid_thermal_ionize(S, ip, ipc, 1, ni, zm, tm, tt - t);
            de = std::max(de, std::abs(1.5 * zm * tm + dc - e0) / e0 + std::abs(hybrid_ion_cum(ipc, ip, zm) - c0 - dc) / e0);
            t = tt;
            dev = std::max(dev, std::max(std::abs(zm / zr - 1), std::abs(tm / temp(zr) - 1)));
            info += fmt(" t %g: Z %.5f", tt, zm) + fmt(" (ref %.5f)", zr) + ";";
        }
        check("H8b ionization: hydrogen markers (Z0 0.1, 20 eV, 100 n_c) vs the rate equation (Z, T_e); energy exact", dev < 3e-3 && de < 1e-13,
              fmt("max rel dev %.1e, energy %.1e;", dev, de) + info);
    }
    {
        const Element* el = find_element("C");
        const int Z = el->Z;
        std::vector<double> S, ip(static_cast<size_t>(Z), 0.0), ipc(static_cast<size_t>(Z) + 1, 0.0);
        hybrid_rate_table(Z, el->ip_eV, KRE8, S);
        for (int k = 0; k < Z; ++k) { ip[size_t(k)] = el->ip_eV[size_t(k)] / MC2EV; ipc[size_t(k) + 1] = ipc[size_t(k)] + ip[size_t(k)]; }
        const double ni = 10, z0 = 2, t0 = 300 / MC2EV, e0 = 1.5 * z0 * t0 + ipc[2];
        // full populations N_0 .. N_Z (start: all in C2+), T_e from the energy, the rates from the table (both models alike)
        std::vector<double> N(size_t(Z) + 1, 0.0);
        N[2] = 1;
        auto zt = [&](const std::vector<double>& y) { double s = 0; for (int k = 0; k <= Z; ++k) s += k * y[size_t(k)]; return s; };
        auto der = [&](const std::vector<double>& y) {
            double z = zt(y), c = 0;
            for (int k = 0; k <= Z; ++k) c += y[size_t(k)] * ipc[size_t(k)];
            const double T = (e0 - c) / (1.5 * z);
            std::vector<double> d(y.size(), 0.0);
            if (!(T > 0)) return d;
            for (int k = 0; k < Z; ++k) {
                const double r = z * ni * hybrid_rate(S, k, Z, T) * y[size_t(k)];
                d[size_t(k)] -= r; d[size_t(k) + 1] += r;
            }
            return d;
        };
        double t = 0, zm = z0, tm = t0, dev = 0;
        std::string info;
        for (double tt : {100.0, 1000.0}) {
            const int ns = 4000;
            const double h = (tt - t) / ns;
            for (int s = 0; s < ns; ++s) {
                std::vector<double> a = der(N), b(N), c(N), e(N);
                for (size_t q = 0; q < N.size(); ++q) b[q] = N[q] + 0.5 * h * a[q];
                std::vector<double> kb = der(b);
                for (size_t q = 0; q < N.size(); ++q) c[q] = N[q] + 0.5 * h * kb[q];
                std::vector<double> kc = der(c);
                for (size_t q = 0; q < N.size(); ++q) e[q] = N[q] + h * kc[q];
                std::vector<double> kd = der(e);
                for (size_t q = 0; q < N.size(); ++q) N[q] += h / 6 * (a[q] + 2 * kb[q] + 2 * kc[q] + kd[q]);
            }
            hybrid_thermal_ionize(S, ip, ipc, Z, ni, zm, tm, tt - t);
            t = tt;
            dev = std::max(dev, std::abs(zm / zt(N) - 1));
            info += fmt(" t %g: Z %.4f", tt, zm) + fmt(" (populations %.4f)", zt(N)) + ";";
        }
        check("H8b ionization: carbon (Z0 2, 300 eV, 10 n_c): mean charge of the average-ion mix vs full populations", dev < 0.05,
              fmt("max rel dev %.3f;", dev) + info);
    }
}

// H8c. Full run: uniform hydrogen markers (ion_density 100, charge_state 0.1, T_e 20 eV; no force, pressure, PIC particles),
//      30 marker steps (dt_h 10 dt): every marker's Z and T_e = hybrid_thermal_ionize over the same time (deterministic, the
//      same values); thermal + ionization energy constant (the total of hybrid.txt without fields); sum wp^2 dV = sum Z w.
static void hybrid_ion_run(Comm& comm) {
    const std::string t =
        "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 32\n ny = 8\n dx = 0.05 um\n dy = 0.05 um\n t_end = 1000 fs\n}\n"
        "numerics {\n solver = irip\n shape = 2\n}\n"
        "hybrid {\n element = H\n ion_density = 100\n charge_state = 0.1\n T_e = 20 eV\n every = 10\n ppc_x = 2\n ppc_y = 2\n"
        " force = false\n pressure = false\n gamma = 1\n ionization = true\n}\n"
        "output {\n dir = hybrid_tmp_out\n}\n";
    Config c = hdeck(t, tmp_deck("hybrid_tmp.deck"));
    Simulation sim(c, comm);
    sim.init();
    Hybrid& H = *sim.hybrid;
    double k0, t0, p0[3];
    H.sums(k0, t0, p0);
    t0 = [&] { double x = t0; comm.allreduce_sum(&x, 1); return x; }();
    for (int k = 0; k < 300; ++k) sim.step();
    double k1, t1, p1[3];
    H.sums(k1, t1, p1);
    double s1[2] = {t1, k1};
    comm.allreduce_sum(s1, 2);
    // the reference: one marker of the start state through the same 30 marker steps
    const Element* el = find_element("H");
    std::vector<double> ip{el->ip_eV[0] / MC2EV}, ipc{0, ip[0]};
    double z = 0.1, te = 20 / MC2EV;
    for (int m = 0; m < 30; ++m) hybrid_thermal_ionize(H.rate_tab, ip, ipc, 1, 100, z, te, 10 * sim.dom.dt());
    const auto ZB = H.mk.get(H.szb), TE = H.mk.get(H.ste), W = H.mk.get(Species::W);
    double dev = 0, sz = 0;
    for (size_t p = 0; p < ZB.size(); ++p) { dev = std::max(dev, std::abs(ZB[p] / z - 1) + std::abs(TE[p] / te - 1)); sz += ZB[p] * W[p]; }
    dev = comm.allreduce_max(dev);
    comm.allreduce_sum(&sz, 1);
    double wsum = 0;
    {
        const std::vector<double> w2 = sim.medium->wp2[0].host();
        for (int j = 0; j < sim.dom.n[1]; ++j)
            for (int i = 0; i < sim.dom.n[0]; ++i) wsum += w2[sim.medium->wp2[0].idx(i, j, 0)] * sim.dom.cell_volume();
    }
    comm.allreduce_sum(&wsum, 1);
    const double eb = std::abs(s1[0] + H.ion_energy - t0) / t0;
    check("H8c ionization run: hydrogen markers follow hybrid_thermal_ionize; thermal + ionization energy constant; wp^2 = Z n_i",
          H.msteps == 30 && dev < 1e-10 && eb < 1e-12 && std::abs(wsum / sz - 1) < 1e-12 && z > 0.15 && s1[1] == 0,
          fmt("Z 0.1 -> %.4f, dev %.1e", z, dev) + fmt(", energy %.1e", eb) + fmt(", wp^2 %.1e", wsum / sz - 1));
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}

// H8d. Impact ionization of neutral markers by PIC electrons (hybrid_collide with the impact tables): 1e5 electrons of 1 keV
//      through hydrogen atoms (n_i 10 n_c, Z = 0: no Coulomb collision, only ionization): the ionized fraction = 1 - exp(-n_i
//      sigma(E) v dt) (sigma the RBEB formula), each event takes the mean lost energy from the electron.
static void hybrid_ion_impact(Comm& comm) {
    if (comm.rank != 0) return;
    const Element* el = find_element("H");
    std::vector<double> cs, te, le, ipv{el->ip_eV[0] / MC2EV};
    impact_tables(1, el->ip_eV, KRE8, cs, te, le);
    HybridBg bg;
    bg.ni = 10; bg.ne = 0; bg.zb = 0; bg.M = 1837.15; bg.npic = 1;
    const size_t N = 100000;
    const double ek = 1000 / MC2EV, g0 = 1 + ek, u0 = std::sqrt(g0 * g0 - 1), sig = impact_cross_section(1, el->ip_eV, KRE8, 0, ek);
    const double dt = 0.05 / (bg.ni * sig * u0 / g0);   // 5 % per electron
    std::vector<double> ux(N, u0), uy(N, 0.0), uz(N, 0.0), w(N, 1.0), q(N, -1.0);
    double dP[2][3] = {{0, 0, 0}, {0, 0, 0}}, dE[2] = {0, 0};
    HybridImpact im;
    im.cs = cs.data(); im.te = te.data(); im.le = le.data(); im.ip = ipv.data(); im.zmax = 1;
    hybrid_collide(bg, N, ux.data(), uy.data(), uz.data(), w.data(), q.data(), 1.0, dt, 10, LAM8, 4321, dP, dE, &im);
    const double want = N * (1 - std::exp(-bg.ni * sig * u0 / g0 * dt)), rel = im.dN / want - 1;
    double en = 0;
    for (size_t p = 0; p < N; ++p) en += std::sqrt(1 + ux[p] * ux[p] + uy[p] * uy[p] + uz[p] * uz[p]) - g0;
    const double el_loss = -en / im.dN * MC2EV;
    check("H8d ionization by PIC electrons: neutral H markers, 1 keV electrons: ionized = 1 - exp(-n sigma v dt); no Coulomb at Z = 0",
          std::abs(rel) < 4 * std::sqrt(1 / want) + 1e-3 && std::abs(dE[0]) + std::abs(dE[1]) == 0 && std::abs(en + im.dE) < 1e-9 * std::abs(en) &&
          el_loss > 13.6,
          fmt("events / expected - 1 = %+.4f", rel) + fmt(" (%.0f events), energy lost per event %.1f eV", want, el_loss));
}

// H8e. Full run: neutral hydrogen markers (ion_density 30, charge_state 0, cold) and hot drifting PIC electrons (u_th 0.05,
//      u_x 0.02): after one marker step the markers' ionizations sum w dz = ion_count >= ion_count_pic > 0 (the new electrons may ionize further), their momentum change =
//      the collision impulse, and their kinetic + thermal change + the ionization energy = the collision energy (exact).
static void hybrid_ion_markers(Comm& comm) {
    const std::string t =
        "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 64\n ny = 16\n dx = 0.05 um\n dy = 0.05 um\n t_end = 100 fs\n}\n"
        "numerics {\n solver = irip\n mover = implicit\n shape = 2\n}\n"
        "hybrid {\n element = H\n ion_density = 30\n charge_state = 0\n every = 10\n ppc_x = 2\n ppc_y = 2\n force = false\n pressure = false\n"
        " gamma = 1\n ionization = true\n}\n"
        "species electrons {\n charge = -1\n mass = 1\n density = 1\n ppc_x = 4\n ppc_y = 4\n uth_x = 0.05\n uth_y = 0.05\n uth_z = 0.05\n ux = 0.02\n}\n"
        "species protons {\n charge = 1\n mass = 1836.15267343\n density = 1\n ppc_x = 4\n ppc_y = 4\n}\n"
        "output {\n dir = hybrid_tmp_out\n}\n";
    Config c = hdeck(t, tmp_deck("hybrid_tmp.deck"));
    Simulation sim(c, comm);
    sim.init();
    Hybrid& H = *sim.hybrid;
    auto state = [&](double* s) {
        double k, th, p[3];
        H.sums(k, th, p);
        const auto ZB = H.mk.get(H.szb), W = H.mk.get(Species::W);
        double z = 0;
        for (size_t i = 0; i < ZB.size(); ++i) z += ZB[i] * W[i];
        s[0] = k; s[1] = th; s[2] = p[0]; s[3] = z;
        comm.allreduce_sum(s, 4);
    };
    double s0[4], s1[4];
    state(s0);
    for (int k = 0; k < 10; ++k) sim.step();
    state(s1);
    const double dz = s1[3] - s0[3];
    const double dq = std::abs(dz - H.ion_count) / dz, dp = std::abs(s1[2] - s0[2] - H.coll_impulse[0]) / std::abs(H.coll_impulse[0]);
    const double de = std::abs(s1[0] + s1[1] - s0[0] - s0[1] + H.ion_energy - H.coll_energy - H.coll_deficit + H.ion_deficit) / std::abs(H.coll_energy);
    check("H8e ionization by PIC electrons (run): sum w dz = the ionizations; momentum, energy (incl. ionization energy) exact",
          H.msteps == 1 && dz > 0 && dq < 1e-12 && H.ion_count_pic > 0 && H.ion_count_pic <= H.ion_count * (1 + 1e-12) && dp < 1e-9 && de < 1e-9,
          fmt("sum w dz %.3e, rel %.1e", dz, dq) + fmt(", momentum %.1e", dp) + fmt(", energy %.1e", de));
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}


// H9a. Three-body recombination (hybrid.recombination): hydrogen markers, n_i = 100 n_c (lambda0 1 um), Z0 = 0.9, T0 = 3 eV:
//      the electrons recombine and heat up to the interior equilibrium Z ~ 0.5. (1) Against the rate equation dZ/dt =
//      Z n_i sv (1 - Z) - (Z n_i)^2 sv exp(I / T) Lambda^3 / 2 Z (sv from the RBEB integral sv_ref, RK4, T from the energy)
//      at t = 0.03 .. 30 omega0^-1; (2) the end state (dt = 1e6) against Saha in SI units, Z / (1 - Z) = 2 exp(-I / T) /
//      (n_e Lambda^3), Lambda = h / sqrt(2 pi m_e T), n_e = Z n_i n_c; (3) the energy 3/2 Z T + C(Z) exact;
//      (4) kdeg as Hybrid::setup computes it = n_c Lambda^3 T^3/2 in SI.
// H9b. The floor: Al markers at solid density (n_i 34.8 n_c at 1 um), from Z = 3.5 at 2 eV with floor 3: the recombination energy
//      heats them to T = (3/2 3.5 2 eV + I_3 / 2) / (3/2 3) = 15.7 eV, where the equilibrium (Saha ~ 2) is below the floor: Z = 3
//      exactly; from Z = 3 at 5 eV nothing changes. (From Z = 5 at 5 eV the heating, 274 eV per ion, gives 60 eV and the
//      equilibrium Z 3.2 above the floor.)
static double kdeg_si(double lam) {                   // n_c Lambda^3 T^3/2 [m_e c^2], from h, m_e, e, eps0 (SI)
    const double me = 9.1093837015e-31, c = 299792458.0, e = 1.602176634e-19, h = 6.62607015e-34, eps0 = 8.8541878128e-12;
    const double w = 2 * M_PI * c / lam, nc = eps0 * me * w * w / (e * e), T = 1e-3 * me * c * c;   // any T: T^3/2 cancels
    const double L = h / std::sqrt(2 * M_PI * me * T);
    return nc * L * L * L * std::pow(1e-3, 1.5);
}
static void hybrid_recombination(Comm& comm) {
    if (comm.rank != 0) return;
    const double kd = kdeg_si(LAM8);
    {
        const Element* el = find_element("H");
        std::vector<double> S, ip{el->ip_eV[0] / MC2EV}, ipc{0, el->ip_eV[0] / MC2EV};
        hybrid_rate_table(1, el->ip_eV, KRE8, S);
        const double ni = 100, z0 = 0.9, t0 = 3 / MC2EV, I = ip[0];
        auto temp = [&](double z) { return (1.5 * z0 * t0 - (z - z0) * I) / (1.5 * z); };
        auto dzdt = [&](double z) {
            const double T = temp(z);
            if (!(T > 0)) return 0.0;
            const double sv = sv_ref(1, el->ip_eV, 0, T, 2000), ne = z * ni;
            return ne * sv * (1 - z) - ne * ne * sv * std::exp(I / T) * 0.5 * kd / (T * std::sqrt(T)) * z;
        };
        double zr = z0, t = 0, zm = z0, tm = t0, dev = 0, de = 0;
        std::string info;
        for (double tt : {0.03, 0.1, 0.3, 1.0, 30.0}) {
            const int ns = 2000;
            const double h = (tt - t) / ns;
            for (int s = 0; s < ns; ++s) {
                const double k1 = dzdt(zr), k2 = dzdt(zr + 0.5 * h * k1), k3 = dzdt(zr + 0.5 * h * k2), k4 = dzdt(zr + h * k3);
                zr += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
            }
            const double c0 = hybrid_ion_cum(ipc, ip, zm), e0 = 1.5 * zm * tm;
            const double dc = hybrid_thermal_ionize(S, ip, ipc, 1, ni, zm, tm, tt - t, kd, 0.0);
            de = std::max(de, std::abs(1.5 * zm * tm + dc - e0) / e0 + std::abs(hybrid_ion_cum(ipc, ip, zm) - c0 - dc) / e0);
            t = tt;
            dev = std::max(dev, std::max(std::abs(zm / zr - 1), std::abs(tm / temp(zr) - 1)));
            info += fmt(" t %g: Z %.5f", tt, zm) + fmt(" (ref %.5f)", zr) + ";";
        }
        check("H9a recombination: hydrogen (Z0 0.9, 3 eV, 100 n_c) vs the rate equation with detailed balance; energy exact",
              dev < 3e-3 && de < 1e-13 && zm < 0.8, fmt("max rel dev %.1e, energy %.1e;", dev, de) + info);
        const double e0 = 1.5 * zm * tm + hybrid_ion_cum(ipc, ip, zm);
        hybrid_thermal_ionize(S, ip, ipc, 1, ni, zm, tm, 1e6, kd, 0.0);
        const double e1 = 1.5 * zm * tm + hybrid_ion_cum(ipc, ip, zm);
        // Saha in SI (independent of kdeg): n_e Lambda^3 with n_e = Z n_i n_c
        const double me = 9.1093837015e-31, c = 299792458.0, e = 1.602176634e-19, h = 6.62607015e-34, eps0 = 8.8541878128e-12;
        const double w = 2 * M_PI * c / LAM8, nc = eps0 * me * w * w / (e * e), T = tm * me * c * c;
        const double L = h / std::sqrt(2 * M_PI * me * T), saha = 2 * std::exp(-I / tm) / (zm * ni * nc * L * L * L);
        const double ds = std::abs(zm / (1 - zm) / saha - 1);
        check("H9a recombination: the end state = Saha (SI, g ratio 1), energy exact", ds < 1e-6 && std::abs(e1 / e0 - 1) < 1e-13,
              fmt("Z %.5f", zm) + fmt(", T_e %.3f eV", tm * MC2EV) + fmt(", Z/(1-Z) / Saha - 1 = %.1e", ds) + fmt(", energy %.1e", e1 / e0 - 1));
    }
    {
        const Element* el = find_element("Al");
        const int Z = el->Z;
        std::vector<double> S, ip(static_cast<size_t>(Z), 0.0), ipc(static_cast<size_t>(Z) + 1, 0.0);
        hybrid_rate_table(Z, el->ip_eV, KRE8, S);
        for (int k = 0; k < Z; ++k) { ip[size_t(k)] = el->ip_eV[size_t(k)] / MC2EV; ipc[size_t(k) + 1] = ipc[size_t(k)] + ip[size_t(k)]; }
        const double ni = 34.8;
        double z = 3.5, te = 2 / MC2EV;
        const double tref = (1.5 * 3.5 * te + 0.5 * ip[3]) / (1.5 * 3);
        const double e0 = 1.5 * z * te + hybrid_ion_cum(ipc, ip, z);
        hybrid_thermal_ionize(S, ip, ipc, Z, ni, z, te, 1e4, kd, 3.0);
        const double e1 = 1.5 * z * te + hybrid_ion_cum(ipc, ip, z);
        double z2 = 3, t2 = 5 / MC2EV;
        hybrid_thermal_ionize(S, ip, ipc, Z, ni, z2, t2, 1e4, kd, 3.0);
        check("H9b recombination floor: solid Al, from Z 3.5 at 2 eV down to the floor 3 at T = 15.7 eV (analytic), from 3 no change",
              std::abs(z - 3) < 1e-6 && std::abs(te / tref - 1) < 1e-6 && std::abs(e1 / e0 - 1) < 1e-13 && z2 >= 3 && std::abs(t2 * MC2EV - 5) < 1e-9 + 1.5 * 5 * (z2 - 3),
              fmt("Z %.6f", z) + fmt(", T_e %.4f eV", te * MC2EV) + fmt(" (%.4f)", tref * MC2EV) + fmt(", energy %.1e;", e1 / e0 - 1) + fmt(" from 3: Z %.4f", z2) + fmt(", T_e %.3f eV", t2 * MC2EV));
    }
}

// H9c. Full run: Al markers (ion_density 30, charge_state 1, T_e 30 eV, lambda0 1 um), 3 long marker steps, with and without
//      recombination: kdeg of the run = the SI value; with recombination Z ends lower (Saha at 0.5 solid density and a few eV
//      is below the Z that ionization alone reaches), Z >= 1 (the floor); energy (kinetic + thermal + ionization energy) exact.
static void hybrid_recombination_run(Comm& comm) {
    double zf[2] = {0, 0}, de[2] = {0, 0}, zmin = 1e9, rec = 0, kdr = 0;
    for (int r = 0; r < 2; ++r) {
        const std::string t =
            "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 32\n ny = 8\n dx = 0.05 um\n dy = 0.05 um\n t_end = 100 fs\n}\n"
            "numerics {\n solver = irip\n shape = 2\n}\n"
            "hybrid {\n element = Al\n ion_density = 30\n charge_state = 1\n T_e = 30 eV\n every = 3000\n ppc_x = 2\n ppc_y = 2\n force = false\n"
            " pressure = false\n gamma = 1\n ionization = true\n" + std::string(r ? " recombination = true\n" : "") + "}\n"
            "output {\n dir = hybrid_tmp_out\n}\n";
        Config c = hdeck(t, tmp_deck("hybrid_tmp.deck"));
        Simulation sim(c, comm);
        sim.init();
        Hybrid& H = *sim.hybrid;
        auto state = [&](double* s) {
            double k, th, p[3];
            H.sums(k, th, p);
            const auto ZB = H.mk.get(H.szb), W = H.mk.get(Species::W);
            double z = 0, w = 0, mn = 1e9;
            for (size_t i = 0; i < ZB.size(); ++i) { z += ZB[i] * W[i]; w += W[i]; mn = std::min(mn, ZB[i]); }
            s[0] = k + th; s[1] = z; s[2] = w;
            comm.allreduce_sum(s, 3);
            return comm.allreduce_max(-mn);
        };
        double s0[3], s1[3];
        state(s0);
        for (int k = 0; k < 9000; ++k) sim.step();
        const double mn = -state(s1);
        zf[r] = s1[1] / s1[2];
        de[r] = std::abs(s1[0] - s0[0] + H.ion_energy - H.ion_deficit) / s0[0];
        if (r) { zmin = mn; rec = H.rec_count; kdr = H.kdeg; }
        if (!r && H.msteps != 3) zf[r] = -1;
    }
    const double dk = std::abs(kdr / kdeg_si(1e-6) - 1);
    check("H9c recombination (run, Al 30 eV, 30 n_c): kdeg = SI, Z lower with recombination, floor kept, energy exact",
          dk < 1e-9 && zf[1] < zf[0] - 0.01 && zmin >= 1 - 1e-12 && de[0] < 1e-12 && de[1] < 1e-12,
          fmt("kdeg %.1e;", dk) + fmt(" Z %.4f", zf[1]) + fmt(" (without %.4f)", zf[0]) + fmt(", recombinations %.3e", rec) +
              fmt(", min Z %.4f", zmin) + fmt(", energy %.1e", de[1]) + fmt(" / %.1e", de[0]));
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}
// H11a. Electron-ion heat exchange of uniform markers at rest against the rate equation in SI units (Braginskii: 3/2 n_k dT_i/dt =
//      3 (m_e / M_k) n_e nu_k (T_e - T_i), nu_k = 4 sqrt(2 pi) n_k Z_k^2 e^4 lnL / (3 (4 pi eps0)^2 sqrt(m_e) T_e^3/2)), RK4, for Al
//      and for a mixture of H and C (one T_e, one T_i). Every electron is capped at v / r_a: nu_k = the average over a Maxwellian of
//      min(C_k / v^3, v / r_a) v^2 / (3 v_t^2) x 3 (Simpson in v, SI). Third case: Al at 104 n_c and 40 eV, where the cap takes 40 %.
static void hybrid_ei(Comm& comm) {
    const double QE = 1.602176634e-19, ME = 9.1093837015e-31, KC = 8.9875517923e9, CL = 299792458.0, nc = 1.1148542e27;
    for (int cs = 0; cs < 3; ++cs) {
        const bool mix = cs == 1, cold = cs == 2;
        const double T0 = cold ? 40 : 200, I0 = cold ? 8 : 20;
        const std::string TT = cold ? " T_e = 40 eV\n T_i = 8 eV\n" : " T_e = 200 eV\n T_i = 20 eV\n";
        const std::string t =
            "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 16\n ny = 8\n dx = 0.05 um\n dy = 0.05 um\n t_end = 200 fs\n}\n"
            "numerics {\n solver = irip\n shape = 2\n}\n"
            "hybrid {\n ion_density = " + std::string(mix ? "5" : cold ? "34.7" : "4") + "\n mass = " + (mix ? "1836.15" : "49184") + "\n charge_state = " +
            (mix ? "1" : cold ? "3" : "10") + "\n" + TT + " every = 10\n force = false\n pressure = false\n gamma = 1\n"
            " collision_frequency = spitzer\n coulomb_log = 5\n heat_conduction = false\n}\n" +
            (mix ? "hybrid_ions C {\n mass = 21874.66\n charge_state = 6\n ion_density = 5\n T_e = 200 eV\n T_i = 20 eV\n}\n" : "") +
            "output {\n dir = hybrid_tmp_out\n}\n";
        Config c = hdeck(t, tmp_deck("hybrid_tmp.deck"));
        Simulation s(c, comm);
        s.init();
        double k0, e0, e1, pp[3];
        s.hybrid->sums(k0, e0, pp);
        while (!s.finished()) s.step();
        s.hybrid->sums(k0, e1, pp);
        double ev[2] = {e0, e1};
        comm.allreduce_sum(ev, 2);
        const std::vector<std::array<double, 3>> kd = mix ? std::vector<std::array<double, 3>>{{5, 1, 1836.15}, {5, 6, 21874.66}} : std::vector<std::array<double, 3>>{{cold ? 34.7 : 4.0, cold ? 3.0 : 10.0, 49184}};
        double ne = 0, nit = 0;
        for (auto& k : kd) { ne += k[0] * k[1]; nit += k[0]; }
        auto rate = [&](double te, double ti) {           // dT_i / dt [eV / s]
            double r = 0;
            for (auto& k : kd) {
                const double e2 = KC * QE * QE;
                const double C = 4 * M_PI * k[0] * nc * k[1] * k[1] * e2 * e2 * 5 / (ME * ME), ra = std::cbrt(3 / (4 * M_PI * k[0] * nc)), vt = std::sqrt(te * QE / ME);
                double nu = 0;                            // int 4 pi v^2 f_M min(C / v^3, v / r_a) v^2 / (3 v_t^2) dv: C sqrt(2 / pi) / (3 v_t^3) without the cap
                const int NV = 2000;
                for (int q = 1; q <= NV; ++q) {
                    const double v = 10 * vt * q / NV, x = v / vt;
                    nu += (q == NV ? 1 : q % 2 ? 4 : 2) * std::min(C / (v * v * v), v / ra) * x * x * x * x * std::exp(-0.5 * x * x);
                }
                nu *= std::sqrt(2 / M_PI) / 3 * (10.0 / NV) / 3;
                r += 2 / k[2] * ne * nu * (te - ti) / nit;
            }
            return r;
        };
        const double T = s.hybrid->msteps * 10 * s.dom.dt() * 1e-6 / (2 * M_PI * CL);
        const double Z = ne / nit;
        double ti = I0;
        const int N = 400;
        auto f = [&](double y) { return rate(T0 - (y - I0) / Z, y); };
        for (int q = 0; q < N; ++q) {
            const double h = T / N, a = f(ti), b = f(ti + h / 2 * a), g = f(ti + h / 2 * b), e = f(ti + h * g);
            ti += h / 6 * (a + 2 * b + 2 * g + e);
        }
        const double te = T0 - (ti - I0) / Z;
        double dev = 0;
        for (double v : s.hybrid->mk.get(s.hybrid->sti)) dev = std::max(dev, std::abs(v * 510998.95 / ti - 1));
        for (double v : s.hybrid->mk.get(s.hybrid->ste)) dev = std::max(dev, std::abs(v * 510998.95 / te - 1));
        dev = comm.allreduce_max(dev);
        check(std::string("hybrid H11a: electron-ion heat exchange vs the rate equation, ") + (mix ? "H + C" : cold ? "Al, 104 n_c, 40 eV" : "Al"),
              dev < 2e-4 && std::abs(ev[1] / ev[0] - 1) < 1e-12 && s.hybrid->ei_energy > 0,
              fmt("max rel dev %.1e", dev) + fmt(" (T_i %.0f", I0) + fmt(" -> %.2f eV", ti) + fmt(", T_e -> %.2f eV)", te) + fmt(", energy %.1e", ev[1] / ev[0] - 1));
    }
    // H11e. The cap factors by themselves: the closed form against the integral over a Maxwellian, the Fermi form against the direct
    // integral over v (Fermi: T / T_F = 0.3, 1), its limits for T >> T_F and T << T_F
    double em = 0, ef = 0, el = 0;
    for (double x : {0.05, 0.3, 1.0, 1.7, 3.0, 6.0}) {
        const double x4 = x * x * x * x;
        auto integral = [&](auto mdf, double vm) {        // int min(1, v^4 / x^4) (-df/dv) dv, the kink at x on a node
            double s = 0;
            for (int part = 0; part < 2; ++part) {
                const double a = part ? std::min(x, vm) : 0, b = part ? vm : std::min(x, vm), h = (b - a) / 4000;
                for (int q = 0; q <= 4000; ++q) {
                    const double v = a + q * h;
                    s += (q == 0 || q == 4000 ? 1 : q % 2 ? 4 : 2) * h / 3 * (part ? 1 : v * v * v * v / x4) * mdf(v);
                }
            }
            return s;
        };
        em = std::max(em, std::abs(ei_cap_factor(x4) / integral([](double v) { return v * std::exp(-0.5 * v * v); }, 12) - 1));
        for (double tf : {0.3, 1.0}) {
            double lo = -30, hi = 30;                     // eta from F_1/2(eta) = (2/3) (T_F / T)^(3/2)
            for (int q = 0; q < 60; ++q) { const double m = 0.5 * (lo + hi); (fermi_half(m) < 2.0 / 3 * std::pow(tf, -1.5) ? lo : hi) = m; }
            const double eta = lo, f0 = 1 / (1 + std::exp(-eta));
            const double r = integral([eta](double v) { const double g = 1 / (1 + std::exp(0.5 * v * v - eta)); return v * g * (1 - g); }, 14) / f0;
            ef = std::max(ef, std::abs(ei_cap_factor_fermi(x4, tf) / r - 1));
        }
        el = std::max(el, std::abs(ei_cap_factor_fermi(x4, 2500) / ei_cap_factor(x4) - 1));
    }
    const double t = 1e-3, d4 = ei_cap_factor_fermi(4 * 4 / (t * t), t), d1 = ei_cap_factor_fermi(4 * 0.25 / (t * t), t);   // v_F^4 / v_t^4 = 4 / t^2
    check("hybrid H11e: the cap v / r_a on every electron: factor vs the integral over Maxwell / Fermi distributions, limits",
          em < 1e-8 && ef < 1e-4 && el < 1e-3 && std::abs(4 * d4 - 1) < 1e-4 && std::abs(d1 - 1) < 1e-4,
          fmt("Maxwell %.1e", em) + fmt(", Fermi %.1e", ef) + fmt(", T >> T_F %.1e", el) + fmt(", T << T_F: %.5f", d4) + fmt(" (0.25), %.5f (1)", d1));
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}

// H11b-d. Electron heat conduction. b: a 1 % wave of T_e along the diagonal (constant nu) decays with g(Z) (T_e / nu) k^2 / (3/2);
//      c: nu ~ T^-3/2: the self-similar heat wave from a plane source (Zel'dovich & Raizer), T = T_m (t_0 / t)^(2/9) (1 - (x / x_f)^2)^(2/5),
//      x_f ~ t^(2/9); d: a flux far above the limit is f n_e T_e sqrt(T_e / m_e).
static void hybrid_conduction(Comm& comm) {
    auto deck = [](int nx, int ny, double dx, double tend, const std::string& more) {
        return "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = " + std::to_string(nx) + "\n ny = " + std::to_string(ny) + "\n dx = " +
               fmt("%.6g um\n dy = ", dx) + fmt("%.6g um\n t_end = ", dx) + fmt("%.6g fs\n}\n", tend) +
               "numerics {\n solver = irip\n shape = 2\n}\nhybrid {\n mass = 49184\n T_i = 0 eV\n force = false\n pressure = false\n gamma = 1\n"
               " ei_exchange = false\n heat_conduction = true\n" + more + "}\noutput {\n dir = hybrid_tmp_out\n}\n";
    };
    const double mc2 = 510998.95;
    auto thermal = [&](Simulation& s) { double k, e, p[3]; s.hybrid->sums(k, e, p); comm.allreduce_sum(&e, 1); return e; };
    double err[2];
    for (int r = 0; r < 2; ++r) {                      // b: Z = 4, T = 1 keV, nu = 0.5
        const int N = 24 << r;
        Config c = hdeck(deck(N, N, 1.6 / N, 60, " density = 4\n charge_state = 4\n T_e = 1 keV\n collision_frequency = 0.5\n heat_flux_limit = 0\n every = 2\n"), tmp_deck("hybrid_tmp.deck"));
        Simulation s(c, comm);
        s.init();
        Hybrid& H = *s.hybrid;
        const double k = 2 * M_PI / s.dom.L(0);
        auto amp = [&](bool set) {
            const auto X = H.mk.get(Species::X), Y = H.mk.get(Species::Y);
            auto T = H.mk.get(H.ste);
            double a[2] = {0, 0};
            for (size_t p = 0; p < X.size(); ++p) {
                const double sn = std::sin(k * (X[p] + Y[p]));
                if (set) T[p] *= 1 + 0.01 * sn;
                a[0] += T[p] * mc2 / 1000 * sn; a[1] += sn * sn;
            }
            if (set) H.mk.set(H.ste, T);
            comm.allreduce_sum(a, 2);
            return a[0] / a[1];
        };
        const double a0 = amp(true), e0 = thermal(s);
        while (!s.finished()) s.step();
        const double t = H.msteps * 2 * s.dom.dt(), D = 6.995 * 1000 / mc2 / 0.5 / 1.5;   // gamma_0(4) = 6.995 (Epperlein & Haines 1986)
        const double got = std::log(a0 / amp(false)) / t, want = 2 * k * k * D;
        err[r] = got / want - 1;
        if (r == 1)
            check("hybrid H11b: a wave of T_e decays with the Braginskii / Epperlein-Haines heat conductivity (Z = 4)",
                  std::abs(err[1]) < 0.03 && std::abs(thermal(s) / e0 - 1) < 1e-12,
                  fmt("rate %+.2e", err[1]) + fmt(" (%+.2e with 24 cells)", err[0]) + fmt(", decay %.2f e-foldings", got * t) + fmt(", energy %.1e", thermal(s) / e0 - 1) + fmt(", %.0f iterations", double(H.cond_iter)));
    }
    {                                                  // c: Z = 1, n_e = 40 n_c, lnL = 5, T_m = 1 keV, x_f = 1 um at t_0
        Config c = hdeck(deck(320, 4, 0.0125, 55, " density = 40\n T_e = 1 keV\n collision_frequency = spitzer\n coulomb_log = 5\n heat_flux_limit = 0\n every = 5\n"), tmp_deck("hybrid_tmp.deck"));
        Simulation s(c, comm);
        s.init();
        Hybrid& H = *s.hybrid;
        const double xc = 0.5 * s.dom.L(0), xf = 2 * M_PI, Tm = 1000 / mc2;
        // dT/dt = d/dx(a T^5/2 dT/dx): T = T_m (1 - x^2 / x_f^2)^(2/5) at t_0 = (2/9) (5/2) x_f^2 / (2 a T_m^5/2)
        const double nu = hybrid_spitzer_nu(40, 40, 1, Tm, Tm, 1e-6, 5), a = 3.203 * Tm / nu / 1.5, t0 = (2.0 / 9) * 2.5 * xf * xf / (2 * a);
        auto ref = [&](double x, double t) {
            const double g = std::pow(1 + t / t0, 2.0 / 9), u = (x - xc) / (xf * g);
            return u * u < 1 ? Tm / g * std::pow(1 - u * u, 0.4) : 0.0;
        };
        const auto X0 = H.mk.get(Species::X);
        std::vector<double> T0(X0.size());
        for (size_t p = 0; p < X0.size(); ++p) T0[p] = ref(X0[p], 0);
        H.mk.set(H.ste, T0);
        const double e0 = thermal(s);
        while (!s.finished()) s.step();
        const double t = H.msteps * 5 * s.dom.dt();
        const auto X = H.mk.get(Species::X), TE = H.mk.get(H.ste);
        double l[3] = {0, 0, 0}, tmin = 0;
        for (size_t p = 0; p < X.size(); ++p) {
            l[0] += std::abs(TE[p] - ref(X[p], t)); l[1] += ref(X[p], t); l[2] += std::abs(TE[p] - T0[p]);
            tmin = std::min(tmin, TE[p]);
        }
        comm.allreduce_sum(l, 3);
        check("hybrid H11c: nonlinear heat wave (kappa ~ T^5/2) vs the self-similar solution", l[0] / l[1] < 0.02 && l[2] / l[1] > 0.2 && tmin >= 0 && std::abs(thermal(s) / e0 - 1) < 1e-12,
              fmt("L1 %.2e", l[0] / l[1]) + fmt(" (change since the start %.2f", l[2] / l[1]) + fmt(", front 1 -> %.2f um)", std::pow(1 + t / t0, 2.0 / 9)) + fmt(", energy %.1e", thermal(s) / e0 - 1));
    }
    {                                                  // d: T = T_0 (1 + 0.5 sin k x), nu = 1e-5: heat leaves the hot half at f n T_0^3/2 on both sides
        Config c = hdeck(deck(128, 4, 0.05, 0.1, " density = 4\n T_e = 1 keV\n collision_frequency = 1e-5\n heat_flux_limit = 0.1\n every = 1\n"), tmp_deck("hybrid_tmp.deck"));
        Simulation s(c, comm);
        s.init();
        Hybrid& H = *s.hybrid;
        const double L = s.dom.L(0), T0 = 1000 / mc2;
        const auto X = H.mk.get(Species::X), W = H.mk.get(Species::W);
        auto T = H.mk.get(H.ste);
        for (size_t p = 0; p < X.size(); ++p) T[p] *= 1 + 0.5 * std::sin(2 * M_PI * X[p] / L);
        H.mk.set(H.ste, T);
        H.conduct_heat(s.dom, comm, s.dom.dt());
        const auto T1 = H.mk.get(H.ste);
        double de = 0;
        for (size_t p = 0; p < X.size(); ++p) if (X[p] < 0.5 * L) de += 1.5 * W[p] * (T[p] - T1[p]);
        comm.allreduce_sum(&de, 1);
        const double area = s.dom.L(1) * s.dom.h[2], want = 2 * 0.1 * 4 * std::pow(T0, 1.5) * area * s.dom.dt();
        check("hybrid H11d: the heat flux far above the limit = f n_e T_e sqrt(T_e / m_e)", std::abs(de / want - 1) < 0.05, fmt("flux %+.2e", de / want - 1));
    }
    std::remove(tmp_deck("hybrid_tmp.deck").c_str());
}

void test_hybrid_heat(Comm& comm) {
    hybrid_ei(comm);
    hybrid_conduction(comm);
}

void test_hybrid(Comm& comm) {
    hybrid_ion_rates(comm);
    hybrid_ion_thermal(comm);
    hybrid_ion_run(comm);
    hybrid_ion_impact(comm);
    hybrid_ion_markers(comm);
    hybrid_recombination(comm);
    hybrid_recombination_run(comm);
    hybrid_motional_slab(comm);
    hybrid_motional_expansion(comm);
    hybrid_motional_mirror(comm);
    hybrid_motional_stability(comm);
    hybrid_spitzer(comm);
    hybrid_log_multifs(comm);
    hybrid_collide_rate(comm);
    hybrid_collide_markers(comm);
    hybrid_work_diag(comm);
    hybrid_filter_force(comm);
    hybrid_rarefaction(comm);
    hybrid_pressure(comm);
    if (comm.size == 1) {                                  // H4: the Fourier shift needs the whole y period on one rank
        hybrid_facets(comm, true, 0.0);
        hybrid_facets(comm, false, 0.3);
    }
}
