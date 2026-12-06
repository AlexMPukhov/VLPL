// Hybrid fluid markers (src/hybrid.hpp, docs/specs/hybrid.md, decision 132): the deck block, the centred rarefaction of a gamma = 5/3
// slab against the analytic simple wave, the radiation pressure of a pulse reflected by a lossless overdense slab against
// (1 + R) W0 / c, and the Ohmic heat of a collisional slab in the markers' thermal energy (energy balance).
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include "common.hpp"
#include "deck.hpp"
#include "hybrid.hpp"
#include "medium.hpp"
#include "sim.hpp"

namespace {
Config hdeck(const std::string& text, const char* path) {
    if (FILE* f = std::fopen(path, "w")) { std::fputs(text.c_str(), f); std::fclose(f); }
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
        "hybrid {\n density = 4\n T_e = 20 keV\n every = 20\n ppc_x = 4\n ppc_y = 1\n profile = (x >= 6 um) * (x < 19 um)\n}\n"
        "output {\n dir = hybrid_tmp_out\n}\n";
    Config c = hdeck(t, "hybrid_tmp.deck");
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
    if (comm.rank == 0) std::remove("hybrid_tmp.deck");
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
            "hybrid {\n density = 30\n pressure = false\n gamma = 1\n every = 10\n ppc_x = 2\n ppc_y = 2\n" +
            std::string(lossy ? " collision_frequency = 0.3\n" : "") + " profile = (x >= 14 um) * (x < 17 um)\n}\n"
            "output {\n dir = hybrid_tmp_out\n}\n";
        Config c = hdeck(t, "hybrid_tmp.deck");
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
    if (comm.rank == 0) std::remove("hybrid_tmp.deck");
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
        "hybrid {\n density = 30\n pressure = false\n every = 10\n ppc_x = 2\n ppc_y = 2\n collision_frequency = " + fmt("%g", nu) + "\n profile = (x >= 17 um + 0.2845 * y) * (x < 22 um)\n}\n"
        "output {\n dir = hybrid_tmp_out\n}\n";
    Config c = hdeck(t, "hybrid_tmp.deck");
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
    if (comm.rank == 0) std::remove("hybrid_tmp.deck");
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
        "hybrid {\n density = 30\n T_e = 10 eV\n T_i = 10 eV\n every = 10\n ppc_x = 2\n ppc_y = 2\n force = false\n pressure = false\n gamma = 1\n}\n"
        "species electrons {\n charge = -1\n mass = 1\n density = 1\n ppc_x = 4\n ppc_y = 4\n uth_x = 0.05\n uth_y = 0.05\n uth_z = 0.05\n ux = 0.02\n}\n"
        "species protons {\n charge = 1\n mass = 1836.15267343\n density = 1\n ppc_x = 4\n ppc_y = 4\n}\n"
        "output {\n dir = hybrid_tmp_out\n}\n";
    Config c = hdeck(t, "hybrid_tmp.deck");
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
    if (comm.rank == 0) std::remove("hybrid_tmp.deck");
}

// H6. collision_frequency = spitzer: (a) hybrid_spitzer_nu against the NRL formulary, nu_ei = 2.91e-6 Z n_e[cm^-3] lnL
//     T_e[eV]^-3/2 s^-1 (lnL = 5 fixed; Al, Z = 12, 10 n_c, 280 eV at 0.8 um); (b) the cap of cold solid Al (Z = 2.44, 84.5 n_c,
//     0.025 eV) against v_e / r_a in SI (v_F = hbar (3 pi^2 n_e)^1/3 / m_e); (c) a uniform marker slab: the medium's nu at the
//     nodes inside = the marker value.
static void hybrid_spitzer(Comm& comm) {
    const double lam = 0.8e-6, w0 = 2 * M_PI * 299792458.0 / lam, nccm = 1.1148542e21 / 0.64;
    {
        const double ne = 10, z = 12, T = 280;
        const double got = hybrid_spitzer_nu(ne, ne / z, z, T / 510998.95, lam, 5.0);
        const double want = 2.91e-6 * z * ne * nccm * 5 * std::pow(T, -1.5) / w0;
        check("H6a Spitzer nu of a marker = NRL 2.91e-6 Z n_e lnL T^-3/2", std::abs(got / want - 1) < 2e-3, fmt("%.4f vs NRL %.4f", got, want));
    }
    {
        const double z = 2.44, ne = 84.5, ni = ne / z;
        const double hbar = 1.054571817e-34, me = 9.1093837015e-31, nm3 = ne * nccm * 1e6, nim3 = ni * nccm * 1e6;
        const double vf = hbar * std::cbrt(3 * M_PI * M_PI * nm3) / me, te = 0.025 * 1.602176634e-19;
        const double ve = std::sqrt(3 * te / me + vf * vf), ra = std::cbrt(3 / (4 * M_PI * nim3));
        const double want = ve / ra / w0, got = hybrid_spitzer_nu(ne, ni, z, 0.025 / 510998.95, lam, 0.0);
        check("H6b Spitzer nu of cold solid Al capped at v_e / r_a", std::abs(got / want - 1) < 1e-6, fmt("%.4f vs %.4f", got, want));
    }
    const std::string t =
        "grid {\n geometry = cartesian2d\n lambda0 = 0.8 um\n nx = 64\n ny = 8\n dx = 0.02 um\n dy = 0.02 um\n t_end = 1 fs\n}\n"
        "numerics {\n solver = irip\n shape = 2\n}\n"
        "hybrid {\n density = 10\n element = Al\n charge_state = 12\n T_e = 280 eV\n collision_frequency = spitzer\n ppc_x = 2\n ppc_y = 2\n"
        " profile = (x >= 0.3 um) * (x < 1 um)\n}\n"
        "output {\n dir = hybrid_tmp_out\n}\n";
    Config c = hdeck(t, "hybrid_tmp.deck");
    Simulation sim(c, comm);
    sim.init();
    const double want = hybrid_spitzer_nu(10, 10.0 / 12, 12, 280 / 510998.95, lam, 0.0);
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
    if (comm.rank == 0) std::remove("hybrid_tmp.deck");
}

void test_hybrid(Comm& comm) {
    hybrid_spitzer(comm);
    hybrid_collide_rate(comm);
    hybrid_collide_markers(comm);
    hybrid_rarefaction(comm);
    hybrid_pressure(comm);
    if (comm.size == 1) {                                  // H4: the Fourier shift needs the whole y period on one rank
        hybrid_facets(comm, true, 0.0);
        hybrid_facets(comm, false, 0.3);
    }
}
