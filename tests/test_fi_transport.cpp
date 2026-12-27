// Fast-electron transport in dense hybrid plasma (docs/specs/fi_transport.md). A relativistic electron beam
// (PIC particles, 2 MeV) crosses a DT slab of hybrid markers (src/hybrid.hpp, decision 132): the Drude medium of the markers carries
// the return current, its Ohmic heat goes into T_e, the resistive field E = eta j acts back on the beam, and the markers' collisions
// slow the beam electrons. Against independent references:
//   FT1  Ohmic heating of a uniform beam in a periodic slab, Spitzer nu(T_e): the mean T_e and the beam gamma against the coupled
//        ODEs (3/2) n_e dT/dt = (nu(T) / wp^2) j^2, n_b d gamma / dt = -(3/2) n_e dT/dt, j = n_b beta(gamma), at n_e = 1e3 and 1e4 n_c
//        (omega_p dt = 9.9 and 31: the stiff regime of the dense core). With hybrid.ei_exchange = false (all heat in the electrons)
//        and, two cases, with the exchange: the same ODEs with the ion temperature.
//   FT2  collisional slowing of a thin beam (Ohmic loss negligible) on the markers: d gamma / dt = -n_e k0 r_e lnL / beta.
//   FT3  resistive magnetic field of a Gaussian beam at fixed nu: dB_z / dt = d(eta j_x) / dy, B_z = eta t dj / dy (eta = nu / wp^2).
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include "common.hpp"
#include "deck.hpp"
#include "hybrid.hpp"
#include "lee_more.hpp"
#include "medium.hpp"
#include "sim.hpp"

namespace {
Config fdeck(const std::string& text, const std::string& path) {
    if (FILE* f = std::fopen(path.c_str(), "w")) { std::fputs(text.c_str(), f); std::fclose(f); }
    Deck dk = Deck::read(path);
    return Config::from_deck(dk);
}
std::string num(double v) {
    char b[64];
    std::snprintf(b, sizeof b, "%.10g", v);
    return b;
}
const double MEC2_EV = 510998.95;
const double M_DT = 2.5 * 1822.888486;   // mean DT ion mass [m_e]

// weighted mean gamma of species s
double mean_gamma(Simulation& s, int sp) {
    const Species& S = s.species[sp];
    const std::vector<double> ux = S.get(Species::UX), uy = S.get(Species::UY), uz = S.get(Species::UZ), w = S.get(Species::W);
    double a = 0, b = 0;
    for (size_t p = 0; p < w.size(); ++p) {
        a += w[p] * std::sqrt(1 + ux[p] * ux[p] + uy[p] * uy[p] + uz[p] * uz[p]);
        b += w[p];
    }
    a = sum_ranks(s.comm, a);
    b = sum_ranks(s.comm, b);
    return b > 0 ? a / b : 0;
}
// mean T_e of the markers [m_e c^2] (weights w: Z is the same for all)
double mean_te(Simulation& s) {
    const Hybrid& H = *s.hybrid;
    const std::vector<double> te = H.mk.get(H.ste), w = H.mk.get(Species::W);
    double a = 0, b = 0;
    for (size_t p = 0; p < w.size(); ++p) {
        a += w[p] * te[p];
        b += w[p];
    }
    a = sum_ranks(s.comm, a);
    b = sum_ranks(s.comm, b);
    return b > 0 ? a / b : 0;
}
int species_index(Simulation& s, const char* name) {
    for (size_t i = 0; i < s.species.size(); ++i)
        if (s.species[i].name == name) return int(i);
    return -1;
}
}  // namespace

// FT1. A uniform 2 MeV beam (n_b) with a uniform neutralizing ion background in a periodic DT marker slab (n_e, T_e = T_i = 100 eV,
//      Spitzer nu with lnL = 5, collisions with the PIC particles off). The medium carries the return current -j_b within nu / wp^2;
//      then E = eta j_b and the Ohmic heat eta j_b^2 goes into T_e. Reference: the coupled ODEs (RK4, nu from hybrid_spitzer_nu,
//      the same function the markers use), the beam losing exactly the heat. Checks the medium response at omega_p dt >> 1. Third case: lee_more at 1e5 n_c (degenerate,
//      the Fermi-surface rate; the step to 1e5 n_c of the density scan).
//      The box is tall (dy = 5 um, L_y = 20 um): in a box of 0.2 um the cold uniform beam filaments (B_z with one wavelength over
//      L_y, growth ~0.06 omega0 at 1e5 n_c, onset t ~ 120 seeded by noise; resistive / collisional Weibel), and the field takes the
//      energy (13 % at 1e5 n_c, 3 % at 1e4); at L_y = 20 um k_y is 100 times smaller and no mode grows in t = 300.
static void fi_ohmic(Comm& comm, double ne, double nb, double tend, int every, bool lee = false, double theta = 0.5, bool ex = false) {
    const double lam = 1e-6, te0 = 100.0 / MEC2_EV, lnl = 5;
    const double u0 = 4.8115, g0 = std::sqrt(1 + u0 * u0);   // 2 MeV kinetic
    const std::string t =
        "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 32\n ny = 4\n dx = 0.05 um\n dy = 5 um\n boundary_x = periodic\n"
        " t_end = " + num(tend / (2 * M_PI * 299792458.0 / lam) * 1e15) + " fs\n}\n"
        "numerics {\n solver = irip\n shape = 2\n" + (theta == 0.5 ? std::string() : theta < 0 ? std::string(" medium_theta = auto\n") : " medium_theta = " + num(theta) + "\n") + "}\n"
        "hybrid {\n density = " + num(ne) + "\n mass = " + num(M_DT) + "\n charge_state = 1\n T_e = 100 eV\n T_i = 100 eV\n"
        " collision_frequency = " + std::string(lee ? "lee_more" : "spitzer") + "\n coulomb_log = 5\n collisions = false\n ei_exchange = " + (ex ? "true" : "false") + "\n every = " + std::to_string(every) + "\n ppc_x = 2\n ppc_y = 2\n}\n"
        "species beam {\n charge = -1\n mass = 1\n density = " + num(nb) + "\n ppc_x = 2\n ppc_y = 2\n ux = " + num(u0) + "\n}\n"
        "species ions {\n charge = 1\n mass = 1e9\n density = " + num(nb) + "\n ppc_x = 2\n ppc_y = 2\n}\n"
        "output {\n dir = fi_tmp_out\n}\n";
    Config c = fdeck(t, tmp_deck("fi_tmp.deck"));
    Simulation sim(c, comm);
    sim.init();
    const int ib = species_index(sim, "beam");
    // the beam energy per unit of mean gamma - 1 (kinetic_energy = sum w m (gamma - 1)), to convert the field and medium energy
    double kb[1] = {sim.species[size_t(ib)].kinetic_energy()};
    comm.allreduce_sum(kb, 1);
    const double wb = kb[0] / (g0 - 1);
    while (!sim.finished()) sim.step();
    const double T = mean_te(sim), G = mean_gamma(sim, ib), tt = sim.t;
    // the beam also gives the field energy (E = eta j, the inductive start) and the medium's kinetic energy; the heat is the rest
    double wf[1] = {sim.fields->energy()};
    comm.allreduce_sum(wf, 1);
    const double gx = (wf[0] + sim.medium_energy()) / wb;
    // reference ODEs, y = (T_e, gamma, T_i); ex: (3/2) n_i dT_i/dt = 3 (m_e / M) n_e (T_e - T_i) / tau_e out of the electrons (Z = 1),
    // 1 / tau_e with the cap on every electron (hybrid_exchange_nu, checked by itself in H11e)
    auto rhs = [&](const double* y, double* f) {
        const double beta = std::sqrt(1 - 1 / (y[1] * y[1])), j = nb * beta;
        const double nu = lee ? hybrid_lee_more_nu(ne, ne, 1, y[0], y[2], lam, lnl) : hybrid_spitzer_nu(ne, ne, 1, y[0], y[2], lam, lnl);
        const double q = nu / ne * j * j;   // eta j^2, wp^2 = n_e
        f[2] = ex ? 2 / M_DT * (y[0] - y[2]) * hybrid_exchange_nu(lee, ne, ne, ne, 1, y[0], y[2], lam, lnl) : 0.0;
        f[0] = q / (1.5 * ne) - f[2];
        f[1] = -q / nb;
    };
    double y[3] = {te0, g0, te0};
    const int N = 4000;
    const double h = tt / N;
    for (int n = 0; n < N; ++n) {
        double k1[3], k2[3], k3[3], k4[3], z[3];
        rhs(y, k1);
        for (int a = 0; a < 3; ++a) z[a] = y[a] + 0.5 * h * k1[a];
        rhs(z, k2);
        for (int a = 0; a < 3; ++a) z[a] = y[a] + 0.5 * h * k2[a];
        rhs(z, k3);
        for (int a = 0; a < 3; ++a) z[a] = y[a] + h * k3[a];
        rhs(z, k4);
        for (int a = 0; a < 3; ++a) y[a] += h / 6 * (k1[a] + 2 * k2[a] + 2 * k3[a] + k4[a]);
    }
    const double eT = (T - te0) / (y[0] - te0) - 1, eG = (g0 - G - gx) / (g0 - y[1]) - 1;
    const double wpdt = std::sqrt(ne) * sim.dom.dt();
    check("FT1 Ohmic heating of DT markers by the return current of a 2 MeV beam = " + std::string(lee ? "Lee-More" : "Spitzer") + (ex ? " ODE with electron-ion exchange (n_e " : " ODE (n_e ") + num(ne) + " n_c, wp dt " + num(std::round(wpdt * 10) / 10) + (theta == 0.5 ? std::string() : theta < 0 ? std::string(", theta auto") : ", theta " + num(theta)) + ")",
          std::abs(eT) < 5e-3, fmt("T_e rise %.4g eV", (T - te0) * MEC2_EV, (y[0] - te0) * MEC2_EV) + fmt(" vs ODE %.4g eV", (y[0] - te0) * MEC2_EV) + fmt(", rel %.1e", eT));
    check("FT1 the beam loses the Ohmic heat (gamma drop - (W_field + K_medium) / W_beam vs ODE" + std::string(ex ? " with electron-ion exchange" : "") + ", n_e " + num(ne) + " n_c" + (theta == 0.5 ? std::string() : theta < 0 ? std::string(", theta auto") : ", theta " + num(theta)) + ")", std::abs(eG) < 5e-3,
          fmt("d gamma %.4g", g0 - G) + fmt(" - %.4g (field + medium)", gx) + fmt(" vs ODE %.4g", g0 - y[1]) + fmt(", rel %.1e", eG));
    std::remove(tmp_deck("fi_tmp.deck").c_str());
}

// FT2. Collisional slowing: a thin 2 MeV beam (n_b = 1e-4 n_c: Ohmic loss per electron eta n_b beta^2 negligible) in cold-ish DT
//      markers (n_e = 1e3 n_c, 100 eV, lnL = 5), collisions on, the Drude medium collisionless (nu = 0: no Ohmic loss at all). The
//      mean gamma falls at d gamma / dt = -n_e k0 r_e lnL / beta (scattering on the free electrons; the ions take m / M of it).
static void fi_stopping(Comm& comm) {
    const double lam = 1e-6, ne = 1000, nb = 1e-4, lnl = 5, tend = 300;
    const double u0 = 4.8115, g0 = std::sqrt(1 + u0 * u0), b0 = u0 / g0;
    const double k0re = 2 * M_PI * 2.8179403262e-15 / lam;
    const std::string t =
        "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 32\n ny = 4\n dx = 0.05 um\n dy = 0.05 um\n boundary_x = periodic\n"
        " t_end = " + num(tend / (2 * M_PI * 299792458.0 / lam) * 1e15) + " fs\n}\n"
        "numerics {\n solver = irip\n shape = 2\n}\n"
        "hybrid {\n density = " + num(ne) + "\n mass = " + num(M_DT) + "\n charge_state = 1\n T_e = 100 eV\n T_i = 100 eV\n"
        " collision_frequency = 0\n coulomb_log = 5\n collisions = true\n every = 2\n ppc_x = 2\n ppc_y = 2\n}\n"
        "species beam {\n charge = -1\n mass = 1\n density = " + num(nb) + "\n ppc_x = 8\n ppc_y = 8\n ux = " + num(u0) + "\n}\n"
        "species ions {\n charge = 1\n mass = 1e9\n density = " + num(nb) + "\n ppc_x = 1\n ppc_y = 1\n}\n"
        "output {\n dir = fi_tmp_out\n}\n";
    Config c = fdeck(t, tmp_deck("fi_tmp.deck"));
    Simulation sim(c, comm);
    sim.init();
    const int ib = species_index(sim, "beam");
    while (!sim.finished()) sim.step();
    const double G = mean_gamma(sim, ib);
    // the rate changes little over the run (beta 0.979 -> ~0.978): integrate d gamma / dt = -A / beta(gamma) exactly enough by RK2
    const double A = ne * k0re * lnl;
    double g = g0;
    const int N = 1000;
    const double h = sim.t / N;
    for (int n = 0; n < N; ++n) {
        const double gm = g - 0.5 * h * A / std::sqrt(1 - 1 / (g * g));
        g -= h * A / std::sqrt(1 - 1 / (gm * gm));
    }
    const double e = (g0 - G) / (g0 - g) - 1;
    (void)b0;
    check("FT2 collisional slowing of a 2 MeV beam in DT markers = n_e k0 r_e lnL / beta", std::abs(e) < 0.03,
          fmt("d gamma %.4e", g0 - G) + fmt(" vs %.4e", g0 - g) + fmt(", rel %.1e", e));
    std::remove(tmp_deck("fi_tmp.deck").c_str());
}

// FT3. Resistive magnetic field: a beam with a Gaussian profile across y (sigma = 1 um, n_b = 0.05 n_c, 2 MeV, periodic along x) in
//      markers of n_e = 100 n_c with a fixed nu = 10 (eta = nu / wp^2 = 0.1). Once the medium carries the return current
//      (time nu / wp^2... wp^2 / nu = 10), E_x = eta j_x(y) and dB_z / dt = d E_x / dy, so B_z(y, t) = eta t dj / dy; magnetic
//      diffusion (sigma^2 / eta = 400) and the beam's deflection (y shift / sigma ~ 2 %) are small at t = 20. The B_z profile
//      across y (averaged along x) against eta t dj/dy of the loaded beam profile.
static void fi_bfield(Comm& comm) {
    const double lam = 1e-6, ne = 100, nu = 10, nb = 0.05, tend = 20, sig = 1.0;   // sigma in um
    const double u0 = 4.8115, g0 = std::sqrt(1 + u0 * u0), b0 = u0 / g0;
    const int nx = 8, ny = 128;
    const double dy = 0.1, ly = ny * dy, yc = 0.5 * ly;   // um
    const std::string prof = "exp(-((y - " + num(yc) + " um) / (" + num(sig) + " um))^2 / 2)";
    const std::string t =
        "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = " + std::to_string(nx) + "\n ny = " + std::to_string(ny) +
        "\n dx = 0.1 um\n dy = " + num(dy) + " um\n boundary_x = periodic\n t_end = " + num(tend / (2 * M_PI * 299792458.0 / lam) * 1e15) + " fs\n}\n"
        "numerics {\n solver = irip\n shape = 2\n}\n"
        "hybrid {\n density = " + num(ne) + "\n mass = " + num(M_DT) + "\n charge_state = 1\n T_e = 100 eV\n T_i = 100 eV\n"
        " collision_frequency = " + num(nu) + "\n collisions = false\n every = 2\n ppc_x = 2\n ppc_y = 2\n}\n"
        "species beam {\n charge = -1\n mass = 1\n density = " + num(nb) + "\n ppc_x = 8\n ppc_y = 8\n ux = " + num(u0) + "\n"
        " density_function = " + prof + "\n}\n"
        "species ions {\n charge = 1\n mass = 1e9\n density = " + num(nb) + "\n ppc_x = 8\n ppc_y = 8\n density_function = " + prof + "\n}\n"
        "output {\n dir = fi_tmp_out\n}\n";
    Config c = fdeck(t, tmp_deck("fi_tmp.deck"));
    Simulation sim(c, comm);
    sim.init();
    while (!sim.finished()) sim.step();
    const Domain& d = sim.dom;
    H bz(sim.fields->bz);
    const double k0 = 2 * M_PI / 1.0;   // 1 / um
    const double eta = nu / ne;
    // B_z sits at (i + 1/2, j + 1/2) (the y-staggered node of E_x's curl); sum over x and compare to the analytic profile at y_j + dy/2
    std::vector<double> got(ny, 0.0);
    for (int j = 0; j < d.n[1]; ++j) {
        double s = 0;
        for (int i = 0; i < d.n[0]; ++i) s += bz(i, j, 0);
        got[d.off[1] + j] = s / nx;
    }
    comm.allreduce_sum(got.data(), ny);   // each x-rank added its columns / nx: the sum is the mean over x
    // the reference: the medium carries the return current +n_b beta f(y) (beam electrons along +x), E_x = eta n_b beta f(y), and
    // dB_z / dt = dE_x / dy, so B_z = -eta t n_b beta (y / sigma^2) f(y), at the node y_j + dy / 2 (fixed after the first run: offset
    // 0 gave L2 7.0e-2, the opposite sign L2 2.0)
    double n2 = 0, d2 = 0, gmax = 0, wmax = 0;
    for (int j = 0; j < ny; ++j) {
        const double y = (j + 0.5) * dy - yc;   // um
        const double w = -eta * sim.t * nb * b0 * y / (sig * sig) * std::exp(-0.5 * y * y / (sig * sig)) / k0;
        n2 += (got[j] - w) * (got[j] - w);
        d2 += w * w;
        gmax = std::max(gmax, std::abs(got[j]));
        wmax = std::max(wmax, std::abs(w));
    }
    const double l2 = std::sqrt(n2 / d2);
    check("FT3 resistive B_z of a Gaussian 2 MeV beam in DT markers = eta t dj/dy", l2 < 0.08 && std::abs(gmax / wmax - 1) < 0.05,
          fmt("max |B_z| %.4e", gmax) + fmt(" vs %.4e", wmax) + fmt(", L2 profile %.1e", l2));
    std::remove(tmp_deck("fi_tmp.deck").c_str());
}

// FT4. collision_frequency = lee_more (src/lee_more.hpp): (a) T >> T_F: = the Spitzer rate (same fixed lnL); (b) T << T_F: the
//      Fermi-surface rate nu = 4 pi Z^2 n_i e^4 lnL / (m^2 v_F^3) in SI, independent of T; (c) T = T_F: D against an independent
//      quadrature of F_1/2 (midpoint rule in x, bisection for eta); (d) the Lee-More logarithm of DT at 300 g/cc, 300 eV within its
//      floor and the cap; (e) a uniform marker slab with lee_more: the medium's nu = the marker value.
static void fi_lee_more(Comm& comm) {
    const double lam = 1e-6, w0 = 2 * M_PI * 299792458.0 / lam, nccm = 1.1148542e21;   // n_c [cm^-3] at 1 um
    const double ne = 6.5e4, z = 1, lnl = 5;                                             // DT at ~300 g/cc
    const double hbar = 1.054571817e-34, me = 9.1093837015e-31, qe = 1.602176634e-19, eps0 = 8.8541878128e-12;
    const double nm3 = ne * nccm * 1e6, vf = hbar * std::cbrt(3 * M_PI * M_PI * nm3) / me;
    const double tf = 0.5 * me * vf * vf / qe / MEC2_EV;                                 // T_F [m_e c^2]
    {
        const double th = 300 * tf;
        const double a = hybrid_lee_more_nu(ne, ne, z, th, 0, lam, lnl), b = hybrid_spitzer_nu(ne, ne, z, th, th, lam, lnl);
        // non-degenerate: sigma = Braginskii's n e^2 tau_e / (m alpha_0), alpha_0(Z = 1) = 0.5129: nu = alpha_0 nu_Spitzer
        check("FT4a Lee-More nu at T = 300 T_F = alpha_0(1) x Spitzer nu (Braginskii sigma)", std::abs(a / (0.5129 * b) - 1) < 3e-3,
              fmt("ratio / alpha_0 - 1 = %.1e", a / (0.5129 * b) - 1));
    }
    {
        const double e2 = qe * qe / (4 * M_PI * eps0);
        const double want = 4 * M_PI * z * z * nm3 * e2 * e2 * lnl / (me * me * vf * vf * vf) / w0;
        const double a = hybrid_lee_more_nu(ne, ne, z, 0.01 * tf, 0, lam, lnl), b = hybrid_lee_more_nu(ne, ne, z, 0.004 * tf, 0, lam, lnl);
        const double cap = std::sqrt(3 * 0.01 * tf + std::pow(vf / 299792458.0, 2)) / (std::cbrt(3 / (4 * M_PI * nm3)) * 2 * M_PI / lam);
        check("FT4b Lee-More nu at T = 0.01, 0.004 T_F = 4 pi Z^2 n_i e^4 lnL / (m^2 v_F^3)", std::abs(a / want - 1) < 2e-3 && std::abs(b / want - 1) < 2e-3,
              fmt("%.4e, ", a) + fmt("%.4e vs ", b) + fmt("%.4e (cap %.3g)", want, cap));
    }
    {
        // independent D(T = T_F): F_1/2 by the midpoint rule on [0, 80] (20000 points), eta by bisection, D = (1 + e^-eta) F / (sqrt(pi)/2)
        auto F = [](double eta) {
            const int N = 200000;
            const double h = 80.0 / N;
            double a = 0;
            for (int i = 0; i < N; ++i) {
                const double x = (i + 0.5) * h;
                a += std::sqrt(x) / (1 + std::exp(x - eta));
            }
            return a * h;
        };
        double lo = -20, hi = 20;
        for (int it = 0; it < 60; ++it) {
            const double m = 0.5 * (lo + hi);
            (F(m) < 2.0 / 3.0 ? lo : hi) = m;
        }
        const double eta = 0.5 * (lo + hi), want = (1 + std::exp(-eta)) * F(eta) / (0.5 * std::sqrt(M_PI));
        const double got = lee_more_degeneracy(1.0);
        check("FT4c Lee-More degeneracy factor D(T = T_F) = independent quadrature", std::abs(got / want - 1) < 1e-4,
              fmt("%.6f vs %.6f", got, want) + fmt(" (eta %.4f)", eta));
        // A^alpha = (4/3) F_2 / ((1 + e^-eta) F_1/2^2), F_2 by the same midpoint rule
        const int N = 200000;
        const double hh = 80.0 / N;
        double f2 = 0;
        for (int i = 0; i < N; ++i) {
            const double x = (i + 0.5) * hh;
            f2 += x * x / (1 + std::exp(x - eta));
        }
        f2 *= hh;
        const double fh = F(eta), wa = 4.0 / 3.0 * f2 / ((1 + std::exp(-eta)) * fh * fh), ga = lee_more_a_alpha(1.0);
        check("FT4c Lee-More A^alpha(T = T_F) = independent quadrature; limits 32/(3 pi) and 1", std::abs(ga / wa - 1) < 1e-4 &&
              std::abs(lee_more_a_alpha(3000) / (32 / (3 * M_PI)) - 1) < 2e-3 && std::abs(lee_more_a_alpha(0.003) - 1) < 1e-3,
              fmt("%.6f vs %.6f", ga, wa) + fmt("; %.5f, ", lee_more_a_alpha(3000)) + fmt("%.6f", lee_more_a_alpha(0.003)));
    }
    {
        const double th = 300.0 / MEC2_EV, a = hybrid_lee_more_nu(ne, ne, z, th, th, lam, 0), s = hybrid_spitzer_nu(ne, ne, z, th, th, lam, 0);
        check("FT4d DT 300 g/cc, 300 eV (T / T_F = " + num(std::round(th / tf * 100) / 100) + "): Lee-More nu finite, own logarithm",
              a > 0 && std::isfinite(a), fmt("nu %.3f, Spitzer %.3f omega0", a, s));
    }
    {
        const std::string t =
            "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 32\n ny = 4\n dx = 0.05 um\n dy = 0.05 um\n boundary_x = periodic\n t_end = 0.1 fs\n}\n"
            "numerics {\n solver = irip\n shape = 2\n}\n"
            "hybrid {\n density = 1e4\n mass = " + num(M_DT) + "\n charge_state = 1\n T_e = 200 eV\n T_i = 200 eV\n collision_frequency = lee_more\n"
            " ppc_x = 2\n ppc_y = 2\n}\n"
            "output {\n dir = fi_tmp_out\n}\n";
        Config c = fdeck(t, tmp_deck("fi_tmp.deck"));
        Simulation sim(c, comm);
        sim.init();
        const double th = 200 / MEC2_EV, want = hybrid_lee_more_nu(1e4, 1e4, 1, th, th, lam, 0);
        const std::vector<double> nu = sim.medium->nu[0].host();
        double dev = 0;
        for (int j = 0; j < sim.dom.n[1]; ++j)
            for (int i = 0; i < sim.dom.n[0]; ++i) dev = std::max(dev, std::abs(nu[sim.medium->nu[0].idx(i, j, 0)] / want - 1));
        dev = comm.allreduce_max(dev);
        check("FT4e lee_more: the medium's nu in a uniform slab = the marker value", dev < 1e-10, fmt("max rel dev %.1e (nu %.4f)", dev, want));
        std::remove(tmp_deck("fi_tmp.deck").c_str());
    }
    {
        // (f) the non-degenerate conductivity factor A^alpha g_ee against Spitzer-Haerm (independent: 32/(3 pi) gamma_E(Z),
        //     gamma_E = 0.5816, 0.6833, 0.7849, 0.9225 at Z = 1, 2, 4, 16; Spitzer & Haerm 1953) and the degenerate limit 1
        const double zs[4] = {1, 2, 4, 16}, ge[4] = {0.5816, 0.6833, 0.7849, 0.9225};
        double dmax = 0;
        std::string info;
        for (int a = 0; a < 4; ++a) {
            const double f = lee_more_sigma_factor(3000, zs[a]), w = 32 / (3 * M_PI) * ge[a];
            dmax = std::max(dmax, std::abs(f / w - 1));
            info += fmt("Z=%g: ", zs[a]) + fmt("%.3f vs %.3f; ", f, w);
        }
        const double fd = lee_more_sigma_factor(0.003, 13);
        check("FT4f Lee-More sigma factor, non-degenerate = Spitzer-Haerm (2.5 %), degenerate = 1", dmax < 0.025 && std::abs(fd - 1) < 2e-3,
              info + fmt("degenerate %.4f", fd));
    }
}

// FT5. The validity diagnostics of the Drude medium (hybrid_regime): a uniform 2 MeV beam (n_b = 0.5 n_c) in DT markers (1e3 n_c,
//      100 eV): the return-current drift v_d = n_b beta / n_e against the ion sound speed sqrt((Z T_e + 3 T_i) / M) and v_te; no
//      magnetic field (Hall parameter 0); every marker above c_s (fraction 1), none above v_te; the Hall parameter at round-off (< 1e-6; the threshold is 1).
static void fi_regime(Comm& comm) {
    const double ne = 1000, nb = 0.5, u0 = 4.8115, b0 = u0 / std::sqrt(1 + u0 * u0);
    const std::string t =
        "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 32\n ny = 4\n dx = 0.05 um\n dy = 0.05 um\n boundary_x = periodic\n t_end = 10 fs\n}\n"
        "numerics {\n solver = irip\n shape = 2\n}\n"
        "hybrid {\n density = " + num(ne) + "\n mass = " + num(M_DT) + "\n charge_state = 1\n T_e = 100 eV\n T_i = 100 eV\n"
        " collision_frequency = spitzer\n coulomb_log = 5\n collisions = false\n every = 1\n ppc_x = 2\n ppc_y = 2\n}\n"
        "species beam {\n charge = -1\n mass = 1\n density = " + num(nb) + "\n ppc_x = 2\n ppc_y = 2\n ux = " + num(u0) + "\n}\n"
        "species ions {\n charge = 1\n mass = 1e9\n density = " + num(nb) + "\n ppc_x = 2\n ppc_y = 2\n}\n"
        "output {\n dir = fi_tmp_out\n}\n";
    Config c = fdeck(t, tmp_deck("fi_tmp.deck"));
    Simulation sim(c, comm);
    sim.init();
    while (!sim.finished()) sim.step();
    double r[7];
    hybrid_regime(sim, r);
    // the reference drift from the medium current itself, summed over the owned cells (not the per-marker nearest-cell lookup of
    // hybrid_regime); at 10 fs the medium carries not yet all of the return current (fraction printed)
    const std::vector<double> jx = sim.medium->J[0].host();
    double sj[2] = {0, 0};
    for (int j = 0; j < sim.dom.n[1]; ++j)
        for (int i = 0; i < sim.dom.n[0]; ++i) { sj[0] += std::abs(jx[sim.medium->J[0].idx(i, j, 0)]); sj[1] += 1; }
    comm.allreduce_sum(sj, 2);
    const double T = mean_te(sim), vd = sj[0] / sj[1] / ne, frac = vd / (nb * b0 / ne);
    const double cs = std::sqrt((T + 3 * 100 / MEC2_EV) / M_DT), vte = std::sqrt(T);
    const double e1 = r[0] / (vd / cs) - 1, e2 = r[1] / (vd / vte) - 1;
    check("FT5 Drude validity diagnostics: v_d / c_s, v_d / v_te at the markers = mean |J_medium| / n_e; return current > 95 % of n_b beta; Hall 0",
          std::abs(e1) < 0.01 && std::abs(e2) < 0.01 && frac > 0.95 && frac < 1.01 && r[2] < 1e-6 && std::abs(r[3] - 1) < 1e-12 && r[4] == 0,
          fmt("v_d/c_s %.4f ", r[0]) + fmt("(want %.4f), ", vd / cs) + fmt("v_d/v_te %.3e ", r[1]) + fmt("(want %.3e); ", vd / vte) + fmt("medium |J| / (n_b beta) %.4f; ", frac) + fmt("fractions %.15g, ", r[3]) + fmt("%g, Hall %g", r[4], r[2]));
    std::remove(tmp_deck("fi_tmp.deck").c_str());
}

void test_fi_transport(Comm& comm) {
    fi_lee_more(comm);
    fi_ohmic(comm, 1000, 0.5, 300, 1);
    fi_ohmic(comm, 1e4, 1.6, 300, 1);
    fi_ohmic(comm, 1e5, 20, 300, 1, true);   // degenerate DT (T_F ~ 0.84 keV at 1e5 n_c): the Fermi-surface rate, omega_p dt 99
    fi_ohmic(comm, 1e5, 20, 300, 1, true, -1);   // numerics.medium_theta = auto (decision 145): the extra damping is heat too
    fi_ohmic(comm, 1e4, 1.6, 300, 1, false, 0.5, true);    // the ions take their share of the heat (hybrid.ei_exchange, decision 154)
    fi_ohmic(comm, 1e5, 20, 300, 1, true, 0.5, true);
    fi_stopping(comm);
    fi_bfield(comm);
    fi_regime(comm);
}
