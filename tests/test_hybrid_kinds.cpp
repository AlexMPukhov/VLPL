// Several kinds of hybrid markers in one fluid (decision 140, docs/specs/hybrid.md "Several ion species"): block hybrid is kind 0,
// every block hybrid_ions <name> one more kind. References: the one-kind code (a D-T mixture is a single fluid of the mean ion
// mass), the analytic mixed temperature, NRL's Spitzer rate with Z_eff = sum Z^2 n / sum Z n.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include "common.hpp"
#include "deck.hpp"
#include "hybrid.hpp"
#include "medium.hpp"
#include "sim.hpp"

namespace {
Config kdeck(const std::string& text) {
    const std::string p = tmp_deck("hybrid_kinds_tmp.deck");
    if (FILE* f = std::fopen(p.c_str(), "w")) { std::fputs(text.c_str(), f); std::fclose(f); }
    return Config::from_deck(Deck::read(p));
}
// per kind (k = -1: all markers): sum w, w x, w x^2, w v, w v^2, w T_e, w (M + Z) v^2 / 2
void kind_moments(Simulation& s, int k, double m[7]) {
    Hybrid& H = *s.hybrid;
    const auto X = H.mk.get(Species::X), V = H.mk.get(Species::UX), W = H.mk.get(Species::W), TE = H.mk.get(H.ste), ZB = H.mk.get(H.szb);
    const std::vector<int> kd = H.marker_kinds();
    for (int r = 0; r < 7; ++r) m[r] = 0;
    for (size_t p = 0; p < W.size(); ++p) {
        if (k >= 0 && kd[p] != k) continue;
        const double w = W[p], M = H.kinds[size_t(kd[p])].M;
        m[0] += w; m[1] += w * X[p]; m[2] += w * X[p] * X[p]; m[3] += w * V[p]; m[4] += w * V[p] * V[p]; m[5] += w * TE[p];
        m[6] += 0.5 * w * (M + ZB[p]) * V[p] * V[p];
    }
    s.comm.allreduce_sum(m, 7);
}
}  // namespace

// H10a. A D-T slab (n_D = n_T = 2 n_c, T_e = 20 keV) expands into vacuum: D and T markers stay together (the pressure step gives
//      all markers at a place the same acceleration), and the run equals one kind of the mean mass (M_D + M_T) / 2 at 4 n_c.
static void kinds_dt(Comm& comm) {
    double mD = 3670.483, mT = 5496.922;
    if (std::getenv("HYB10_EQ")) mD = mT = 0.5 * (mD + mT);   // diagnostics: equal masses
    auto run = [&](bool two, double m[3][7]) {
        const std::string g =
            "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 200\n ny = 4\n dx = 0.05 um\n dy = 0.05 um\n boundary_x = open\n t_end = 300 fs\n}\n"
            "numerics {\n solver = irip\n shape = 2\n}\n";
        const std::string h = two
            ? "hybrid {\n mass = " + fmt("%.6f", mD) + "\n ion_density = 2\n T_e = 20 keV\n every = 20\n ppc_x = 4\n ppc_y = 1\n"
              " profile = (x >= 3 um) * (x < 9 um)\n}\nhybrid_ions T {\n mass = " + fmt("%.6f", mT) + "\n ion_density = 2\n}\n"
            : "hybrid {\n mass = " + fmt("%.6f", 0.5 * (mD + mT)) + "\n ion_density = 4\n T_e = 20 keV\n every = 20\n ppc_x = 4\n ppc_y = 1\n"
              " profile = (x >= 3 um) * (x < 9 um)\n}\n";
        Config c = kdeck(g + h + "output {\n dir = hybrid_kinds_tmp_out\n}\n");
        Simulation s(c, comm);
        s.init();
        while (!s.finished()) s.step();
        kind_moments(s, -1, m[0]);
        if (two) { kind_moments(s, 0, m[1]); kind_moments(s, 1, m[2]); }
    };
    double a[3][7], b[3][7];
    run(true, a);
    run(false, b);
    // co-moving: the weight-normalized moments of D and T; the mixture against one kind: every moment
    double dk = 0, d1 = 0;
    for (int r = 1; r < 6; ++r) {
        const double sc = std::abs(b[0][r] / b[0][0]) + (r == 3 ? std::sqrt(b[0][4] / b[0][0]) : 0.0) + 1e-300;
        dk = std::max(dk, std::abs(a[1][r] / a[1][0] - a[2][r] / a[2][0]) / sc);
    }
    for (int r = 0; r < 7; ++r) {
        const double sc = std::abs(b[0][r]) + (r == 3 ? std::sqrt(b[0][0] * b[0][4]) : 0.0) + 1e-300;
        d1 = std::max(d1, std::abs(a[0][r] - b[0][r]) / sc);
        if (std::getenv("HYB10_DBG") && comm.rank == 0) std::printf("  moment %d: mixture %.15e one kind %.15e rel %.2e\n", r, a[0][r], b[0][r], (a[0][r] - b[0][r]) / sc);
    }
    const double vrms = std::sqrt(b[0][4] / b[0][0]), spread = std::sqrt(b[0][2] / b[0][0] - std::pow(b[0][1] / b[0][0], 2));
    check("hybrid H10a: D-T markers co-move (mean x, x^2, v, v^2, T_e per kind equal); the mixture = one kind of the mean mass",
          dk < 1e-12 && d1 < 1e-10 && vrms > 0,
          fmt("D vs T %.1e", dk) + fmt(", mixture vs one kind %.1e", d1) + fmt(" (v_rms %.2e c,", vrms) + fmt(" x spread %.1f k0^-1)", spread));
    std::remove(tmp_deck("hybrid_kinds_tmp.deck").c_str());
}

// H10b. Two kinds with different T_e, T_i, Z at rest (no force, no pressure, gamma = 1): one step makes T_e the electron-weighted
//      and T_i the ion-weighted mean of the cell (H: Z 1, n_i 1, 1 keV / 100 eV; C: Z 6, n_i 0.5, 100 eV / 300 eV: T_e 325 eV,
//      T_i 166.67 eV), the thermal energy is kept; with equilibrate = false nothing changes.
static void kinds_equilibrate(Comm& comm) {
    for (int on = 1; on >= 0; --on) {
        const std::string t =
            "grid {\n geometry = cartesian2d\n lambda0 = 1 um\n nx = 16\n ny = 8\n dx = 0.05 um\n dy = 0.05 um\n t_end = 0.05 fs\n}\n"
            "numerics {\n solver = irip\n shape = 2\n}\n"
            "hybrid {\n mass = 1836.15\n ion_density = 1\n T_e = 1 keV\n T_i = 100 eV\n every = 1\n force = false\n pressure = false\n"
            " gamma = 1\n ppc_x = 2\n ppc_y = 2\n equilibrate = " + std::string(on ? "true" : "false") + "\n}\n"
            "hybrid_ions C {\n mass = 21874.66\n charge_state = 6\n ion_density = 0.5\n T_e = 100 eV\n T_i = 300 eV\n}\n"
            "output {\n dir = hybrid_kinds_tmp_out\n}\n";
        Config c = kdeck(t);
        Simulation s(c, comm);
        s.init();
        Hybrid& H = *s.hybrid;
        auto eth = [&]() {
            const auto W = H.mk.get(Species::W), TE = H.mk.get(H.ste), TI = H.mk.get(H.sti), ZB = H.mk.get(H.szb);
            double e = 0;
            for (size_t p = 0; p < W.size(); ++p) e += 1.5 * W[p] * (ZB[p] * TE[p] + TI[p]);
            comm.allreduce_sum(&e, 1);
            return e;
        };
        const double e0 = eth();
        s.step();
        const double e1 = eth(), mc2 = 510998.95;
        const auto TE = H.mk.get(H.ste), TI = H.mk.get(H.sti);
        const std::vector<int> kd = H.marker_kinds();
        double dev = 0;
        for (size_t p = 0; p < TE.size(); ++p) {
            const double we = on ? 325.0 : (kd[p] ? 100.0 : 1000.0), wi = on ? 250.0 / 1.5 : (kd[p] ? 300.0 : 100.0);
            dev = std::max(dev, std::max(std::abs(TE[p] * mc2 / we - 1), std::abs(TI[p] * mc2 / wi - 1)));
        }
        dev = comm.allreduce_max(dev);
        const double de = std::abs(e1 / e0 - 1);
        if (on)
            check("hybrid H10b: equilibrate: T_e = electron-weighted, T_i = ion-weighted mean of the cell; thermal energy kept",
                  dev < 1e-12 && de < 1e-13 && H.equil_energy > 0, fmt("max dev %.1e", dev) + fmt(", energy %.1e", de) +
                  fmt(", moved %.3e", H.equil_energy / e0) + " of it");
        else
            check("hybrid H10b: equilibrate = false: every kind keeps its T_e, T_i", dev < 1e-12 && de < 1e-13 && H.equil_energy == 0,
                  fmt("max dev %.1e", dev));
    }
    std::remove(tmp_deck("hybrid_kinds_tmp.deck").c_str());
}

// H10c. Spitzer nu of a mixture (H: Z 1, n_i 4; C: Z 6, n_i 1; n_e 10, T_e 280 eV, ln Lambda 5) in a uniform slab: the medium's
//      nu = NRL 2.91e-6 Z_eff n_e ln Lambda T^-3/2 with Z_eff = sum Z^2 n / sum Z n = 4.
static void kinds_spitzer(Comm& comm) {
    const double lam = 0.8e-6, w0 = 2 * M_PI * 299792458.0 / lam, nccm = 1.1148542e21 / 0.64;
    const std::string t =
        "grid {\n geometry = cartesian2d\n lambda0 = 0.8 um\n nx = 64\n ny = 8\n dx = 0.02 um\n dy = 0.02 um\n t_end = 1 fs\n}\n"
        "numerics {\n solver = irip\n shape = 2\n}\n"
        "hybrid {\n ion_density = 4\n element = H\n charge_state = 1\n T_e = 280 eV\n collision_frequency = spitzer\n coulomb_log = 5\n"
        " ppc_x = 2\n ppc_y = 2\n profile = (x >= 0.3 um) * (x < 1 um)\n}\n"
        "hybrid_ions C {\n element = C\n charge_state = 6\n ion_density = 1\n}\n"
        "output {\n dir = hybrid_kinds_tmp_out\n}\n";
    Config c = kdeck(t);
    Simulation sim(c, comm);
    sim.init();
    const double T = 280, nrl = 2.91e-6 * 4 * 10 * nccm * 5 * std::pow(T, -1.5) / w0;
    const double code = 4 * hybrid_spitzer_nu(10, 5, 1, T / 510998.95, T / 510998.95, lam, 5.0);   // nu ~ Z n_e: Z_eff times the Z = 1 rate
    const std::vector<double> nu = sim.medium->nu[0].host();
    double dev = 0;
    for (int j = 0; j < sim.dom.n[1]; ++j)
        for (int i = 0; i < sim.dom.n[0]; ++i) {
            const double x = (sim.dom.off[0] + i) * 0.02;
            if (x < 0.4 || x > 0.9) continue;
            dev = std::max(dev, std::abs(nu[sim.medium->nu[0].idx(i, j, 0)] / code - 1));
        }
    dev = comm.allreduce_max(dev);
    check("hybrid H10c: Spitzer nu of an H-C mixture = Z_eff n_e rate (Z_eff = sum Z^2 n / sum Z n = 4); vs NRL",
          dev < 1e-10 && std::abs(code / nrl - 1) < 2e-3, fmt("max rel dev %.1e", dev) + fmt(", code / NRL - 1 = %.1e", code / nrl - 1));
    std::remove(tmp_deck("hybrid_kinds_tmp.deck").c_str());
}

void test_hybrid_kinds(Comm& comm) {
    kinds_equilibrate(comm);
    kinds_spitzer(comm);
    kinds_dt(comm);
}
