// Luminosity of two colliding beams (docs/specs/luminosity.md, decision 126): every step, the macro-particles of the
// two species are binned on the grid (NGP, `cells` grid cells per bin and axis); every pair (i, j) of one bin adds
//   dL = N_i N_j F_ij c dt / V_bin,   F = sqrt(|b_i - b_j|^2 - |b_i x b_j|^2)   (b = v / c, the flux factor; 2 head-on)
// at the pair's centre-of-mass energy E_cm = m c^2 sqrt(2 (1 + gamma_i gamma_j - u_i . u_j)) (equal masses).
// Output: lumi_<name>.txt (per step and cumulative: L, L(E_cm > 0.99 E0), L(E_cm > 0.8 E0), per bunch crossing, m^-2)
// and lumi_spectrum_<name>.txt (dL per E_cm / E0 bin at the end). Cart3D; host code (particles copied every step).
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "deck.hpp"
#include "pipeline.hpp"

struct LumiConfig {
    std::string name, species1, species2;
    int cells[3] = {1, 1, 1};      // grid cells per bin along x, y, z
    double e0_gev = 0;             // nominal E_cm (0: 2 sqrt(gamma1 gamma2) m c^2 of the mean gammas at the start)
    int bins = 210;                // spectrum bins of E_cm / E0 on [0, 1.05]
};
std::vector<LumiConfig> lumi_from_deck(const Deck& d);

// The luminosity sum of one step in code units (sum over pairs of w_i w_j F; multiply by dt / V_bin and the unit
// factors), with the pairs binned in E_cm / e0 (hist: bins on [0, 1.05], summed into); positions in code units.
// Exposed for the unit test (tests/test_lumi.cpp).
struct LumiStep { double L = 0, L99 = 0, L80 = 0, pairs = 0; };
struct LumiParticles { std::vector<double> x, y, z, ux, uy, uz, w; };
LumiStep lumi_pairs(const LumiParticles& a, const LumiParticles& b, const double bin[3], double e0_mc2,
                    std::vector<double>& hist);

std::unique_ptr<Operator> make_lumi_operator(const LumiConfig& c);
