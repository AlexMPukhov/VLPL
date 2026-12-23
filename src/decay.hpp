#pragma once
// Decay of unstable particles (decision 135, docs/specs/species.md "Unstable particles"): every step, before the push, a
// macro-particle of a species with decay = true decays with probability
//     P = 1 - exp(-dt / (gamma tau)),   gamma = sqrt(1 + u^2) at u^{n-1/2},
// tau the proper lifetime (dt / gamma is the proper time of the step: Lorentz invariant, so the boosted frame needs nothing
// more). The random number of a particle is a counter-based hash of (seed, step, species, particle id): the result does not
// depend on the number of threads, ranks or GPUs, nor on the order of the particles.
// Without products the macro-particle is removed: its charge leaves the deposit at x^n (its current up to there was
// deposited; the field keeps the Gauss law of the charge that was there, as for metal.particles = absorb).
// Products (decision 136, `decay_products`): a decaying pion pi+- -> mu+- nu_mu (branching taken as 100 %) becomes one muon
// macro-particle of the same weight at the same position in the muon species (the macro-particle count never grows; the
// neutrino is not followed). In the pion rest frame the muon has p* = (m_pi^2 - m_mu^2) / (2 m_pi) = 29.792 MeV/c, isotropic
// (two more hashes of the particle id), boosted with the pion's u^{n-1/2}. The muon keeps the id of the pion (its own decay
// draws from the muon species' stream) and, if its species carries spin (s0 s1 s2), is fully polarized along -q p* in the
// pion rest frame (helicity -1 for mu+, +1 for mu-), converted to the rest frame reached from the simulation frame.
// Same charge q w at the same x^n: the deposit of the next push starts where the pion was, the Gauss law is unchanged.
// Muons (decision 136, Alexander: "yes, add the muon product too"): mu+- -> e+- nu nu (neutrinos not followed); one muon
// macro-particle becomes one electron / positron macro-particle of the same weight at the same position. In the muon rest
// frame the electron energy follows the Michel spectrum dN/dx = 2 x^2 (3 - 2x), x = E / E_max, E_max = (m_mu^2 + m_e^2) /
// (2 m_mu) = 52.83 MeV (m_e neglected in the shape; |p| = sqrt(E^2 - m_e^2)); isotropic for a muon without spin; for a
// muon species with spin (polarization P = |s| along s) dN ~ x^2 [(3 - 2x) +- P cos(theta) (2x - 1)], + for mu+ (the
// positron preferentially along the muon spin, as used in muSR), - for mu-; theta from the rest-frame spin. Boosted with
// the muon's u^{n-1/2}.
// The muons a pion makes in a step decay from the next step on (pi -> mu -> e chains in one step are excluded).
// dir/decay.txt: per decaying species the macro-particles and the weight decayed so far and the weight left.
#include <cstdio>
#include <memory>
#include <vector>

class Simulation;
class Species;
struct Config;
class Operator;

bool decay_active(const Config& c);                 // some species has decay = true
void species_decay_products(Config& c);             // resolves decay_products (sim.cpp, after all species are read)
void decay_register(Simulation& s, size_t i);       // the id attribute of a decaying species (before the load)
std::unique_ptr<Operator> make_decay_operator();    // stage Ionize (before the push)

// The two-body decay pi -> mu nu (kind 0): u* = p* / (m_mu c), gamma* = E* / (m_mu c^2) from the masses of the two species.
// The Michel decay mu -> e nu nu (kind 1): wmax = E_max / (m_e c^2), asym = +1 (mu+) or -1 (mu-).
struct DecayProducts {
    Species* mu = nullptr;      // the product species (muons of a pion, electrons / positrons of a muon)
    int kind = 0;
    double ustar = 0, gstar = 1;
    double hel = -1;            // kind 0: muon spin = hel * p*/|p*| in the pion rest frame (-1: mu+, +1: mu-)
    double wmax = 0, asym = 1;  // kind 1
};
DecayProducts decay_products_of(double m_pi, double m_mu, double q_mu, Species* mu);
DecayProducts decay_products_muon(double m_mu, double m_e, double q_mu, Species* e);

// One decay step of species sp over dt (tau: proper lifetime, code units); key: the stream of this step and species. Only
// the first nlim particles may decay (< 0: all; the muons just made by a pion decay in this step wait for the next step).
// Returns the number of macro-particles that decayed (removed, or converted into P->mu); wsum: their sum of weights.
long decay_species(Species& sp, double dt, double tau, unsigned long long key, double& wsum, long nlim = -1,
                   const DecayProducts* P = nullptr);
unsigned long long decay_key(unsigned long long seed, long step, size_t species);
void decay_diagnostics(Simulation& s, bool root);   // dir/decay.txt (collective)
void decay_summary(FILE* f, const Config& c);

struct Decay {
    std::vector<int> sp;                            // the decaying species
    std::vector<int> prod;                          // per entry of sp: the product species (-1: none)
    std::vector<double> removed, wremoved;          // per entry of sp, local to this rank, since the start of this run
    FILE* f = nullptr;
    ~Decay() { if (f) std::fclose(f); }
};
