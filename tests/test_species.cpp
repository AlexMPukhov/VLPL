// Decisions 135, 136: named particles (muons, pions), species of any charge and mass, decay of unstable particles and products
// (docs/specs/species.md). References: the closed-form orbit in uniform parallel E and B, the Boris step sum, the binomial
// survival exp(-t / (gamma tau)), the same survivors with any number of threads and in any particle order.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "common.hpp"
#include "decay.hpp"
#include "deck.hpp"
#include "particle_data.hpp"
#include "rz.hpp"
#include "sim.hpp"

namespace {
const double C_SI = 299792458.0;

Config deck_config(const std::string& text, const std::string& path) {
    { std::ofstream f(path); f << text; }
    Deck dk = Deck::read(path);
    dk.apply_standard_names();
    return Config::from_deck(dk);
}
double gsum(Comm& c, double x) { c.allreduce_sum(&x, 1); return x; }
int idx(Simulation& s, const char* name) {
    for (size_t i = 0; i < s.cfg.species.size(); ++i)
        if (s.cfg.species[i].name == name) return int(i);
    return -1;
}
bool rejected(const std::string& deck, const std::string& part, std::string& msg) {
    try { deck_config(deck, tmp_deck("sp_tmp.deck")); } catch (const std::exception& e) { msg = e.what(); return msg.find(part) != std::string::npos; }
    msg = "accepted";
    return false;
}
void fill(Simulation& s, Field& F, double v, bool rz) {
    H h(F);
    const int g = s.dom.ng;
    if (rz) {
        for (int j = 0; j < s.dom.n[1]; ++j) for (int i = -g; i < s.dom.n[0] + g; ++i) h(i, j, 0) = v;
    } else {
        for (int k = -g; k < s.dom.n[2] + g; ++k) for (int j = -g; j < s.dom.n[1] + g; ++j)
            for (int i = -g; i < s.dom.n[0] + g; ++i) h(i, j, k) = v;
    }
    h.put(F);
}

// ---------------------------------------------------------------- S1 the named particles and the deck
void s_deck() {
    const NamedParticle* mu = find_particle("muon-");
    const NamedParticle* pi = find_particle("pion+");
    const bool tab = mu && pi && mu->charge == -1 && pi->charge == 1 && std::abs(particle_mass_me(*mu) - 206.7682830) < 1e-6 &&
                     std::abs(particle_mass_me(*pi) - 273.1324399) < 1e-6 && mu->lifetime_s == 2.1969811e-6 && pi->lifetime_s == 2.6033e-8 &&
                     std::abs(particle_mass_me(*find_particle("proton")) - 1836.15267343) < 1e-6 && particle_mass_me(*find_particle("electron")) == 1;
    check("species S1a: named particles (PDG 2024 masses / m_e c^2 = 0.51099895 MeV, lifetimes)", tab,
          mu && pi ? fmt("m_mu = %.7f, m_pi = %.7f m_e", particle_mass_me(*mu), particle_mass_me(*pi)) : "missing");
    const std::string g = "grid {\n lambda0 = 1 um\n nx = 8\n ny = 8\n nz = 8\n dx = 0.1 um\n dy = 0.2 um\n dz = 0.2 um\n t_end = 1 ps\n}\n"
                          "output {\n dir = sp_tmp_out\n}\n";
    const Config c = deck_config(g + "species m {\n species = muon-\n density = 1e-12\n}\n"
                                     "species p {\n species = pion+\n density = 1e-12\n decay = false\n}\n"
                                     "species a {\n charge = 2\n mass = 7294.29954\n lifetime = 10 fs\n density = 1e-12\n}\n"
                                     "species e {\n charge = -1\n mass = 1\n density = 1e-12\n}\n", tmp_deck("sp_tmp.deck"));
    const double ck0 = C_SI * 2 * M_PI / 1e-6;
    auto by = [&](const char* n) -> const SpeciesConfig& { for (const SpeciesConfig& x : c.species) if (x.name == n) return x; return c.species.at(99); };
    const SpeciesConfig &m = by("m"), &p = by("p"), &a = by("a"), &e = by("e");   // (blocks in name order)
    const bool ok = m.q == -1 && std::abs(m.m - 206.7682830) < 1e-6 && std::abs(m.lifetime / (2.1969811e-6 * ck0) - 1) < 1e-14 && m.decay &&
                    p.q == 1 && !p.decay && std::abs(p.lifetime / (2.6033e-8 * ck0) - 1) < 1e-14 && a.q == 2 && a.m == 7294.29954 &&
                    std::abs(a.lifetime / (1e-14 * ck0) - 1) < 1e-14 && a.decay && e.lifetime == 0 && !e.decay;
    check("species S1b: species = muon- / pion+, charge + mass + lifetime: charge, mass, proper lifetime, decay on by default",
          ok, fmt("tau_mu = %.6e (code units), decay of p (decay = false) %.0f", m.lifetime, p.decay));
    std::string msg;
    int n = 0;
    n += rejected(g + "species m {\n species = muon-\n charge = -1\n density = 1e-12\n}\n", "not with species", msg);
    n += rejected(g + "species m {\n species = muon-\n particle.mass = 3\n density = 1e-12\n}\n", "not with species", msg);
    n += rejected(g + "species m {\n charge = 1\n mass = 3\n decay = true\n density = 1e-12\n}\n", "needs a lifetime", msg);
    n += rejected(g + "species m {\n species = kaon+\n density = 1e-12\n}\n", "unknown particle", msg);
    n += rejected(g + "bunch b {\n species = tau-\n charge = 1 pC\n gamma = 10\n sigma_x = 1 um\n sigma_z = 1 um\n z_center = 0.4 um\n}\n",
                  "other particles", msg);
    // decision 136: decay_products and the names of the VLPL family
    const std::string pip = "species p {\n species = pion+\n density = 1e-12\n";
    n += rejected(g + "species m {\n charge = 1\n mass = 3\n lifetime = 1 fs\n density = 1e-12\n decay_products = m\n}\n", "only for species = pion", msg);
    n += rejected(g + pip + " decay_products = m\n}\nspecies m {\n species = muon-\n density = 0\n}\n", "must have the charge and mass of a muon+", msg);
    n += rejected(g + pip + " decay_products = nope\n}\n", "no species nope", msg);
    n += rejected(g + "species m {\n charge = 2\n particle.charge = 3\n mass = 4\n density = 1e-12\n}\n", "differs from charge", msg);
    n += rejected(g + pip + " decay = false\n decay_products = m\n}\nspecies m {\n species = muon+\n density = 0\n}\n", "needs decay", msg);
    n += rejected(g + "species m {\n particle.charge = 1\n particle.mass = 3 m_x\n density = 1e-12\n}\n", "unknown unit", msg);
    n += rejected(g + "species m {\n species = muon+\n product_lifetime = 1 ns\n density = 1e-12\n}\n", "only for species = pion", msg);
    check("species S1c: rejected: charge or particle.mass with species, decay without lifetime, unknown names and mass units, "
          "decay_products of a non-pion / to a wrong or missing species / without decay, particle.charge != charge, product_lifetime of a muon",
          n == 12, fmt("%.0f of 12", n) + " (last: " + msg + ")");
    // S1d: the names of the VLPL family (muon_species.md of GEM-PIC-RZ) and the product species of decay_products = on
    {
        const double ck = C_SI * 2 * M_PI / 1e-6;
        const Config c2 = deck_config(g + pip + "}\nspecies mu {\n species = mu+\n lifetime = 10 ns\n density = 0\n}\n"
                                              "species q {\n species = pi-\n density = 1e-12\n product_lifetime = 5 ns\n}\n"
                                              "species r {\n species = pion+\n density = 1e-12\n decay_products = mu\n}\n"
                                              "species c {\n particle.charge = 6\n particle.mass = 12 u\n density = 1e-12\n}\n"
                                              "species k {\n particle.charge = -1\n charge = -1\n particle.mass = 493.677 MeV/c^2\n lifetime = 12.38 ns\n density = 1e-12\n}\n"
                                              "bunch b {\n particle.mass = 4.001506 u\n particle.charge = 2\n charge = 1 pC\n gamma = 10\n sigma_x = 1 um\n sigma_z = 1 um\n z_center = 0.4 um\n}\n",
                                      tmp_deck("sp_tmp.deck"));
        auto at = [&](const char* nm) { for (size_t i = 0; i < c2.species.size(); ++i) if (c2.species[i].name == nm) return int(i); return -1; };
        auto P = [&](const char* nm) -> const SpeciesConfig& { return c2.species.at(size_t(at(nm))); };
        std::string order;
        for (const SpeciesConfig& s : c2.species) order += " " + s.name;
        const int np = at("p_mu"), nq = at("q_mu");
        bool ok = np >= 0 && nq >= 0 && at("mu_e") >= 0 && at("p_mu_e") >= 0 && at("q_mu_e") >= 0 && at("r_mu") < 0;
        ok = ok && P("p").decay_products == np && P("q").decay_products == nq && P("r").decay_products == at("mu") &&
             P("mu").decay_products == at("mu_e") && P("p_mu").decay_products == at("p_mu_e") && P("q_mu").decay_products == at("q_mu_e");
        ok = ok && P("p_mu").particle == "muon+" && P("q_mu").particle == "muon-" && P("mu_e").particle == "positron" &&
             P("q_mu_e").particle == "electron" && P("p_mu").created_by == "p" && P("p_mu").density == 0 && P("p_mu").decay &&
             !P("p_mu_e").decay && P("p_mu_e").decay_products == -1;
        // the created species come after the deck: first the muons of all pions, then the electrons of all muons
        ok = ok && np > at("r") && np < at("mu_e") && nq < at("mu_e") && at("mu_e") < at("p_mu_e") && at("p_mu_e") < at("q_mu_e");
        ok = ok && P("mu").particle == "muon+" && std::abs(P("mu").lifetime / (1e-8 * ck) - 1) < 1e-14 && P("q").particle == "pion-";
        ok = ok && std::abs(P("q_mu").lifetime / (5e-9 * ck) - 1) < 1e-14 && std::abs(P("p_mu").lifetime / (2.1969811e-6 * ck) - 1) < 1e-14;   // product_lifetime
        ok = ok && P("c").q == 6 && std::abs(P("c").m - 12 * 1822.888486209) < 1e-9 && P("k").q == -1 &&
             std::abs(P("k").m - 493.677 / 0.51099895) < 1e-9 && P("k").decay && P("k").decay_products == -1;
        ok = ok && P("b").q == 2 && std::abs(P("b").m - 4.001506 * 1822.888486209) < 1e-9 && P("b").particle.empty();
        check("species S1d: VLPL family names (particle.charge, particle.mass with units, mu+ / pi-, lifetime of a named particle, product_lifetime), "
              "decay_products = on creates <name>_mu, <name>_e in this order, = <species> names one", ok, "species:" + order);
    }
}

// ---------------------------------------------------------------- S2 orbits of any q/m in uniform parallel E and B
// E = E0 x0, B = B0 x0 (the particle axis 0: x in Cart3D, z in RZ). u_par grows by (q/m) E0 dt per step; u_perp keeps its
// size and turns by -(q B0 / m) int dt / gamma = -(B0 / E0) [asinh(u_par / a)] (a^2 = 1 + u_perp^2), independent of the
// mover; the Boris step sum: 2 atan(q B0 dt / (2 m gamma_n)) with gamma_n at u_par^{n} (after the first E half-kick).
// RZ: B only (E0 = 0; a uniform E_z violates the wall, and RIP / iRIP solve along r implicitly, so the wall acts at
// once): phase -(q B0 / (m gamma)) t.
struct Orbit { double epar = 0, eperp = 0, ephi = 0, ebor = 0, phi = 0; size_t n = 0; };
Orbit orbit_run(Comm& comm, bool rz, const std::string& mover, const std::string& sp, double q, double m, double E0, double B0, int nsteps) {
    const double u0 = 1.0, up = 1.0;
    std::string deck = rz ? "grid {\n geometry = rz\n modes = 1\n lambda0 = 1 um\n nz = 16\n nr = 96\n dz = 0.05 um\n dr = 0.2 um\n t_end = 1 ps\n}\n"
                            "species s {\n " + sp + "\n density = 1e-12\n rmax = 0.3 um\n ppc_r = 1\n ppc_theta = 4\n uz = 1\n uy = 1\n}\n"
                          : "grid {\n lambda0 = 1 um\n nx = 8\n ny = 8\n nz = 8\n dx = 0.05 um\n dy = 0.1 um\n dz = 0.1 um\n t_end = 1 ps\n}\n"
                            "species s {\n " + sp + "\n density = 1e-12\n ux = 1\n uz = 1\n}\n";
    deck += "numerics {\n" + mover + "}\noutput {\n dir = sp_tmp_out\n}\n";
    Config c = deck_config(deck, tmp_deck("sp_tmp.deck"));
    Simulation s(c, comm);
    s.init();
    fill(s, rz ? s.rz->bz : s.fields->bx, B0, rz);
    if (E0 != 0) fill(s, rz ? s.rz->ez : s.fields->ex, E0, rz);
    const double dt = s.dom.dt();
    for (int k = 0; k < nsteps; ++k) s.step();
    Species& e = s.species[size_t(idx(s, "s"))];
    const std::vector<double> ux = e.get(Species::UX), uy = e.get(Species::UY), uz = e.get(Species::UZ);
    // the perpendicular start (particle axes 1, 2) = (0, 1) in both (RZ: the deck keys uz, ux, uy are the axes 0, 1, 2)
    const double ph0 = M_PI / 2, T = nsteps * dt, a = std::sqrt(1 + up * up);
    const double upar = u0 + q / m * E0 * T;
    const double phi = E0 != 0 ? -(B0 / E0) * (std::asinh(upar / a) - std::asinh(u0 / a)) : -q * B0 / m * T / std::sqrt(a * a + u0 * u0);
    double bor = 0;
    for (int k = 0; k < nsteps; ++k) {
        const double uh = u0 + (k + 0.5) * q / m * E0 * dt, g = std::sqrt(1 + up * up + uh * uh);
        bor -= 2 * std::atan(q * B0 * dt / (2 * m * g));
    }
    Orbit o;
    o.n = ux.size(); o.phi = phi;
    for (size_t p = 0; p < ux.size(); ++p) {
        const double ph = std::atan2(uz[p], uy[p]) - ph0;
        o.epar = std::max(o.epar, std::abs(ux[p] - upar));
        o.eperp = std::max(o.eperp, std::abs(std::hypot(uy[p], uz[p]) - up));
        o.ephi = std::max(o.ephi, std::abs(std::remainder(ph - phi, 2 * M_PI)));
        o.ebor = std::max(o.ebor, std::abs(std::remainder(ph - bor, 2 * M_PI)));
    }
    return o;
}
void s_orbits(Comm& comm) {
    struct P { const char* name; const char* deck; double q, m; };
    const P parts[2] = {{"muon-", "species = muon-", -1, 206.7682830}, {"q = 2, m = 7294.3", "particle.charge = 2\n particle.mass = 7294.29954 m_e", 2, 7294.29954}};
    struct M { const char* name; const char* deck; bool rz; bool boris; };
    const M movers[6] = {{"Cart3D Boris", " pusher = boris\n", false, true},
                         {"Cart3D Higuera-Cary", " pusher = higuera_cary\n", false, false},
                         {"Cart3D implicit", " solver = irip\n shape = 2\n mover = implicit\n mover_tol = 1e-13\n mover_maxit = 200\n", false, false},
                         {"RZ Boris", " pusher = boris\n", true, true},
                         {"RZ Higuera-Cary", " pusher = higuera_cary\n", true, false},
                         {"RZ implicit", " solver = irip\n shape = 2\n mover = implicit\n mover_tol = 1e-13\n mover_maxit = 200\n", true, false}};
    for (const P& p : parts)
        for (const M& mv : movers) {
            // omega_c dt ~ 0.01 / gamma, u_par from 1 by ~ +-4 over 300 steps (fields scaled with m / |q|)
            const double s = p.m / std::abs(p.q), B0 = 0.03 * s, E0 = mv.rz ? 0.0 : 0.05 * s;
            const Orbit o = orbit_run(comm, mv.rz, mv.deck, p.deck, p.q, p.m, E0, B0, 300);
            const bool ok = o.n > 0 && o.epar < 1e-9 && o.eperp < 1e-9 && o.ephi < 2e-4 && (!mv.boris || o.ebor < 1e-9);
            check(std::string("species S2: ") + p.name + ", " + mv.name + ": orbit in uniform " + (mv.rz ? "B" : "E || B") + " (u_par, |u_perp|, phase)",
                  ok, fmt("u_par %.1e", o.epar) + fmt(", |u_perp| %.1e", o.eperp) + fmt(", phase %.1e rad of ", o.ephi) +
                      fmt("%.3f", o.phi) + (mv.boris ? fmt(", Boris step sum %.1e", o.ebor) : std::string()));
        }
}

// ---------------------------------------------------------------- S3 decay: survival exp(-t / (gamma tau))
void s_survival(Comm& comm) {
    // two monoenergetic species with tau = 30 fs (u = 0 and u = 3, no fields): 4 x 4 x 4 ppc in 16^3 cells
    const std::string deck =
        "grid {\n lambda0 = 1 um\n nx = 16\n ny = 16\n nz = 16\n dx = 0.1 um\n dy = 0.2 um\n dz = 0.2 um\n t_end = 1 ps\n}\n"
        "numerics {\n seed = 7\n}\n"
        "species a {\n charge = 1\n mass = 273.1324399\n lifetime = 30 fs\n density = 1e-12\n ppc_x = 4\n ppc_y = 4\n ppc_z = 4\n}\n"
        "species b {\n charge = 1\n mass = 273.1324399\n lifetime = 30 fs\n density = 1e-12\n ppc_x = 4\n ppc_y = 4\n ppc_z = 4\n ux = 3\n}\n"
        "output {\n dir = sp_tmp_out\n}\n";
    Config c = deck_config(deck, tmp_deck("sp_tmp.deck"));
    Simulation s(c, comm);
    s.init();
    const double n0a = gsum(comm, double(s.species[0].size())), n0b = gsum(comm, double(s.species[1].size()));
    const int nsteps = 150;
    for (int k = 0; k < nsteps; ++k) s.step();
    const double T = nsteps * s.dom.dt(), tau = s.cfg.species[0].lifetime;
    const double na = gsum(comm, double(s.species[0].size())), nb = gsum(comm, double(s.species[1].size()));
    const double Sa = std::exp(-T / tau), Sb = std::exp(-T / (std::sqrt(10.0) * tau));
    const double za = (na / n0a - Sa) / std::sqrt(Sa * (1 - Sa) / n0a), zb = (nb / n0b - Sb) / std::sqrt(Sb * (1 - Sb) / n0b);
    double ra = s.decay ? s.decay->removed[0] : -1;
    ra = gsum(comm, ra);
    check("species S3: decay, survival = exp(-t / (gamma tau)) at rest and at gamma = sqrt(10) (binomial, < 4 sigma)",
          std::abs(za) < 4 && std::abs(zb) < 4 && n0a > 0 && ra == n0a - na,
          fmt("rest: %.5f", na / n0a) + fmt(" (%.5f", Sa) + fmt(", %.2f sigma)", za) + fmt("; moving: %.5f", nb / n0b) + fmt(" (%.5f", Sb) +
              fmt(", %.2f sigma)", zb) + fmt(" of %.0f macro-particles", n0a));
}

// ---------------------------------------------------------------- S4 the same survivors: threads, order
void s_order() {
    const long n = 200000;
    auto make = [&](bool reverse) {
        Species sp;
        sp.require("id", Attr::I64, 0);
        std::vector<double> h[Species::NC];
        for (long k = 0; k < n; ++k) {
            const long p = reverse ? n - 1 - k : k;
            h[0].push_back(0.01 * double(p % 997)); h[1].push_back(0.013 * double((p / 997) % 991)); h[2].push_back(1e-3 * double(p));
            h[3].push_back(0.5 + 1e-5 * double(p)); h[4].push_back(0); h[5].push_back(0); h[6].push_back(1.0 + 1e-6 * double(p));
        }
        sp.append(h);
        return sp;
    };
    auto survivors = [&](Species& sp) {
        std::vector<double> z = sp.get(Species::Z);
        std::sort(z.begin(), z.end());
        return z;
    };
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
#endif
    std::vector<double> res[3];
    double w[3] = {0, 0, 0};
    long r[3] = {0, 0, 0};
    for (int run = 0; run < 3; ++run) {
#ifdef _OPENMP
        omp_set_num_threads(run == 0 ? 1 : nt);
#endif
        Species sp = make(run == 2);
        for (int step = 0; step < 5; ++step) {
            double ws = 0;
            r[run] += decay_species(sp, 0.3, 4.0, decay_key(11, step, 2), ws);
            w[run] += ws;
        }
        res[run] = survivors(sp);
    }
#ifdef _OPENMP
    omp_set_num_threads(nt);
#endif
    const bool ok = res[0] == res[1] && res[0] == res[2] && r[0] == r[1] && r[0] == r[2] && r[0] > 0 && std::abs(w[0] / w[1] - 1) < 1e-12;
    check("species S4: decay: the same survivors with 1 and " + std::to_string(nt) + " threads and in reversed particle order", ok,
          fmt("%.0f of ", double(r[0])) + fmt("%.0f removed in 5 steps", double(n)));
}

// ---------------------------------------------------------------- S5 a bunch of muons
void s_bunch(Comm& comm) {
    const std::string deck =
        "grid {\n lambda0 = 1 um\n nx = 128\n ny = 32\n nz = 32\n dx = 0.1 um\n dy = 0.5 um\n dz = 0.5 um\n t_end = 1 ps\n}\n"
        "bunch mu {\n species = muon+\n charge = 2 pC\n energy = 1 GeV\n sigma_x = 1 um\n sigma_z = 1 um\n z_center = 6.4 um\n macroparticles = 20000\n}\n"
        "output {\n dir = sp_tmp_out\n}\n";
    Config c = deck_config(deck, tmp_deck("sp_tmp.deck"));
    Simulation s(c, comm);
    s.init();
    Species& sp = s.species[0];
    const std::vector<double> ux = sp.get(Species::UX), w = sp.get(Species::W);
    double W = 0, G = 0;
    for (size_t p = 0; p < ux.size(); ++p) { W += w[p]; G += w[p] * std::sqrt(1 + ux[p] * ux[p]); }
    W = gsum(comm, W); G = gsum(comm, G);
    const double k0 = 2 * M_PI / 1e-6, nc = 8.8541878128e-12 * 9.1093837015e-31 * std::pow(C_SI * k0, 2) / std::pow(1.602176634e-19, 2);
    const double Q = W * nc / (k0 * k0 * k0) * 1.602176634e-19, g0 = 1 + 1000.0 / 105.6583755;
    const bool ok = sp.q == 1 && std::abs(sp.m - 206.7682830) < 1e-6 && std::abs(Q / 2e-12 - 1) < 1e-12 && std::abs(G / W / g0 - 1) < 1e-12 &&
                    s.cfg.species[0].decay;
    check("species S5: bunch species = muon+: q, m, total charge, gamma = 1 + E / (m c^2), decay on", ok,
          fmt("Q = %.12g pC", Q * 1e12) + fmt(", <gamma> = %.10g", G / W) + fmt(" (%.10g)", g0));
}

// ---------------------------------------------------------------- S6 pi -> mu nu: kinematics and spin of the muons
// Independent references: the invariant (p_pi - p_mu)^2 = 0 (massless neutrino), the flat lab spectrum of gamma_mu between
// gamma_pi (gamma* -+ beta_pi u*), the largest lab angle sin(theta_max) = u* / u_pi (u = gamma beta), and the spin: boosted
// back to the pion rest frame by an explicit Lorentz matrix, the spin 4-vector must be hel (u*, gamma* n*) (helicity -1 mu+).
struct Boost {                                   // pure boost with velocity b (|b| < 1): the 4x4 matrix
    double L[4][4];
    explicit Boost(const double b[3]) {
        const double b2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2], g = 1 / std::sqrt(1 - b2);
        L[0][0] = g;
        for (int i = 0; i < 3; ++i) {
            L[0][i + 1] = L[i + 1][0] = -g * b[i];
            for (int j = 0; j < 3; ++j) L[i + 1][j + 1] = (i == j ? 1.0 : 0.0) + (b2 > 0 ? (g - 1) * b[i] * b[j] / b2 : 0.0);
        }
    }
    void apply(const double a[4], double o[4]) const {
        for (int i = 0; i < 4; ++i) { o[i] = 0; for (int j = 0; j < 4; ++j) o[i] += L[i][j] * a[j]; }
    }
};
struct KinResult { double inv = 0, gmin = 1e300, gmax = 0, glo = 0, ghi = 0, chi2 = 0, thmax = 0, thref = 0, spin = 0, norm = 0; bool conserved = false; long n = 0; };
KinResult pion_kinematics(double upi, double qsign, long n, int nbins) {
    const double mpi = particle_mass_me(*find_particle("pion+")), mmu = particle_mass_me(*find_particle("muon+"));
    Species pi, mu;
    pi.q = qsign; pi.m = mpi; mu.q = qsign; mu.m = mmu;
    pi.require("id", Attr::I64, 0);
    mu.require("id", Attr::I64, 0);
    for (int k = 0; k < 3; ++k) mu.require("s" + std::to_string(k), Attr::F64, 0.0);
    std::vector<double> h[Species::NC];
    for (long p = 0; p < n; ++p) {
        h[0].push_back(0.37 * double(p % 1013)); h[1].push_back(0.11 * double((p / 1013) % 977)); h[2].push_back(1e-4 * double(p));
        h[3].push_back(upi); h[4].push_back(0); h[5].push_back(0); h[6].push_back(1.0 + 1e-7 * double(p));
    }
    pi.append(h);
    const std::vector<double> x0 = pi.get(Species::X), w0 = pi.get(Species::W);
    const DecayProducts P = decay_products_of(mpi, mmu, qsign, &mu);
    double ws = 0;
    const long r = decay_species(pi, 1.0, 1e-9, decay_key(3, 1, 0), ws, -1, &P);   // dt / tau = 1e9: every pion decays
    KinResult R;
    R.n = r;
    const std::vector<double> X = mu.get(Species::X), W = mu.get(Species::W), UX = mu.get(Species::UX), UY = mu.get(Species::UY),
                              UZ = mu.get(Species::UZ), S0 = mu.get(mu.slot("s0")), S1 = mu.get(mu.slot("s1")), S2 = mu.get(mu.slot("s2"));
    {
        std::vector<double> a = x0, b = X, c = w0, d = W;
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end()); std::sort(c.begin(), c.end()); std::sort(d.begin(), d.end());
        R.conserved = r == n && pi.size() == 0 && mu.size() == size_t(n) && a == b && c == d;
    }
    // the reference numbers from the masses (MeV), independent of decay_products_of
    const double Mpi = 139.57039, Mmu = 105.6583755;
    const double pst = (Mpi * Mpi - Mmu * Mmu) / (2 * Mpi), Est = (Mpi * Mpi + Mmu * Mmu) / (2 * Mpi);
    const double gpi = std::sqrt(1 + upi * upi), bpi = upi / gpi;
    R.glo = gpi * (Est - bpi * pst) / Mmu; R.ghi = gpi * (Est + bpi * pst) / Mmu;
    R.thref = upi > pst / Mmu ? std::asin((pst / Mmu) / upi) : M_PI;
    std::vector<double> hist(size_t(nbins), 0.0);
    const double bv[3] = {bpi, 0, 0};
    const Boost toPi(bv);                         // lab -> pion rest frame
    for (size_t q = 0; q < UX.size(); ++q) {
        const double u[3] = {UX[q], UY[q], UZ[q]};
        const double g = std::sqrt(1 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        // (p_pi - p_mu)^2 / m_pi^2 in MeV: m_pi^2 + m_mu^2 - 2 (E_pi E_mu - p_pi . p_mu)
        const double inv = (Mpi * Mpi + Mmu * Mmu - 2 * (gpi * Mpi * g * Mmu - upi * Mpi * u[0] * Mmu)) / (Mpi * Mpi);
        R.inv = std::max(R.inv, std::abs(inv));
        R.gmin = std::min(R.gmin, g); R.gmax = std::max(R.gmax, g);
        const int b = int((g - R.glo) / (R.ghi - R.glo) * nbins);
        if (b >= 0 && b < nbins) hist[size_t(b)] += 1;
        R.thmax = std::max(R.thmax, std::atan2(std::sqrt(u[1] * u[1] + u[2] * u[2]), u[0]));
        // spin: the lab 4-vector a = (u.s, s + (u.s) u / (g + 1)), to the pion frame, against hel (|u*|, gamma* n*)
        const double s[3] = {S0[q], S1[q], S2[q]};
        R.norm = std::max(R.norm, std::abs(std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]) - 1));
        const double us = u[0] * s[0] + u[1] * s[1] + u[2] * s[2];
        const double a[4] = {us, s[0] + us * u[0] / (g + 1), s[1] + us * u[1] / (g + 1), s[2] + us * u[2] / (g + 1)};
        const double pm[4] = {g, u[0], u[1], u[2]};
        double as[4], ps[4];
        toPi.apply(a, as); toPi.apply(pm, ps);
        const double un = std::sqrt(ps[1] * ps[1] + ps[2] * ps[2] + ps[3] * ps[3]);
        const double hel = qsign > 0 ? -1.0 : 1.0;
        double e = std::abs(as[0] - hel * un);
        for (int k = 1; k < 4; ++k) e = std::max(e, std::abs(as[k] - hel * ps[0] * ps[k] / un));
        R.spin = std::max(R.spin, e);
    }
    const double mean = double(n) / nbins;
    for (double v : hist) R.chi2 += (v - mean) * (v - mean) / mean;
    return R;
}
void s_kinematics() {
    const int nb = 20;
    const KinResult A = pion_kinematics(std::sqrt(99.0), +1, 400000, nb);   // pi+ at gamma = 10
    const KinResult B = pion_kinematics(0.0, -1, 20000, nb);                 // pi- at rest: |u_mu| = u*, s = +n
    const double ust = (139.57039 * 139.57039 - 105.6583755 * 105.6583755) / (2 * 139.57039) / 105.6583755;
    const bool ok = A.conserved && B.conserved && A.inv < 1e-12 && B.inv < 1e-12 && A.gmin >= A.glo * (1 - 1e-12) && A.gmax <= A.ghi * (1 + 1e-12) &&
                    A.gmin < A.glo * (1 + 1e-4) && A.gmax > A.ghi * (1 - 1e-4) && A.chi2 < 45 && A.thmax <= A.thref * (1 + 1e-10) &&
                    A.thmax > A.thref * (1 - 2e-3) && A.spin < 1e-10 && B.spin < 1e-10 && A.norm < 1e-12 && B.norm < 1e-12 &&
                    std::abs(B.gmin - std::sqrt(1 + ust * ust)) < 1e-12 && std::abs(B.gmax - std::sqrt(1 + ust * ust)) < 1e-12;
    check("species S6: pi -> mu nu: one muon per pion (same x, w), (p_pi - p_mu)^2 = 0, flat spectrum, theta_max, helicity -+1", ok,
          fmt("gamma_mu %.6f", A.gmin) + fmt(" .. %.6f", A.gmax) + fmt(" (%.6f", A.glo) + fmt(" .. %.6f)", A.ghi) +
              fmt(", chi2 = %.1f / 19", A.chi2) + fmt(", theta_max %.6f", A.thmax) + fmt(" (%.6f)", A.thref) + fmt(", |inv| %.1e", A.inv) +
              fmt(", spin %.1e", std::max(A.spin, B.spin)) + fmt(" (u* = %.6f)", ust));
}

// ---------------------------------------------------------------- S7 pion beam in a simulation: muons vs z, Gauss law
struct PionRun { std::vector<double> nmu, npi; double n0 = 0, gauss = 0, rho = 0, t = 0, dt = 0, gpi = 0; };
PionRun pion_run(Comm& comm, const std::string& extra) {
    // lambda0 = 1 m so that the pions (gamma = 2, gamma tau c = 15.6 m) decay within 200 steps; immobile electrons neutralize
    const std::string deck =
        "grid {\n lambda0 = 1 m\n nx = 32\n ny = 8\n nz = 8\n dx = 0.1 m\n dy = 0.2 m\n dz = 0.2 m\n t_end = 1000 ns\n boundary_x = periodic\n}\n"
        "numerics {\n seed = 9\n}\n"
        "species e {\n charge = -1\n mass = 1\n density = 1e-3\n ppc_x = 4\n ppc_y = 2\n ppc_z = 2\n mobile = false\n}\n"
        "species pi {\n species = pion+\n density = 1e-3\n ppc_x = 4\n ppc_y = 2\n ppc_z = 2\n ux = 1.7320508075688772\n" + extra + "}\n"
        "species mu {\n species = muon+\n density = 0\n decay = false\n spin = 0 0 0\n}\n"
        "output {\n dir = sp_tmp_out\n}\n";
    Config c = deck_config(deck, tmp_deck("sp_tmp.deck"));
    Simulation s(c, comm);
    s.init();
    PionRun R;
    const int ip = idx(s, "pi"), im = idx(s, "mu");
    R.n0 = gsum(comm, double(s.species[size_t(ip)].size()));
    R.gpi = 2;
    R.rho = 1e-3;
    for (int k = 1; k <= 200; ++k) {
        s.step();
        if (k % 50 == 0) {
            R.nmu.push_back(gsum(comm, double(s.species[size_t(im)].size())));
            R.npi.push_back(gsum(comm, double(s.species[size_t(ip)].size())));
        }
    }
    R.dt = s.dom.dt();
    R.t = s.cfg.species[size_t(ip)].lifetime;   // tau (code units)
    R.gauss = s.gauss_drift();
    return R;
}
void s_pion_beam(Comm& comm) {
    const PionRun A = pion_run(comm, " decay_products = mu\n");    // products in the named muon species mu (with spin)
    const PionRun N = pion_run(comm, " decay_products = off\n");   // removal (decision 135)
    const PionRun O = pion_run(comm, " decay = off\n");            // no decay
    bool ok = A.n0 > 0 && O.gauss < 1e-9 * A.rho;
    std::string z;
    double worst = 0;
    for (size_t q = 0; q < A.nmu.size(); ++q) {
        const double t = 50.0 * double(q + 1) * A.dt, S = std::exp(-t / (A.gpi * A.t));
        const double zs = (A.nmu[q] / A.n0 - (1 - S)) / std::sqrt(S * (1 - S) / A.n0);
        worst = std::max(worst, std::abs(zs));
        ok = ok && A.nmu[q] + A.npi[q] == A.n0 && N.nmu[q] == 0 && std::abs(N.npi[q] - A.npi[q]) < 4 * std::sqrt(A.n0) && O.npi[q] == A.n0;
        z += fmt(" %.4f", A.nmu[q] / A.n0) + fmt(" (%.4f)", 1 - S);
    }
    // with and without products the fields differ (removal leaves the charge), so gamma and a few borderline draws differ: the
    // pion counts agree to the binomial scale only; the Gauss law: products keep it to round-off
    ok = ok && worst < 4 && A.gauss < 1e-9 * A.rho && N.gauss > 1e-3 * A.rho;
    const double zm = std::sqrt(3.0) / 2 * 50 * A.dt;              // beta c dt per 50 steps (code length units)
    check("species S7: pion beam (gamma = 2): N_mu(z) = N0 (1 - exp(-z / (gamma beta c tau))), N_pi + N_mu = N0, Gauss law kept", ok,
          "N_mu / N0 every z =" + fmt(" %.3g", zm / (2 * M_PI)) + " lambda0 (50 steps):" + z + fmt(" (max %.2f sigma)", worst) +
              fmt("; Gauss drift / rho: products %.1e", A.gauss / A.rho) + fmt(", removal %.1e", N.gauss / A.rho) +
              fmt(", no decay %.1e", O.gauss / A.rho));
}

// ---------------------------------------------------------------- S8 mu -> e nu nu: the Michel spectrum and the asymmetry
// References: the Michel spectrum dN/dx = 2 x^2 (3 - 2x) (CDF 2 x^3 - x^4), <E> = (7/10) E_max = (7/20) m_mu (+ the m_e term in
// E_max), isotropy; with spin the asymmetry dN ~ x^2 [(3 - 2x) +- P c (2x - 1)]: <c> = +-P / 9, and per x bin (1/3) of the ratio
// of the two x integrals; in the lab (muon beam at gamma = 10) the energy spectrum against the boosted Michel distribution by
// quadrature, and the rest-frame energy recovered from the lab 4-momenta within [m_e, E_max].
struct MichelResult { double chi2 = 0, dof = 0, emean = 0, eref = 0, zmean = 0, cmean = 0, zc = 0, chi2c = 0, erest = 0; bool conserved = false; };
MichelResult michel(double umu, double qsign, double spin, long n) {
    const double Mmu = 105.6583755, Me = 0.51099895;
    const double mmu = particle_mass_me(*find_particle("muon+"));
    const double wmax = (Mmu * Mmu + Me * Me) / (2 * Mmu) / Me;   // E_max / m_e, from the MeV masses
    Species mu, e;
    mu.q = qsign; mu.m = mmu; e.q = qsign; e.m = 1;
    mu.require("id", Attr::I64, 0);
    if (spin != 0) for (int k = 0; k < 3; ++k) mu.require("s" + std::to_string(k), Attr::F64, k == 2 ? spin : 0.0);
    std::vector<double> h[Species::NC];
    for (long p = 0; p < n; ++p) {
        h[0].push_back(0.37 * double(p % 1013)); h[1].push_back(0.11 * double((p / 1013) % 977)); h[2].push_back(1e-4 * double(p));
        h[3].push_back(umu); h[4].push_back(0); h[5].push_back(0); h[6].push_back(1.0 + 1e-7 * double(p));
    }
    mu.append(h);
    const std::vector<double> w0 = mu.get(Species::W);
    const DecayProducts P = decay_products_muon(mmu, 1.0, qsign, &e);
    double ws = 0;
    const long r = decay_species(mu, 1.0, 1e-9, decay_key(5, 2, 1), ws, -1, &P);
    MichelResult R;
    const std::vector<double> W = e.get(Species::W), UX = e.get(Species::UX), UY = e.get(Species::UY), UZ = e.get(Species::UZ);
    {
        std::vector<double> a = w0, b = W;
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
        R.conserved = r == n && mu.size() == 0 && e.size() == size_t(n) && a == b;
    }
    const double gmu = std::sqrt(1 + umu * umu), bmu = umu / gmu;
    const int nb = 20;
    std::vector<double> hist(nb, 0.0), ref(nb, 0.0), cs(nb, 0.0), cn(nb, 0.0);
    double S = 0, S2 = 0, C = 0;
    const double emax = umu == 0 ? wmax : gmu * (wmax + bmu * std::sqrt(wmax * wmax - 1));
    for (size_t q = 0; q < UX.size(); ++q) {
        const double g = std::sqrt(1 + UX[q] * UX[q] + UY[q] * UY[q] + UZ[q] * UZ[q]);
        const double es = gmu * g - umu * UX[q];                   // E* = p_mu . p_e / m_mu (m_e units)
        R.erest = std::max(R.erest, std::max(es / wmax - 1, 1 - es));
        const double v = umu == 0 ? g / wmax : g / emax;           // x at rest, E_lab / E_lab,max in the lab
        const int b = std::min(nb - 1, int(v * nb));
        hist[size_t(b)] += 1;
        S += g; S2 += g * g;
        if (umu == 0) {
            const double c = UZ[q] / std::sqrt(g * g - 1);       // cos theta to the spin axis z (at rest: the lab = rest frame)
            C += c; cs[size_t(b)] += c; cn[size_t(b)] += 1;
        }
    }
    const double N = double(n);
    R.emean = S / N * Me; R.cmean = C / N;
    if (umu == 0) {
        for (int b = 0; b < nb; ++b) {
            const double a = double(b) / nb, c = double(b + 1) / nb;
            ref[size_t(b)] = N * ((2 * c * c * c - c * c * c * c) - (2 * a * a * a - a * a * a * a));
        }
        R.eref = 0.7 * wmax * Me;
        // the asymmetry per x bin: <c> = (asym P / 3) int x^2 (2x - 1) / int x^2 (3 - 2x) over the bin
        const double sg = (qsign > 0 ? 1.0 : -1.0) * spin;
        for (int b = 0; b < nb; ++b) {
            const double a = double(b) / nb, c = double(b + 1) / nb;
            auto I1 = [](double x) { return x * x * x * x / 2 - x * x * x / 3; };       // int x^2 (2x - 1)
            auto I2 = [](double x) { return x * x * x - x * x * x * x / 2; };           // int x^2 (3 - 2x)
            const double cref = sg / 3 * (I1(c) - I1(a)) / (I2(c) - I2(a));
            if (cn[size_t(b)] > 20) {
                const double var = (1.0 / 3 - cref * cref) / cn[size_t(b)];
                R.chi2c += (cs[size_t(b)] / cn[size_t(b)] - cref) * (cs[size_t(b)] / cn[size_t(b)] - cref) / var;
            }
        }
        R.zc = (R.cmean - sg / 9) / std::sqrt((1.0 / 3 - sg * sg / 81) / N);
    } else {
        // the boosted Michel distribution by quadrature over x (Michel weight) and c (uniform)
        const int nx = 4000, nc = 800;
        for (int i = 0; i < nx; ++i) {
            const double x = (i + 0.5) / nx, px = 2 * x * x * (3 - 2 * x) / nx;
            const double E = std::max(x * wmax, 1.0), p = std::sqrt(E * E - 1);
            for (int j = 0; j < nc; ++j) {
                const double c = -1 + 2 * (j + 0.5) / nc;
                const int b = std::min(nb - 1, int(gmu * (E + bmu * p * c) / emax * nb));
                ref[size_t(b)] += N * px / nc;
            }
        }
        R.eref = gmu * 0.7 * wmax * Me;                            // <E_lab> = gamma <E*> (<c> = 0)
    }
    for (int b = 0; b < nb; ++b)
        if (ref[size_t(b)] > 5) { R.chi2 += (hist[size_t(b)] - ref[size_t(b)]) * (hist[size_t(b)] - ref[size_t(b)]) / ref[size_t(b)]; R.dof += 1; }
    R.dof -= 1;
    const double var = (S2 / N - (S / N) * (S / N)) * Me * Me / N;
    R.zmean = (R.emean - R.eref) / std::sqrt(var);
    return R;
}
void s_michel() {
    const MichelResult A = michel(0.0, +1, 0.0, 400000);              // mu+ at rest, no spin
    const MichelResult B = michel(0.0, +1, 1.0, 400000);              // mu+ at rest, spin +z
    const MichelResult Cm = michel(0.0, -1, 1.0, 400000);             // mu- at rest, spin +z
    const MichelResult L = michel(std::sqrt(99.0), -1, 0.0, 400000);  // mu- beam at gamma = 10
    auto lim = [](double dof) { return dof + 5 * std::sqrt(2 * dof); };
    const bool ok = A.conserved && B.conserved && Cm.conserved && L.conserved && A.chi2 < lim(A.dof) && std::abs(A.zmean) < 4 &&
                    std::abs(A.zc) < 4 && std::abs(B.zc) < 4 && std::abs(Cm.zc) < 4 && B.chi2c < lim(20) && Cm.chi2c < lim(20) &&
                    L.chi2 < lim(L.dof) && std::abs(L.zmean) < 4 && A.erest < 1e-10 && L.erest < 1e-9 && B.chi2 < lim(B.dof);
    check("species S8: mu -> e nu nu: one e per muon (same w), Michel spectrum, <E> = 7/20 m_mu, asymmetry +-P/9 (mu+/mu-), lab spectrum (gamma 10)", ok,
          fmt("rest: chi2 %.1f", A.chi2) + fmt("/%.0f", A.dof) + fmt(", <E> %.3f MeV", A.emean) + fmt(" (%.3f", A.eref) + fmt(", %.1f sigma)", A.zmean) +
              fmt(", <c> %.4f", A.cmean) + fmt("; spin: <c> mu+ %.4f", B.cmean) + fmt(", mu- %.4f (+-0.1111)", Cm.cmean) +
              fmt(", per x bin chi2 %.1f", B.chi2c) + fmt(" / %.1f", Cm.chi2c) + fmt("; lab: chi2 %.1f", L.chi2) + fmt("/%.0f", L.dof) +
              fmt(", <E> %.2f MeV", L.emean) + fmt(" (%.2f", L.eref) + fmt(", %.1f sigma)", L.zmean) + fmt(", E* in [m_e, E_max] to %.0e", L.erest));
}

// ---------------------------------------------------------------- S9 the chain pi -> mu -> e in a simulation (Bateman)
void s_chain(Comm& comm) {
    // lambda0 = 10 m, c dt = 1 m (3.34 ns): pions at rest (tau_pi = 7.8 steps), muons with gamma* = 1.03899 (gamma* tau_mu = 684
    // steps); immobile electrons neutralize. Bateman: N_pi = N0 e^{-t/a}, N_mu = N0 b / (b - a) (e^{-t/b} - e^{-t/a}),
    // a = tau_pi, b = gamma* tau_mu; N_e = N0 - N_pi - N_mu.
    const std::string deck =
        "grid {\n lambda0 = 10 m\n nx = 16\n ny = 4\n nz = 4\n dx = 1 m\n dy = 2 m\n dz = 2 m\n t_end = 10000 ns\n boundary_x = periodic\n}\n"
        "numerics {\n seed = 21\n}\n"
        "species e {\n charge = -1\n mass = 1\n density = 1e-3\n mobile = false\n}\n"
        "species pi {\n species = pion+\n density = 1e-3\n ppc_x = 8\n ppc_y = 4\n ppc_z = 4\n}\n"   // decay_products = on (default)
        "output {\n dir = sp_tmp_out\n}\n";
    Config c = deck_config(deck, tmp_deck("sp_tmp.deck"));
    Simulation s(c, comm);
    s.init();
    const int ip = idx(s, "pi"), im = idx(s, "pi_mu"), ie = idx(s, "pi_mu_e");   // created by decay_products = on
    if (im < 0 || ie < 0) { check("species S9: chain pi+ -> mu+ -> e+ with the created species pi_mu, pi_mu_e", false, "not created"); return; }
    auto charge = [&]() {
        double q = 0;
        for (size_t i = 0; i < s.species.size(); ++i) {
            if (int(i) == idx(s, "e")) continue;           // the immobile electrons: unchanged
            const Species& sp = s.species[i];
            const std::vector<double> w = sp.get(Species::W);
            double sw = 0;
            for (double v : w) sw += v;
            q += sp.q * sw;
        }
        return gsum(comm, q);
    };
    const double N0 = gsum(comm, double(s.species[size_t(ip)].size())), Q0 = charge();
    const double a = s.cfg.species[size_t(ip)].lifetime, gst = (std::pow(139.57039, 2) + std::pow(105.6583755, 2)) / (2 * 139.57039 * 105.6583755);
    const double b = gst * s.cfg.species[size_t(im)].lifetime, dt = s.dom.dt();
    bool ok = N0 > 0;
    double worst = 0;
    std::string z;
    int k = 0;
    for (int stop : {5, 10, 20, 50, 100, 200, 400}) {
        while (k < stop) { s.step(); ++k; }
        const double t = k * dt;
        const double np = gsum(comm, double(s.species[size_t(ip)].size())), nm = gsum(comm, double(s.species[size_t(im)].size())),
                     ne = gsum(comm, double(s.species[size_t(ie)].size()));
        const double fp = std::exp(-t / a), fm = b / (b - a) * (std::exp(-t / b) - std::exp(-t / a)), fe = 1 - fp - fm;
        const double zp = (np / N0 - fp) / std::sqrt(std::max(fp * (1 - fp), 1e-12) / N0), zm = (nm / N0 - fm) / std::sqrt(fm * (1 - fm) / N0),
                     ze = (ne / N0 - fe) / std::sqrt(std::max(fe * (1 - fe), 1e-12) / N0);
        worst = std::max(worst, std::max(std::abs(zm), std::abs(ze)));
        if (fp > 1e-6) worst = std::max(worst, std::abs(zp));
        ok = ok && np + nm + ne == N0;
        if (stop == 10 || stop == 400) z += fmt(" t = %.0f ns:", t * 10.0 / (2 * M_PI * 0.299792458)) +
                                           fmt(" pi %.4f", np / N0) + fmt(" (%.4f)", fp) + fmt(" mu %.4f", nm / N0) + fmt(" (%.4f)", fm) +
                                           fmt(" e+ %.4f", ne / N0) + fmt(" (%.4f);", fe);
    }
    const double Q1 = charge(), gd = s.gauss_drift();
    ok = ok && worst < 4 && std::abs(Q1 / Q0 - 1) < 1e-12 && gd < 1e-9 * 1e-3;
    check("species S9: chain pi+ -> mu+ -> e+ into the created pi_mu, pi_mu_e (decay_products = on; Bateman populations, < 4 sigma), N_pi + N_mu + N_e = N0, charge kept, Gauss law", ok,
          z + fmt(" max %.2f sigma", worst) + fmt(", net charge (q w sum) changed by %.1e", std::abs(Q1 - Q0)) + fmt(", Gauss drift / rho %.1e", gd / 1e-3));
}
}  // namespace

void test_species(Comm& comm) {
    s_deck();
    s_orbits(comm);
    s_survival(comm);
    s_order();
    s_bunch(comm);
    s_kinematics();
    s_pion_beam(comm);
    s_michel();
    s_chain(comm);
}
