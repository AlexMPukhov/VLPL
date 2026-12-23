#pragma once
// Named particles of the species, bunch and file blocks (decision 135, docs/specs/species.md): `species = muon-` sets the
// charge (units of e), the mass (units of m_e) and the proper lifetime of the particle (0: stable). Masses and lifetimes:
// PDG 2024 (R. L. Workman et al., Review of Particle Physics); m_e c^2 = 0.51099895000 MeV (CODATA 2018).
#include <cstring>
#include <string>

struct NamedParticle {
    const char* name;
    double charge;          // units of e
    double mass_mev;        // rest energy [MeV]
    double lifetime_s;      // proper mean lifetime [s] (0: stable)
};

constexpr double particle_mec2_mev = 0.51099895000;

inline const NamedParticle* named_particles(int& n) {
    static const NamedParticle P[] = {
        {"electron", -1, 0.51099895000, 0},
        {"positron", +1, 0.51099895000, 0},
        {"proton", +1, 938.27208816, 0},
        {"antiproton", -1, 938.27208816, 0},
        {"muon-", -1, 105.6583755, 2.1969811e-6},
        {"muon+", +1, 105.6583755, 2.1969811e-6},
        {"pion-", -1, 139.57039, 2.6033e-8},
        {"pion+", +1, 139.57039, 2.6033e-8},
    };
    n = int(sizeof(P) / sizeof(P[0]));
    return P;
}

// null if the name is not in the table; the short names mu-, mu+, pi-, pi+ of the VLPL family (GEM-PIC-RZ) are accepted
inline const NamedParticle* find_particle(const std::string& name) {
    int n;
    const NamedParticle* P = named_particles(n);
    const std::string nm = name == "mu-" ? "muon-" : name == "mu+" ? "muon+" : name == "pi-" ? "pion-" : name == "pi+" ? "pion+" : name;
    for (int k = 0; k < n; ++k)
        if (nm == P[k].name) return &P[k];
    return nullptr;
}

inline std::string particle_names() {
    int n;
    const NamedParticle* P = named_particles(n);
    std::string s;
    for (int k = 0; k < n; ++k) s += (k ? ", " : "") + std::string(P[k].name);
    return s + " (short mu-, mu+, pi-, pi+)";
}

// mass in units of m_e
inline double particle_mass_me(const NamedParticle& p) { return p.mass_mev / particle_mec2_mev; }

// particle.mass of the VLPL family (decision 136): "<number> [unit]", unit m_e (default), m_mu, m_pi, m_p, u, MeV/c^2,
// GeV/c^2 or kg; returns the mass in units of m_e, or a value <= 0 with the reason in err
inline double particle_mass_parse(const std::string& v, std::string& err) {
    size_t pos = 0;
    double x = 0;
    try { x = std::stod(v, &pos); } catch (...) { err = "a number with an optional unit expected"; return -1; }
    std::string u = v.substr(pos);
    while (!u.empty() && (u.front() == ' ' || u.front() == '\t')) u.erase(0, 1);
    while (!u.empty() && (u.back() == ' ' || u.back() == '\t')) u.pop_back();
    double f = 0;
    if (u.empty() || u == "m_e" || u == "me") f = 1;
    else if (u == "m_mu") f = particle_mass_me(*find_particle("muon+"));
    else if (u == "m_pi") f = particle_mass_me(*find_particle("pion+"));
    else if (u == "m_p") f = particle_mass_me(*find_particle("proton"));
    else if (u == "u") f = 1822.888486209;                      // atomic mass unit / m_e (CODATA 2018)
    else if (u == "MeV/c^2" || u == "MeV/c2") f = 1 / particle_mec2_mev;
    else if (u == "GeV/c^2" || u == "GeV/c2") f = 1e3 / particle_mec2_mev;
    else if (u == "kg") f = 1 / 9.1093837015e-31;
    else { err = "unknown unit '" + u + "' (m_e, m_mu, m_pi, m_p, u, MeV/c^2, GeV/c^2, kg)"; return -1; }
    if (!(x > 0)) { err = "must be > 0"; return -1; }
    return x * f;
}
