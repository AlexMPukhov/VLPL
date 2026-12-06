// Analytic lasers (analytic_laser.hpp, docs/specs/analytic_laser.md, decision 129): deck blocks, the device table, the
// operator that sets the time and the active pulses of every step, the attributes of the born electrons.
#include "analytic_laser.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include "deck.hpp"
#include "sim.hpp"

namespace {
constexpr double C_SI = 299792458.0;

struct AnTable {
    std::vector<AnPulse> host;
    Buf<AnPulse> dev;
    Buf<int> act;
    std::vector<int> hact;
    int na = 0, M = 1;
    double t = 0, dt = 1;
};
AnTable& table() {                                   // process lifetime (never freed), as the quadrupole table
    static AnTable* t = new AnTable;
    return *t;
}

// a direction in the physical axes of the geometry ("x", "-y", "+z" or "vx, vy, vz") -> particle axes (RZ: (z, x, y))
void axis_vector(const std::string& b, const std::string& key, const std::string& text, bool rz, double v[3]) {
    double p[3] = {0, 0, 0};                         // physical (x, y, z)
    std::string t = text;
    t.erase(std::remove(t.begin(), t.end(), ' '), t.end());
    double sgn = 1;
    if (!t.empty() && (t[0] == '-' || t[0] == '+') && t.size() == 2) { sgn = t[0] == '-' ? -1 : 1; t = t.substr(1); }
    if (t == "x") p[0] = sgn;
    else if (t == "y") p[1] = sgn;
    else if (t == "z") p[2] = sgn;
    else {
        std::string s = text;
        for (char& ch : s) if (ch == ',') ch = ' ';
        std::istringstream is(s);
        int n = 0;
        for (std::string w; is >> w;) {
            if (n == 3) throw std::runtime_error(b + "." + key + ": an axis (x, -y, ...) or three numbers vx, vy, vz");
            try { p[n++] = std::stod(w); } catch (...) { throw std::runtime_error(b + "." + key + ": not a number: " + w); }
        }
        if (n != 3) throw std::runtime_error(b + "." + key + ": an axis (x, -y, ...) or three numbers vx, vy, vz");
    }
    const double l = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    if (!(l > 0)) throw std::runtime_error(b + "." + key + ": a nonzero vector");
    if (rz) { v[0] = p[2] / l; v[1] = p[0] / l; v[2] = p[1] / l; }
    else { v[0] = p[0] / l; v[1] = p[1] / l; v[2] = p[2] / l; }
}

class AnalyticOp : public Operator {
public:
    const char* name() const override { return "analytic_lasers"; }
    Stage stage() const override { return Stage::Inject; }
    void apply(Simulation& s) override {
        AnTable& T = table();
        const Domain& d = s.dom;
        T.t = s.t;
        // the box of this rank (two cells of margin along the transport axis), RZ transversely [-R, R]
        double lo[3], hi[3];
        lo[0] = d.lo(0) - 2 * d.h[0]; hi[0] = d.hi(0) + 2 * d.h[0];
        for (int a = 1; a < 3; ++a) {
            if (s.cfg.rz) { const double R = s.rz->grid().R(); lo[a] = -R; hi[a] = R; }
            else { lo[a] = d.lo(a) - 2 * d.h[a]; hi[a] = d.hi(a) + 2 * d.h[a]; }
        }
        T.hact.clear();
        for (size_t j = 0; j < T.host.size(); ++j) {
            const AnPulse& P = T.host[j];
            double zmin = 1e300, zmax = -1e300, r2max = 0;
            for (int c = 0; c < 8; ++c) {
                const double x[3] = {c & 1 ? hi[0] : lo[0], c & 2 ? hi[1] : lo[1], c & 4 ? hi[2] : lo[2]};
                const double dd[3] = {x[0] - P.f[0], x[1] - P.f[1], x[2] - P.f[2]};
                const double z = dd[0] * P.n[0] + dd[1] * P.n[1] + dd[2] * P.n[2];
                zmin = std::min(zmin, z); zmax = std::max(zmax, z);
                r2max = std::max(r2max, dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2] - z * z);
            }
            const double cmax = r2max / (4 * P.zr);          // the largest curvature delay Im(..)/k
            if (s.t + s.dom.dt() >= P.tc + zmin - cmax - P.tmax && s.t - 0.5 * s.dom.dt() <= P.tc + zmax + cmax + P.tmax)
                T.hact.push_back(int(j));
        }
        T.na = int(T.hact.size());
        if (T.na) {
            if (T.act.size() < T.hact.size()) T.act.resize(T.hact.size());
            T.act.from_host(T.hact.data(), 0, T.hact.size());
        }
    }
};
}  // namespace

std::vector<AnalyticLaserConfig> analytic_lasers_from_deck(const Deck& d, const Config& c, double k0) {
    std::vector<AnalyticLaserConfig> v;
    int ordinal = 0;
    for (const std::string& b : d.block_names()) {
        if (b != "analytic_laser" && b.rfind("analytic_laser ", 0) != 0) continue;
        ++ordinal;
        AnalyticLaserConfig A;
        A.name = b == "analytic_laser" ? "" : b.substr(15);
        AnPulse& P = A.P;
        A.lambda = d.num(b, "wavelength", Kind::Length);
        P.k = c.lambda0 / A.lambda;
        if (d.has(b, "a0") == d.has(b, "intensity")) throw std::runtime_error(b + ": a0 or intensity (W/cm^2), one of them");
        // linear polarization: a0 = 0.855 lambda[um] sqrt(I / 1e18 W/cm^2)
        A.a0 = d.has(b, "a0") ? d.num(b, "a0", Kind::None)
                              : 0.85486 * (A.lambda * 1e6) * std::sqrt(d.num(b, "intensity", Kind::None) / 1e18);
        P.E0 = A.a0 * P.k;
        P.w0 = d.num(b, "waist", Kind::Length) * k0;
        P.zr = 0.5 * P.k * P.w0 * P.w0;
        // focus: RZ (z, x, y) particle axes, transverse default the axis; Cart3D default the box centre
        const double yb = c.rz ? 0.0 : 0.5 * c.N[1] * c.h[1] / k0, zb = c.rz ? 0.0 : 0.5 * c.N[2] * c.h[2] / k0;
        const double fx = d.num(b, "x_focus", Kind::Length, c.rz ? 0.0 : -1e300), fy = d.num(b, "y_focus", Kind::Length, c.rz ? 0.0 : yb);
        const double fz = d.num(b, "z_focus", Kind::Length, c.rz ? -1e300 : zb);
        if (c.rz) {
            if (fz == -1e300) throw std::runtime_error(b + ".z_focus is required");
            P.f[0] = fz * k0; P.f[1] = fx * k0; P.f[2] = fy * k0;
        } else {
            if (fx == -1e300) throw std::runtime_error(b + ".x_focus is required");
            P.f[0] = fx * k0; P.f[1] = fy * k0; P.f[2] = fz * k0;
        }
        axis_vector(b, "direction", d.str(b, "direction"), c.rz, P.n);
        double pol[3];
        axis_vector(b, "polarization", d.str(b, "polarization"), c.rz, pol);
        const double pn = pol[0] * P.n[0] + pol[1] * P.n[1] + pol[2] * P.n[2];
        for (int a = 0; a < 3; ++a) P.e[a] = pol[a] - pn * P.n[a];
        const double el = std::sqrt(P.e[0] * P.e[0] + P.e[1] * P.e[1] + P.e[2] * P.e[2]);
        if (!(el > 1e-6)) throw std::runtime_error(b + ".polarization must not be parallel to direction");
        for (int a = 0; a < 3; ++a) P.e[a] /= el;
        P.b[0] = P.n[1] * P.e[2] - P.n[2] * P.e[1];
        P.b[1] = P.n[2] * P.e[0] - P.n[0] * P.e[2];
        P.b[2] = P.n[0] * P.e[1] - P.n[1] * P.e[0];
        P.tau = d.num(b, "duration", Kind::Time) * C_SI * k0;
        const std::string env = d.str(b, "envelope", "gaussian");
        if (env != "gaussian" && env != "cos2") throw std::runtime_error(b + ".envelope: gaussian or cos2");
        P.env = env == "cos2" ? 1 : 0;
        P.L = M_PI * P.tau / (2 * std::acos(std::pow(2.0, -0.25)));
        P.tc = d.num(b, "t_peak", Kind::Time) * C_SI * k0;
        P.cep = d.num(b, "cep", Kind::Angle, 0.0);
        P.cut = d.num(b, "cutoff", Kind::None, 1e-5);
        P.lcut = std::log(P.cut);
        P.lon = d.flag(b, "longitudinal", true) ? 1 : 0;
        P.spot = int(d.integer(b, "spot", ordinal));
        A.substeps = int(d.integer(b, "substeps", 32));
        if (!(A.a0 > 0) || !(P.w0 > 0) || !(P.tau > 0) || !(P.cut > 0 && P.cut < 1) || A.substeps < 4 || P.spot < 1)
            throw std::runtime_error(b + ": a0 > 0, waist > 0, duration > 0, 0 < cutoff < 1, substeps >= 4, spot >= 1");
        P.tmax = P.env == 1 ? 0.5 * P.L : P.tau * std::sqrt(std::log(1 / P.cut) / (2 * std::log(2.0)));
        if (P.k * P.w0 < 2) std::fprintf(stderr, "warning: %s: k w0 = %.2f < 2: the paraxial field is a rough model this tightly focused\n",
                                         b.c_str(), P.k * P.w0);
        v.push_back(A);
    }
    return v;
}

void analytic_check(const Config& c) {
    if (c.analytic.empty()) return;
    if (c.flat) throw std::runtime_error("analytic_laser: Cart3D or RZ (not the flat 2D geometry)");
    if (c.boost.on) throw std::runtime_error("analytic_laser: not in the boosted frame");
    if (c.mover_implicit) throw std::runtime_error("analytic_laser: not with numerics.mover = implicit");
    if (qed_active(c)) throw std::runtime_error("analytic_laser: not with spin or QED (their split push)");
}

void analytic_summary(FILE* f, const Config& c, double dt) {
    if (c.analytic.empty()) return;
    set_analytic_lasers(c.analytic, dt);             // the number of sub-steps
    const AnTable& T = table();
    const double k0 = 2 * M_PI / c.lambda0;
    std::fprintf(f, "  analytic lasers: %zu (fields at the particles only; sub-cycles of %d steps of dt / %d near a pulse)\n",
                 c.analytic.size(), T.M, T.M);
    for (const AnalyticLaserConfig& A : c.analytic) {
        const AnPulse& P = A.P;
        std::fprintf(f, "    %s: lambda %.4g nm, a0 %.4g, w0 %.4g um, z_R %.4g um, duration %.4g fs (%s), t_peak %.6g fs, spot %d, "
                        "focus (%.6g, %.6g, %.6g) um, n (%.4f, %.4f, %.4f), e (%.4f, %.4f, %.4f) [particle axes%s]\n",
                     A.name.empty() ? "analytic_laser" : A.name.c_str(), A.lambda * 1e9, A.a0, P.w0 / k0 * 1e6, P.zr / k0 * 1e6,
                     P.tau / (C_SI * k0) * 1e15, P.env ? "cos2" : "gaussian", P.tc / (C_SI * k0) * 1e15, P.spot,
                     P.f[0] / k0 * 1e6, P.f[1] / k0 * 1e6, P.f[2] / k0 * 1e6, P.n[0], P.n[1], P.n[2], P.e[0], P.e[1], P.e[2],
                     c.rz ? " z, x, y" : " x, y, z");
    }
}

void set_analytic_lasers(const std::vector<AnalyticLaserConfig>& v, double dt) {
    AnTable& T = table();
    T.host.clear();
    T.M = 1;
    T.dt = dt;
    for (const AnalyticLaserConfig& A : v) {
        T.host.push_back(A.P);
        const int m = int(std::ceil(dt * A.P.k * A.substeps / (2 * M_PI) - 1e-9));
        T.M = std::max(T.M, m);
    }
    if (T.M % 2 == 0) ++T.M;
    if (!T.host.empty()) {
        if (T.dev.size() < T.host.size()) T.dev.resize(T.host.size());
        T.dev.from_host(T.host.data(), 0, T.host.size());
    }
    T.na = 0;
}

AnView analytic_view() {
    AnTable& T = table();
    AnView v;
    v.p = T.dev.data(); v.act = T.act.data(); v.na = T.na; v.M = T.M; v.t = T.t; v.dt = T.dt;
    return v;
}

void analytic_register(Simulation& s) {
    const Config& c = s.cfg;
    set_analytic_lasers(c.analytic, s.dom.dt());
    if (c.analytic.empty()) return;
    for (const SpeciesConfig& sc : c.species) {
        if (!sc.ion.on) continue;
        for (size_t j = 0; j < c.species.size(); ++j)
            if (c.species[j].name == sc.ion.electrons) {
                s.species[j].require("t_birth", Attr::F64, -1e300);
                s.species[j].require("z_birth", Attr::F64, -1e300);
                s.species[j].require("spot", Attr::I32, 0);
            }
    }
}

std::unique_ptr<Operator> make_analytic_operator() { return std::make_unique<AnalyticOp>(); }

void analytic_field_point(const double x[3], double t, double E[3], double B[3]) {
    const AnTable& T = table();
    AnView v;
    v.p = T.host.data(); v.M = T.M; v.t = t; v.dt = T.dt;
    E[0] = E[1] = E[2] = B[0] = B[1] = B[2] = 0;
    for (size_t j = 0; j < T.host.size(); ++j) v.add(int(j), x, t, E, B);
}
