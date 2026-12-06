// Analytic lasers (blocks `analytic_laser [<name>]`, docs/specs/analytic_laser.md, decision 129): paraxial Gaussian pulses in an
// arbitrary direction (any unit vector: along, against or across the transport axis, oblique, from the side), whose field is
// evaluated at the particles only. It is never put on the grid, never deposited, never evolved
// (side-injected ionizing pulses that cross a dilute plasma or an empty bubble over a few um and are not changed by it).
//
// Pulse j (particle axes; RZ: (z, x, y)): focus f, propagation n, polarization e (perpendicular to n), b = n x e. With
// d = x - f, zeta = d . n, rho_e = d . e, rho_b = d . b, rho^2 = rho_e^2 + rho_b^2, z_R = k w0^2 / 2, Q = 1 / (1 + i zeta / z_R):
//   A   = Q exp(-Q rho^2 / w0^2)                      (|A| = (w0 / w) exp(-rho^2 / w^2), arg A = - Gouy + curvature phase)
//   t'  = t - t_c - zeta - Im(-Q rho^2 / w0^2) / k    (the retarded time on the curved front; t_c: peak at the focus)
//   Ec  = E0 g(t') A exp(-i k (t - t_c - zeta) + i cep),  E0 = a0 k  (fields in m c omega0 / e, k = lambda0 / lambda)
//   E   = Re(Ec) e + Re(i/k dA_e Ec) n,  B = Re(Ec) b + Re(i/k dA_b Ec) n,  dA_e = -2 Q rho_e / w0^2,  dA_b = -2 Q rho_b / w0^2
// the paraxial beam with Gouy phase and curvature, and the first-order longitudinal components from div E = div B = 0
// (`longitudinal = false` drops them). cep = 0: the crest of the carrier at the envelope peak at the focus (a cosine pulse).
// Envelope g: gaussian exp(-2 ln 2 t'^2 / tau^2) (tau = intensity FWHM, as laser.duration) or cos2: cos^2(pi t' / L) for
// |t'| < L / 2 with the same intensity FWHM (L = pi tau / (2 acos(2^-1/4)) = 2.747 tau).
//
// The carrier (e.g. 266 nm) need not be resolved by the main step: a particle "near" a pulse (|A| g above `cutoff` somewhere in
// the step's interval) is sub-cycled with h = dt / M (M odd, from substeps per carrier period of the shortest wavelength):
// - push (an_push): the kicks of the interval [t_n - dt/2, t_n + dt/2] at T_i = t_n + i h, i = -(M-1)/2 .. (M-1)/2, with the
//   grid field of the step held and the analytic field at T_i; the drift x^n -> x^{n+1} is integrated over the sub-steps
//   [T_i, T_i+1], i = 0 .. M - 1, with the momenta at T_i + h/2 (the kicks beyond t_n + dt/2 are a look-ahead for the drift only:
//   u^{n+1/2} is the momentum after kick (M-1)/2). M = 1 is the plain leapfrog. A particle born at t_b in the step (ionization)
//   gets only the kicks after t_b (the first one in part).
// - ionization (an_ion_sample): the ADK waiting times over the same interval with |E_grid + E_an(T_i)| per sub-step: the birth
//   time of every level at sub-step resolution, and the spot (tag) of the strongest pulse there (electron attributes t_birth,
//   spot and z_birth, the ion's position along the transport axis).
#pragma once
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>
#include "portable.hpp"
#include "pushers.hpp"
#include "ionization.hpp"

struct AnPulse {
    double f[3], n[3], e[3], b[3];   // focus, propagation, polarization, n x e (particle axes, code units)
    double k = 1, E0 = 0, w0 = 1, zr = 1, tc = 0, tau = 1, cep = 0;
    double L = 0;                    // cos2: the full length of the field envelope (code time)
    double tmax = 0;                 // |t'| beyond which g < cutoff (gaussian) or g = 0 (cos2)
    double cut = 1e-5;               // relative field below which the pulse is left out at a particle
    double lcut = -11.512925464970229;   // ln(cut)
    int env = 0;                     // 0 gaussian, 1 cos2
    int lon = 1;                     // first-order longitudinal components
    int spot = 1;                    // tag of the electrons it ionizes
};

constexpr int AN_NEAR = 16;          // pulses near one particle at most (more: the strongest-by-index first AN_NEAR)

struct AnView {
    const AnPulse* p = nullptr;
    const int* act = nullptr;        // pulses that can reach this rank's box in this step
    int na = 0;
    int M = 1;                       // sub-steps per main step (odd)
    double t = 0, dt = 1;            // t_n, the main step

    HD double env(const AnPulse& P, double tp) const {
        if (P.env == 1) {
            if (fabs(tp) >= 0.5 * P.L) return 0.0;
            const double c = cos(M_PI * tp / P.L);
            return c * c;
        }
        return exp(-1.3862943611198906 * tp * tp / (P.tau * P.tau));
    }
    // geometry of pulse P at x: zeta, rho_e, rho_b, Q (qr, qi), ar = Re(-Q rho^2/w0^2), ai = Im(...)
    HD void geo(const AnPulse& P, const double x[3], double& zeta, double& re, double& rb, double& qr, double& qi, double& ar,
                double& ai) const {
        const double d0 = x[0] - P.f[0], d1 = x[1] - P.f[1], d2 = x[2] - P.f[2];
        zeta = d0 * P.n[0] + d1 * P.n[1] + d2 * P.n[2];
        re = d0 * P.e[0] + d1 * P.e[1] + d2 * P.e[2];
        rb = d0 * P.b[0] + d1 * P.b[1] + d2 * P.b[2];
        const double s = zeta / P.zr, den = 1.0 / (1.0 + s * s), r2 = (re * re + rb * rb) / (P.w0 * P.w0);
        qr = den; qi = -s * den;
        ar = -qr * r2; ai = -qi * r2;
    }
    // the largest |A| g of pulse j at x over times [ta, tb] (relative to E0)
    HD double bound(int j, const double x[3], double ta, double tb) const {
        const AnPulse& P = p[j];
        double zeta, re, rb, qr, qi, ar, ai;
        geo(P, x, zeta, re, rb, qr, qi, ar, ai);
        const double sh = P.tc + zeta + ai / P.k;               // t' = t - sh
        const double a = ta - sh, b = tb - sh;
        if (a > P.tmax || b < -P.tmax || ar < P.lcut) return 0.0;   // outside in time, or transversely (|A| <= e^ar)
        const double mag = sqrt(qr) * exp(ar);                  // |Q| = sqrt(den)
        const double tp = (a <= 0 && b >= 0) ? 0.0 : (a > 0 ? a : b);
        return mag * env(P, tp);
    }
    // the near pulses at x for [ta, tb] into list (at most AN_NEAR); returns their number
    HD int near(const double x[3], double ta, double tb, int* list) const {
        int m = 0;
        for (int q = 0; q < na && m < AN_NEAR; ++q) {
            const int j = act[q];
            if (bound(j, x, ta, tb) > p[j].cut) list[m++] = j;
        }
        return m;
    }
    // adds the field of pulse j at x, time t; returns |E_an|^2 of this pulse
    HD double add(int j, const double x[3], double t, double E[3], double B[3]) const {
        const AnPulse& P = p[j];
        double zeta, re, rb, qr, qi, ar, ai;
        geo(P, x, zeta, re, rb, qr, qi, ar, ai);
        const double tp = t - P.tc - zeta - ai / P.k;
        const double g = env(P, tp);
        if (g == 0.0) return 0.0;
        // Ec = E0 g |..| e^{ar} Q e^{i ai} e^{-i k tp'}: with tp = t - tc - zeta - ai/k, -k (t - tc - zeta) + ai = -k tp
        const double mag = P.E0 * g * exp(ar), ph = -P.k * tp + P.cep;
        const double c = cos(ph), s = sin(ph);
        const double er = mag * (qr * c - qi * s), ei = mag * (qr * s + qi * c);      // Ec = mag Q e^{i ph}
        double en = 0, bn = 0;
        if (P.lon) {                                            // Re(i (-2 rho / (k w0^2)) Q Ec)
            const double ce = -2.0 * re / (P.k * P.w0 * P.w0), cb = -2.0 * rb / (P.k * P.w0 * P.w0);
            const double fr = -qi, fi = qr;                     // i Q
            en = ce * (fr * er - fi * ei);
            bn = cb * (fr * er - fi * ei);
        }
        for (int a = 0; a < 3; ++a) {
            E[a] += er * P.e[a] + en * P.n[a];
            B[a] += er * P.b[a] + bn * P.n[a];
        }
        return er * er + en * en;
    }
};

// Sub-cycled push of one particle near a pulse (see the head of the file). xg: position at t_n (particle axes, absolute),
// Eg, Bg: the grid (and external) field of the step, u: u^{n-1/2} in, u^{n+1/2} out, dx: x^{n+1} - x^n. tb: birth time
// (-1e300: none). Returns false (nothing changed) if no pulse is near.
HD inline bool an_push(const AnView& A, Pusher pu, double qmdt, const double xg[3], const double Eg[3], const double Bg[3],
                       double tb, double u[3], double dx[3]) {
    int nl[AN_NEAR];
    const int m = A.near(xg, A.t - 0.5 * A.dt, A.t + A.dt, nl);
    if (m == 0) return false;
    const int M = A.M, H = (M - 1) / 2;
    const double h = A.dt / M, t = A.t;
    const double ig0 = 1.0 / sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    const double v0[3] = {u[0] * ig0, u[1] * ig0, u[2] * ig0};
    double uh[3] = {u[0], u[1], u[2]};
    dx[0] = dx[1] = dx[2] = 0;
    for (int i = -H; i < M; ++i) {
        const double Ti = t + i * h;
        double f = 1.0;
        if (tb >= Ti + 0.5 * h) f = 0.0;
        else if (tb > Ti - 0.5 * h) f = (Ti + 0.5 * h - tb) / h;
        if (f > 0) {
            double xp[3];
            for (int a = 0; a < 3; ++a) xp[a] = i <= 0 ? xg[a] + (Ti - t) * v0[a] : xg[a] + dx[a];
            double E[3] = {Eg[0], Eg[1], Eg[2]}, B[3] = {Bg[0], Bg[1], Bg[2]};
            for (int q = 0; q < m; ++q) A.add(nl[q], xp, Ti, E, B);
            push_momentum_inline(pu, qmdt * f / M, E, B, u);
        }
        if (i == H) { uh[0] = u[0]; uh[1] = u[1]; uh[2] = u[2]; }
        if (i >= 0) {
            const double ig = h / sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
            dx[0] += u[0] * ig; dx[1] += u[1] * ig; dx[2] += u[2] * ig;
        }
    }
    u[0] = uh[0]; u[1] = uh[1]; u[2] = uh[2];
    return true;
}

// Sub-stepped ionization of one ion near the pulses nl[0 .. m): the levels z, z + 1, ... (below zmax) over [t_n - dt/2,
// t_n + dt/2], the same random numbers as ion_sample (key + k). For every level that goes, ev(j, t_birth, E_birth, spot) with
// j = 0, 1, ... (E_birth: grid + analytic field at the birth sub-step). Returns the number of levels.
template <class Ev>
HD inline int an_ion_sample(const AnView& A, const int* nl, int m, const IonLevel* lev, int z, int zmax, const double x[3],
                            const double Eg[3], unsigned long long key, const Ev& ev) {
    if (z >= zmax) return 0;
    const int M = A.M, H = (M - 1) / 2;
    const double h = A.dt / M;
    int k = z;
    double D = -log(ion_uniform(key + (unsigned long long)k));   // optical depth to the next event
    for (int i = -H; i <= H && k < zmax; ++i) {
        const double Ti = A.t + i * h;
        double E[3] = {Eg[0], Eg[1], Eg[2]}, B[3] = {0, 0, 0};
        int best = -1;
        double bmax = -1;
        for (int q = 0; q < m; ++q) {
            const double a2 = A.add(nl[q], x, Ti, E, B);
            if (a2 > bmax) { bmax = a2; best = nl[q]; }
        }
        const double a = sqrt(E[0] * E[0] + E[1] * E[1] + E[2] * E[2]);
        double left = h, ts = Ti - 0.5 * h;
        while (k < zmax) {
            const double w = ion_rate(lev[k], a);
            if (!(w > 0) || w * left < D) { if (w > 0) D -= w * left; break; }
            const double tau = D / w;
            ts += tau; left -= tau;
            ev(k - z, ts, E, best >= 0 && bmax > 0 ? A.p[best].spot : 0);
            ++k;
            if (k < zmax) D = -log(ion_uniform(key + (unsigned long long)k));
        }
    }
    return k - z;
}

// ---------------------------------------------------------------- host side (analytic_laser.cpp)
struct AnalyticLaserConfig {
    std::string name;
    AnPulse P;                       // in code units, particle axes
    double a0 = 0, lambda = 0;       // for the summary (lambda in m)
    int substeps = 32;               // sub-steps per carrier period (at least)
};
class Deck;
struct Config;
class Simulation;
class Operator;
// blocks analytic_laser [<name>] (k0 = 2 pi / grid.lambda0 [1/m])
std::vector<AnalyticLaserConfig> analytic_lasers_from_deck(const Deck& d, const Config& c, double k0);
void analytic_check(const Config& c);                     // refused combinations
void analytic_summary(FILE* f, const Config& c, double dt);
// the device table (process-wide, as the quadrupoles); set at setup
void set_analytic_lasers(const std::vector<AnalyticLaserConfig>& v, double dt);
// the view of this step (na = 0: no pulse can reach this rank's box now, or none at all)
AnView analytic_view();
// registers t_birth (F64) and spot (I32) on the electron species of the ionizable species (before the load or restart)
void analytic_register(Simulation& s);
// the stage-Inject operator that sets the time and the active pulses of each step (null if none)
std::unique_ptr<Operator> make_analytic_operator();
// the field of all pulses at one point (tests): E, B in code units, particle axes
void analytic_field_point(const double x[3], double t, double E[3], double B[3]);
