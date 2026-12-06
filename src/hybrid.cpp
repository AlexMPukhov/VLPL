// Hybrid fluid markers (hybrid.hpp, docs/specs/hybrid.md, decision 132).
#include "hybrid.hpp"
#include <algorithm>
#include <functional>
#include <random>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include "atomic.hpp"
#include "collision_kernels.hpp"
#include "comm.hpp"
#include "deck.hpp"
#include "fields.hpp"
#include "fsutil.hpp"
#include "medium.hpp"
#include "pipeline.hpp"
#include "plasma_state.hpp"
#include "sim.hpp"

HybridConfig hybrid_block(const Deck& d, double k0, bool rz, bool flat) {
    HybridConfig h;
    const std::string b = "hybrid";
    if (!d.has_block(b) || !d.flag(b, "enabled", true)) return h;
    h.on = true;
    if (rz) throw std::runtime_error("hybrid: Cartesian geometry (3D, cartesian2d) only yet");
    h.pstate = d.str(b, "plasma_state", "");
    if (!h.pstate.empty()) {                         // n_i, Z, T_e, T_i, v per marker from the plasma state file
        for (const char* k : {"density", "profile", "charge_state", "T_e", "T_i", "mass"})
            if (d.has(b, k)) throw std::runtime_error(std::string("hybrid.") + k + ": not with plasma_state (the file sets the plasma)");
        if (!d.has(b, "element")) throw std::runtime_error("hybrid.plasma_state: needs element");
        h.switch_density = d.num(b, "switch_density", Kind::Density);
        if (!(h.switch_density > 0)) throw std::runtime_error("hybrid.switch_density > 0");
        h.ne = h.switch_density;                     // placeholders for the checks below (the file sets each marker)
        h.Z = 1;
    } else {
        if (d.has(b, "switch_density")) throw std::runtime_error("hybrid.switch_density: only with plasma_state");
        h.ne = d.num(b, "density", Kind::Density);
        h.Z = d.num(b, "charge_state", Kind::None, 1.0);
    }
    const double u_me = 1822.888486209;              // atomic mass unit / m_e (CODATA 2018)
    if (d.has(b, "element") && d.has(b, "mass")) throw std::runtime_error("hybrid: element or mass (m_e), not both");
    if (d.has(b, "element")) {
        const Element* el = find_element(d.str(b, "element"));
        if (!el) throw std::runtime_error("hybrid.element: unknown element " + d.str(b, "element"));
        h.M = el->mass_u * u_me;
        h.element = el->symbol;
        if (h.Z > el->Z) throw std::runtime_error("hybrid.charge_state above the atomic number of " + el->symbol);
    } else h.M = d.num(b, "mass", Kind::None, 1836.15267343);
    const double mec2 = 0.51099895000;               // MeV (Kind::Energy is in MeV)
    h.Te = d.num(b, "T_e", Kind::Energy, 0.0) / mec2;
    h.Ti = d.num(b, "T_i", Kind::Energy, 0.0) / mec2;
    if (d.has(b, "collision_frequency") && d.str(b, "collision_frequency") == "spitzer") h.spitzer = true;
    else h.nu = d.num(b, "collision_frequency", Kind::None, 0.0);
    h.gamma = d.num(b, "gamma", Kind::None, 5.0 / 3.0);
    h.ppc[0] = int(d.integer(b, "ppc_x", 2));
    h.ppc[1] = int(d.integer(b, "ppc_y", 2));
    h.ppc[2] = flat ? 1 : int(d.integer(b, "ppc_z", 2));
    h.every = int(d.integer(b, "every", 10));
    h.force = d.flag(b, "force", true);
    h.pressure = d.flag(b, "pressure", true);
    h.profile_every = d.integer(b, "profile_every", 0);
    h.collisions = d.flag(b, "collisions", true);
    h.coulomb_log = d.num(b, "coulomb_log", Kind::None, 0.0);
    if (h.coulomb_log < 0) throw std::runtime_error("hybrid.coulomb_log >= 0 (0: automatic)");
    if (d.has(b, "return_density") && h.pstate.empty()) throw std::runtime_error("hybrid.return_density: only with plasma_state");
    if (!h.pstate.empty()) {
        h.return_density = d.has(b, "return_density") ? d.num(b, "return_density", Kind::Density) : h.switch_density;
        if (h.return_density < 0) throw std::runtime_error("hybrid.return_density >= 0 (0: markers stay markers)");
    }
    if (h.profile_every < 0) throw std::runtime_error("hybrid.profile_every >= 0");
    if (!(h.ne > 0) || !(h.Z > 0) || !(h.M > 0) || h.Te < 0 || h.Ti < 0 || h.nu < 0 || !(h.gamma >= 1))
        throw std::runtime_error("hybrid: density > 0, charge_state > 0, mass > 0, T_e, T_i >= 0, collision_frequency >= 0, gamma >= 1");
    if (h.ppc[0] < 1 || h.ppc[1] < 1 || h.ppc[2] < 1 || h.every < 1) throw std::runtime_error("hybrid: ppc_x, ppc_y, ppc_z, every >= 1");
    if (d.has(b, "profile")) {
        std::string t = d.str(b, "profile");
        if (t.size() >= 2 && t.front() == '"' && t.back() == '"') t = t.substr(1, t.size() - 2);
        const UnitFn u = [k0](const std::string& n, double& f) { return unit_to_code(n, k0, f); };
        try { h.profile = Expr(t, {"x", "y", "z"}, u); }
        catch (const std::exception& ex) { throw std::runtime_error(std::string("hybrid.profile: ") + ex.what()); }
    }
    return h;
}

namespace {
// the linear-weight nodes of a point for the positions of current component c (Jx (0, 0, 0), Jy (1/2, 1/2, 0), Jz (1/2, 0, 1/2)
// in cells; cartesian2d: one z plane)
struct Nodes {
    int i0[3];
    double w[3][2];
};
inline void nodes(const Domain& d, int c, const double r[3], Nodes& N) {
    static const double off[3][3] = {{0, 0, 0}, {0.5, 0.5, 0}, {0.5, 0, 0.5}};
    for (int a = 0; a < 3; ++a) {
        if (a == 2 && d.flat) { N.i0[2] = 0; N.w[2][0] = 1; N.w[2][1] = 0; continue; }
        const double s = (r[a] - d.lo(a)) / d.h[a] - off[c][a], fl = std::floor(s), f = s - fl;
        N.i0[a] = int(fl); N.w[a][0] = 1 - f; N.w[a][1] = f;
    }
}
template <class Fn> inline void each(const Nodes& N, bool flat, Fn fn) {
    for (int c = 0; c < (flat ? 1 : 2); ++c)
        for (int b = 0; b < 2; ++b)
            for (int a = 0; a < 2; ++a) {
                const double w = N.w[0][a] * N.w[1][b] * N.w[2][c];
                if (w != 0.0) fn(N.i0[0] + a, N.i0[1] + b, N.i0[2] + c, w);
            }
}
struct Host {
    std::vector<double> x, y, z, vx, vy, vz, w, te, ti, nl, zb;   // zb: the charge state of each marker
};
Host get(const Hybrid& H) {
    const Species& m = H.mk;
    return Host{m.get(Species::X), m.get(Species::Y), m.get(Species::Z), m.get(Species::UX), m.get(Species::UY), m.get(Species::UZ),
                m.get(Species::W), m.get(H.ste), m.get(H.sti), m.get(H.snl), m.get(H.szb)};
}
void put(Hybrid& H, const Host& h) {
    Species& m = H.mk;
    m.set(Species::X, h.x); m.set(Species::Y, h.y); m.set(Species::Z, h.z);
    m.set(Species::UX, h.vx); m.set(Species::UY, h.vy); m.set(Species::UZ, h.vz);
    m.set(Species::W, h.w); m.set(H.ste, h.te); m.set(H.sti, h.ti); m.set(H.snl, h.nl); m.set(H.szb, h.zb);
}
// sum over the markers of val(p) S_c(p) into F (owned + guards added, then the guards exchanged: valid everywhere)
template <class V> void deposit(const Domain& d, Comm& comm, const Host& h, int c, Field& F, V val) {
    std::vector<double> a(F.host().size(), 0.0);
    for (size_t p = 0; p < h.x.size(); ++p) {
        const double r[3] = {h.x[p], h.y[p], h.z[p]}, v = val(p);
        Nodes N;
        nodes(d, c, r, N);
        each(N, d.flat, [&](int i, int j, int k, double w) { a[F.idx(i, j, k)] += v * w; });
    }
    F.upload(a);
    comm.add_guards(d, {&F});
    comm.exchange(d, {&F});
}
// quadratic B-spline weights of a point on the Jx nodes (3 per axis; cartesian2d: one z plane) and their gradients
struct QNodes {
    int i0[3];
    double w[3][3], g[3][3];
};
inline void qnodes(const Domain& d, const double r[3], QNodes& q) {
    for (int a = 0; a < 3; ++a) {
        if (a == 2 && d.flat) { q.i0[2] = 0; q.w[2][0] = 1; q.w[2][1] = q.w[2][2] = 0; q.g[2][0] = q.g[2][1] = q.g[2][2] = 0; continue; }
        const double s = (r[a] - d.lo(a)) / d.h[a], ic = std::floor(s + 0.5), u = s - ic, ih = 1.0 / d.h[a];
        q.i0[a] = int(ic) - 1;
        q.w[a][0] = 0.5 * (0.5 - u) * (0.5 - u); q.w[a][1] = 0.75 - u * u; q.w[a][2] = 0.5 * (0.5 + u) * (0.5 + u);
        q.g[a][0] = -(0.5 - u) * ih; q.g[a][1] = -2 * u * ih; q.g[a][2] = (0.5 + u) * ih;
    }
}
// fn(index, S, grad S) over the 3^D nodes
template <class Fn> inline void qeach(const Domain& d, const Field& F, const QNodes& q, Fn fn) {
    for (int c = 0; c < (d.flat ? 1 : 3); ++c)
        for (int b = 0; b < 3; ++b)
            for (int a = 0; a < 3; ++a) {
                const double S = q.w[0][a] * q.w[1][b] * q.w[2][c];
                const double G[3] = {q.g[0][a] * q.w[1][b] * q.w[2][c], q.w[0][a] * q.g[1][b] * q.w[2][c], q.w[0][a] * q.w[1][b] * q.g[2][c]};
                fn(F.idx(q.i0[0] + a, q.i0[1] + b, q.i0[2] + c), S, G);
            }
}
// the ion density at each marker, sum_q w_q S_i(x_q) / dV gathered with S_i(x_p) (quadratic weights; F: scratch)
inline std::vector<double> marker_density(const Domain& d, Comm& comm, const Host& h, Field& F) {
    const double iv = 1.0 / d.cell_volume();
    std::vector<double> a(F.host().size(), 0.0), out(h.x.size(), 0.0);
    for (size_t p = 0; p < h.x.size(); ++p) {
        const double r[3] = {h.x[p], h.y[p], h.z[p]};
        QNodes q;
        qnodes(d, r, q);
        qeach(d, F, q, [&](size_t ix, double S, const double*) { a[ix] += h.w[p] * iv * S; });
    }
    F.upload(a);
    comm.add_guards(d, {&F});
    comm.exchange(d, {&F});
    const std::vector<double> n = F.host();
    for (size_t p = 0; p < h.x.size(); ++p) {
        const double r[3] = {h.x[p], h.y[p], h.z[p]};
        QNodes q;
        qnodes(d, r, q);
        qeach(d, F, q, [&](size_t ix, double S, const double*) { out[p] += S * n[ix]; });
    }
    return out;
}
}  // namespace

void Hybrid::setup(const Domain& d, Comm& comm, Medium& M, const HybridConfig& c, const HybridSampler& sample) {
    cfg = c;
    dt = d.dt();
    if (d.ng < 2) throw std::runtime_error("hybrid: needs at least 2 guard cells (numerics.shape >= 2)");
    if (!cfg.pstate.empty() && !sample) throw std::runtime_error("hybrid.plasma_state: no sampler of the plasma state file");
    mk.name = "hybrid";
    mk.q = 0;
    mk.m = cfg.M;
    ste = mk.require("te", Attr::F64, cfg.Te);
    sti = mk.require("ti", Attr::F64, cfg.Ti);
    snl = mk.require("nl", Attr::F64, 0);
    szb = mk.require("zb", Attr::F64, cfg.Z);
    for (int a = 0; a < 9; ++a) { f[a].resize(d); f[a].fill(0); }
    for (int a = 0; a < 3; ++a) { q[a].resize(d); q[a].fill(0); }
    rm.resize(d); sa.resize(d); sb.resize(d);
    for (Field& s : sc) s.resize(d);
    const int px = cfg.ppc[0], py = cfg.ppc[1], pz = d.flat ? 1 : cfg.ppc[2];
    const double vol = d.cell_volume() / (px * py * pz);
    std::vector<double> h[Species::NC], te, ti, zb;
    for (int k = 0; k < (d.flat ? 1 : d.n[2]); ++k)
        for (int j = 0; j < d.n[1]; ++j)
            for (int i = 0; i < d.n[0]; ++i)
                for (int cc = 0; cc < pz; ++cc)
                    for (int b = 0; b < py; ++b)
                        for (int a = 0; a < px; ++a) {
                            const double x = d.lo(0) + (i + (a + 0.5) / px) * d.h[0];
                            const double y = d.lo(1) + (j + (b + 0.5) / py) * d.h[1];
                            const double z = d.lo(2) + (k + (cc + 0.5) / pz) * d.h[2];
                            HybridPoint s;
                            if (sample) {                  // the plasma state file: n_i, Z, T_e, T_i, v at the point
                                const double p[3] = {x, y, z};
                                if (!sample(p, s) || !(s.ni > 0)) continue;
                                if (!(s.z > 0)) throw std::runtime_error("hybrid.plasma_state: a marker point with charge state 0 above the switch");
                            } else {
                                const double fp = cfg.profile.empty() ? 1.0 : cfg.profile({x, y, z});
                                if (!(fp > 0)) continue;
                                s.ni = cfg.ne / cfg.Z * fp; s.z = cfg.Z; s.te = cfg.Te; s.ti = cfg.Ti;
                            }
                            const double v[Species::NC] = {x, y, z, s.v[0], s.v[1], d.flat ? 0.0 : s.v[2], s.ni * vol};
                            for (int r = 0; r < Species::NC; ++r) h[r].push_back(v[r]);
                            te.push_back(s.te); ti.push_back(s.ti); zb.push_back(s.z);
                        }
    mk.append(h);
    Host H = get(*this);                              // the density at each marker: the reference of the adiabatic law
    H.te = te; H.ti = ti; H.zb = zb;
    H.nl = marker_density(d, comm, H, sa);
    put(*this, H);
    wp2max = deposit_medium(d, comm, M);
    rebuild = 0;
}

double hybrid_spitzer_nu(double ne, double ni, double z, double te, double lambda0, double lnl_fixed) {
    constexpr double RE_SI = 2.8179403262e-15, LCBAR_SI = 3.8615926796e-13, MC2_EV = 510998.95;
    if (!(ne > 0) || !(ni > 0) || !(z > 0)) return 0;
    const double k0 = 2 * M_PI / lambda0, kre = k0 * RE_SI, th = std::max(te, 1e-12);
    double lnl = lnl_fixed;
    if (!(lnl > 0)) {                                  // NRL formulary, electron-ion (n_e in cm^-3, T_e in eV)
        const double ncc = ne * 1.1148542e21 / (lambda0 * 1e6 * lambda0 * 1e6), T = th * MC2_EV;
        lnl = T > 10 * z * z ? 24 - std::log(std::sqrt(ncc) / T) : 23 - std::log(std::sqrt(ncc) * z * std::pow(T, -1.5));
        lnl = std::max(lnl, 2.0);
    }
    const double nsp = std::sqrt(2 * M_PI) / (3 * M_PI) * z * ne * kre * lnl / std::pow(th, 1.5);
    // the cap v_e / r_a (code units: densities in k0^3 are n / (4 pi k0 r_e))
    const double nek = ne / (4 * M_PI * kre), nik = ni / (4 * M_PI * kre);
    const double vf = LCBAR_SI * k0 * std::cbrt(3 * M_PI * M_PI * nek), ve = std::sqrt(3 * th + vf * vf);
    const double ra = std::cbrt(3 / (4 * M_PI * nik));
    return std::min(nsp, ve / ra);
}

double Hybrid::deposit_medium(const Domain& d, Comm& comm, Medium& M) {
    double k0 = M.energy(d);
    const Host H = get(*this);
    const double iv = 1.0 / d.cell_volume(), nu = cfg.nu;
    std::vector<double> nup;                           // Spitzer: nu of each marker from its density, Z, T_e
    if (cfg.spitzer) {
        const std::vector<double> ns = marker_density(d, comm, H, sa);
        nup.resize(H.x.size());
        for (size_t p = 0; p < nup.size(); ++p) nup[p] = hybrid_spitzer_nu(H.zb[p] * ns[p], ns[p], H.zb[p], H.te[p], lambda0, cfg.coulomb_log);
    }
    double mx = 0;
    for (int c = 0; c < 3; ++c) {
        deposit(d, comm, H, c, M.wp2[c], [&](size_t p) { return H.zb[p] * H.w[p] * iv; });
        if (cfg.spitzer) deposit(d, comm, H, c, sb, [&](size_t p) { return nup[p] * H.zb[p] * H.w[p] * iv; });   // electron-weighted
        const FV W = M.wp2[c].view(), N = M.nu[c].view(), O = M.w02[c].view(), J = M.J[c].view(), S = sb.view();
        const bool sp = cfg.spitzer;
        for_owned(d, [=] HD(int i, int j, int k) {
            const double w = W(i, j, k) > 1e-300 ? W(i, j, k) : 0.0;
            W(i, j, k) = w;
            N(i, j, k) = w > 0 ? (sp ? S(i, j, k) / w : nu) : 0.0;
            O(i, j, k) = 0;
            if (w == 0.0) J(i, j, k) = 0;
        });
        const int nx = d.n[0], ny = d.n[1];
        mx = std::max(mx, par_max_abs(d.owned(), [=] HD(long q) { return W(int(q % nx), int((q / nx) % ny), int(q / (long(nx) * ny))); }));
    }
    double dk = k0 - M.energy(d);
    comm.allreduce_sum(&dk, 1);
    rebuild += dk;
    return mx;
}

void Hybrid::accumulate(const Domain& d, Comm& comm, Medium& M, Fields& F) {
    ++nacc;
    const double D = dt;
    const bool force = cfg.force;
    if (force) {
        // The force density rho_m E + u x B as on particles, kept where the medium lives: every u x B product at the position
        // of its current u_b (the field interpolated there, linear), and rho_m E = -(div P) E summed by parts as (P . grad) E,
        // P_b grad_b E at the position of P_b (E interpolated to the charge positions, differenced across the P node; the same
        // stencil as medium_add_rho_cart, so the sums agree exactly). Every impulse thus sits at a current position b with
        // wp2_b > 0, where the markers have deposited mass: none is lost at the edges of the medium. Fields centred in time,
        // (F^n + F^{n+1}) / 2 (the medium current u is that of the step). Positions (grid.hpp): Ex, Jx (i, j, k); Ey, Bz
        // (i, j+1/2, k); Ez, By (i, j, k+1/2); Bx (i, j+1/2, k+1/2); rho (i+1/2, j, k); Jy (i+1/2, j+1/2, k); Jz (i+1/2, j,
        // k+1/2). On a flat (2D) domain every k is the one plane (the z differences vanish).
        Field* cur[6] = {&F.ex, &F.ey, &F.ez, &F.bx, &F.by, &F.bz};
        Field* old[6] = {&ep[0], &ep[1], &ep[2], &bp[0], &bp[1], &bp[2]};
        if (!prev) {
            for (int a = 0; a < 3; ++a) { ep[a].resize(d); bp[a].resize(d); }
            for (Field& s : sc) s.resize(d);
            for (int a = 0; a < 6; ++a) old[a]->upload(cur[a]->host());
            prev = true;
        }
        for (int a = 0; a < 6; ++a) {                    // the time average into the old copies
            const FV C = cur[a]->view(), O = old[a]->view();
            for_owned(d, [=] HD(int i, int j, int k) { O(i, j, k) = 0.5 * (O(i, j, k) + C(i, j, k)); });
        }
        comm.exchange(d, {&ep[0], &ep[1], &ep[2], &bp[0], &bp[1], &bp[2], &M.u[0], &M.u[1], &M.u[2], &M.P[0], &M.P[1], &M.P[2]});
        const FV Ex = ep[0].view(), Ey = ep[1].view(), Ez = ep[2].view(), Bx = bp[0].view(), By = bp[1].view(), Bz = bp[2].view();
        const FV E0 = sc[0].view(), E1 = sc[1].view(), E2 = sc[2].view();   // E at the charge positions
        for_owned(d, [=] HD(int i, int j, int k) {
            E0(i, j, k) = 0.5 * (Ex(i, j, k) + Ex(i + 1, j, k));
            E1(i, j, k) = 0.25 * (Ey(i, j - 1, k) + Ey(i + 1, j - 1, k) + Ey(i, j, k) + Ey(i + 1, j, k));
            E2(i, j, k) = 0.25 * (Ez(i, j, k - 1) + Ez(i + 1, j, k - 1) + Ez(i, j, k) + Ez(i + 1, j, k));
        });
        comm.exchange(d, {&sc[0], &sc[1], &sc[2]});
        const double ix = 1.0 / d.h[0], iy = 1.0 / d.h[1], iz = 1.0 / d.h[2];
        const FV U0 = M.u[0].view(), U1 = M.u[1].view(), U2 = M.u[2].view(), P0 = M.P[0].view(), P1 = M.P[1].view(), P2 = M.P[2].view();
        const FV Fx0 = f[0].view(), Fx1 = f[1].view(), Fx2 = f[2].view();   // at Jx
        const FV Fy0 = f[3].view(), Fy1 = f[4].view(), Fy2 = f[5].view();   // at Jy
        const FV Fz0 = f[6].view(), Fz1 = f[7].view(), Fz2 = f[8].view();   // at Jz
        for_owned(d, [=] HD(int i, int j, int k) {
            {   // Jx (i, j, k): ux x (By, Bz); Px d_x E
                const double u = U0(i, j, k), p = P0(i, j, k) * ix;
                const double bz = 0.5 * (Bz(i, j - 1, k) + Bz(i, j, k)), by = 0.5 * (By(i, j, k - 1) + By(i, j, k));
                Fx0(i, j, k) += D * p * (E0(i, j, k) - E0(i - 1, j, k));
                Fx1(i, j, k) += D * (p * (E1(i, j, k) - E1(i - 1, j, k)) - u * bz);
                Fx2(i, j, k) += D * (p * (E2(i, j, k) - E2(i - 1, j, k)) + u * by);
            }
            {   // Jy (i+1/2, j+1/2, k): uy x (Bz, Bx); Py d_y E
                const double u = U1(i, j, k), p = P1(i, j, k) * iy;
                const double bz = 0.5 * (Bz(i, j, k) + Bz(i + 1, j, k));
                const double bx = 0.25 * (Bx(i, j, k - 1) + Bx(i + 1, j, k - 1) + Bx(i, j, k) + Bx(i + 1, j, k));
                Fy0(i, j, k) += D * (p * (E0(i, j + 1, k) - E0(i, j, k)) + u * bz);
                Fy1(i, j, k) += D * p * (E1(i, j + 1, k) - E1(i, j, k));
                Fy2(i, j, k) += D * (p * (E2(i, j + 1, k) - E2(i, j, k)) - u * bx);
            }
            {   // Jz (i+1/2, j, k+1/2): uz x (By, Bx); Pz d_z E
                const double u = U2(i, j, k), p = P2(i, j, k) * iz;
                const double by = 0.5 * (By(i, j, k) + By(i + 1, j, k));
                const double bx = 0.25 * (Bx(i, j - 1, k) + Bx(i + 1, j - 1, k) + Bx(i, j, k) + Bx(i + 1, j, k));
                Fz0(i, j, k) += D * (p * (E0(i, j, k + 1) - E0(i, j, k)) - u * by);
                Fz1(i, j, k) += D * (p * (E1(i, j, k + 1) - E1(i, j, k)) + u * bx);
                Fz2(i, j, k) += D * p * (E2(i, j, k + 1) - E2(i, j, k));
            }
        });
        for (int a = 0; a < 6; ++a) {                    // F^{n+1}: the previous step of the next call
            const FV C = cur[a]->view(), O = old[a]->view();
            for_owned(d, [=] HD(int i, int j, int k) { O(i, j, k) = C(i, j, k); });
        }
    }
    const FV U0 = M.u[0].view(), U1 = M.u[1].view(), U2 = M.u[2].view();
    const FV W0 = M.wp2[0].view(), W1 = M.wp2[1].view(), W2 = M.wp2[2].view();
    const FV N0 = M.nu[0].view(), N1 = M.nu[1].view(), N2 = M.nu[2].view();
    const FV Q0 = q[0].view(), Q1 = q[1].view(), Q2 = q[2].view();
    for_owned(d, [=] HD(int i, int j, int k) {
        const double ux = U0(i, j, k), uy = U1(i, j, k), uz = U2(i, j, k);
        if (W0(i, j, k) > 0) Q0(i, j, k) += D * N0(i, j, k) * ux * ux / W0(i, j, k);
        if (W1(i, j, k) > 0) Q1(i, j, k) += D * N1(i, j, k) * uy * uy / W1(i, j, k);
        if (W2(i, j, k) > 0) Q2(i, j, k) += D * N2(i, j, k) * uz * uz / W2(i, j, k);
    });
}

void hybrid_collide(const HybridBg& b, size_t n, double* ux, double* uy, double* uz, const double* w, const double* q, double m,
                    double dt, double coulomb_log, double lambda0, unsigned long long seed, double dP[2][3], double dE[2]) {
    constexpr double RE_SI = 2.8179403262e-15, LCBAR_SI = 3.8615926796e-13;   // as collisions.cpp
    const double k0 = 2 * M_PI / lambda0;
    CollParams P;
    P.kre = k0 * RE_SI; P.bq = 0.5 * LCBAR_SI * k0; P.lt = std::pow(3 * P.kre, -1.0 / 3.0); P.lnL = coulomb_log; P.angle = 0;
    // the Debye length of the background (as debye_lengths in collisions.cpp: a cold population screens completely; not below
    // the interatomic distance)
    double inv = 0;
    if (b.ne > 0) inv += b.te > 0 ? b.ne / b.te : 1e100;
    if (b.ni > 0) inv += b.ti > 0 ? b.zb * b.zb * b.ni / b.ti : 1e100;
    double d2 = 0;
    if (inv > 0) {
        d2 = 1 / inv;
        const double r = std::cbrt(std::max(b.ne, b.ni) / (3 * P.kre)), rmin2 = 1 / (r * r);
        if (d2 < rmin2) d2 = rmin2;
    }
    const double nn[2] = {b.ne, b.ni}, mm[2] = {1.0, b.M}, qq[2] = {-1.0, b.zb}, TT[2] = {b.te, b.ti};
    const double c1 = std::cbrt(b.npic), n1_23 = c1 * c1;
    const double v2 = b.v[0] * b.v[0] + b.v[1] * b.v[1] + b.v[2] * b.v[2], gb = 1 / std::sqrt(1 - v2);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> g(0.0, 1.0);
    std::uniform_real_distribution<double> un(0.0, 1.0);
    for (size_t p = 0; p < n; ++p)
        for (int s = 0; s < 2; ++s) {
            if (!(nn[s] > 0) || q[p] == 0) continue;
            double u1[3] = {ux[p], uy[p], uz[p]};
            const double th = std::sqrt(std::max(TT[s], 0.0) / mm[s]);
            double u2[3];
            for (int a = 0; a < 3; ++a) u2[a] = gb * b.v[a] + th * g(rng);
            const double c2 = std::cbrt(nn[s]), U1 = un(rng), U2 = un(rng);
            double lnL;
            const double g0 = std::sqrt(1 + u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]);
            const double sv = coll_pair(u1, u2, m, mm[s], q[p], qq[s], dt * nn[s], n1_23, c2 * c2, d2, P, U1, U2, true, false, lnL);
            if (sv == 0) continue;
            const double g1 = std::sqrt(1 + u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]), wm = w[p] * m;
            dP[s][0] -= wm * (u1[0] - ux[p]); dP[s][1] -= wm * (u1[1] - uy[p]); dP[s][2] -= wm * (u1[2] - uz[p]);
            dE[s] -= wm * (g1 - g0);
            ux[p] = u1[0]; uy[p] = u1[1]; uz[p] = u1[2];
        }
}

void Hybrid::advance(const Domain& d, Comm& comm, Medium& M, const std::vector<Species*>* pic, long step) {
    if (nacc == 0) return;
    const double Dh = nacc * dt, dV = d.cell_volume(), M_ = cfg.M;   // per marker: mass w (M + Z), electrons Z w
    Host H = get(*this);
    const size_t n = H.x.size();
    if (cfg.collisions && pic) {
        // Collisions of the PIC particles with the markers (operator split, before the medium force and the pressure): per
        // owned cell (nearest cell) the markers form a drifting Maxwellian background of ions and electrons (hybrid_collide);
        // the momentum dP and energy dE the particles lose go to the markers of the cell: the same velocity change dP / M_cell
        // for all, and the thermal part, dE minus the change of their kinetic energy, to T_e (collisions with the electrons)
        // and T_i (with the ions), the same temperature change for all markers of the cell. Exact conservation except where a
        // temperature would become negative (clamped; coll_deficit).
        const int nx = d.n[0], ny = d.n[1], nz = d.flat ? 1 : d.n[2];
        const size_t nc = size_t(nx) * ny * nz;
        auto cell = [&](double x, double y, double z) -> long {
            const int i = int(std::floor((x - d.lo(0)) / d.h[0])), j = int(std::floor((y - d.lo(1)) / d.h[1]));
            const int k = d.flat ? 0 : int(std::floor((z - d.lo(2)) / d.h[2]));
            if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) return -1;
            return long(i) + long(nx) * (j + long(ny) * k);
        };
        std::vector<double> sw(nc, 0.0), sz(nc, 0.0), szt(nc, 0.0), swt(nc, 0.0), sm(nc, 0.0), smv(3 * nc, 0.0);
        std::vector<long> mc(n);
        for (size_t p = 0; p < n; ++p) {
            const long c = cell(H.x[p], H.y[p], H.z[p]);
            mc[p] = c;
            if (c < 0) continue;
            const double w = H.w[p], ze = H.zb[p] * w, m = w * (M_ + H.zb[p]);
            sw[c] += w; sz[c] += ze; szt[c] += ze * H.te[p]; swt[c] += w * H.ti[p]; sm[c] += m;
            smv[3 * c] += m * H.vx[p]; smv[3 * c + 1] += m * H.vy[p]; smv[3 * c + 2] += m * H.vz[p];
        }
        std::vector<double> cP(6 * nc, 0.0), cE(2 * nc, 0.0);   // per cell: dP[2][3], dE[2]
        for (size_t is = 0; is < pic->size(); ++is) {
            Species& sp = *(*pic)[is];
            if (!(sp.m > 0) || sp.q == 0 || sp.size() == 0) continue;
            std::vector<double> X = sp.get(Species::X), Y = sp.get(Species::Y), Z_ = sp.get(Species::Z), W = sp.get(Species::W);
            std::vector<double> UX = sp.get(Species::UX), UY = sp.get(Species::UY), UZ = sp.get(Species::UZ);
            std::vector<int> zs;
            if (sp.zslot >= 0) zs = sp.get_as<int>(sp.zslot);
            const size_t np = W.size();
            std::vector<long> pc(np);                            // particles per cell (counting sort)
            std::vector<size_t> start(nc + 1, 0);
            for (size_t p = 0; p < np; ++p) {
                const long c = cell(X[p], Y[p], Z_[p]);
                pc[p] = c >= 0 && sw[size_t(c)] > 0 ? c : -1;
                if (pc[p] >= 0) ++start[size_t(pc[p]) + 1];
            }
            for (size_t c = 0; c < nc; ++c) start[c + 1] += start[c];
            std::vector<size_t> idx(start[nc]), fill(start.begin(), start.end() - 1);
            for (size_t p = 0; p < np; ++p) if (pc[p] >= 0) idx[fill[size_t(pc[p])]++] = p;
            bool changed = false;
            std::vector<double> ux, uy, uz, ww, qq;
            for (size_t c = 0; c < nc; ++c) {
                const size_t a = start[c], e = start[c + 1];
                if (e == a) continue;
                ux.resize(e - a); uy.resize(e - a); uz.resize(e - a); ww.resize(e - a); qq.resize(e - a);
                double npic = 0;
                for (size_t t = a; t < e; ++t) {
                    const size_t p = idx[t];
                    ux[t - a] = UX[p]; uy[t - a] = UY[p]; uz[t - a] = UZ[p]; ww[t - a] = W[p];
                    qq[t - a] = sp.q * (zs.empty() ? 1.0 : double(zs[p]));
                    npic += W[p];
                }
                HybridBg bg;
                bg.ni = sw[c] / dV; bg.ne = sz[c] / dV; bg.zb = sz[c] / sw[c]; bg.M = M_;
                bg.te = szt[c] / sz[c]; bg.ti = swt[c] / sw[c]; bg.npic = npic / dV;
                for (int k = 0; k < 3; ++k) bg.v[k] = smv[3 * c + k] / sm[c];
                const long gi = d.off[0] + long(c % nx), gj = d.off[1] + long((c / nx) % ny), gk = d.off[2] + long(c / (size_t(nx) * ny));
                const unsigned long long sd = mix64(seed ^ mix64(0x68796272ULL + is + 64ULL * (step + 1000003ULL * (gi + 1000003ULL * (gj + 1000003ULL * gk)))));
                double dP[2][3] = {{0, 0, 0}, {0, 0, 0}}, dE[2] = {0, 0};
                hybrid_collide(bg, e - a, ux.data(), uy.data(), uz.data(), ww.data(), qq.data(), sp.m, Dh, cfg.coulomb_log, lambda0, sd, dP, dE);
                for (int s = 0; s < 2; ++s) {
                    for (int k = 0; k < 3; ++k) cP[6 * c + 3 * s + k] += dP[s][k];
                    cE[2 * c + s] += dE[s];
                }
                for (size_t t = a; t < e; ++t) { const size_t p = idx[t]; UX[p] = ux[t - a]; UY[p] = uy[t - a]; UZ[p] = uz[t - a]; }
                changed = true;
            }
            if (changed) { sp.set(Species::UX, UX); sp.set(Species::UY, UY); sp.set(Species::UZ, UZ); }
        }
        // the markers of each cell take dP and dE
        std::vector<double> dvc(3 * nc, 0.0), dte(nc, 0.0), dti(nc, 0.0);
        double tot[4] = {0, 0, 0, 0};
        for (size_t c = 0; c < nc; ++c) {
            if (!(sm[c] > 0)) continue;
            double dp[3], vb[3], vdp[2] = {0, 0}, dp2 = 0;
            for (int k = 0; k < 3; ++k) {
                dp[k] = cP[6 * c + k] + cP[6 * c + 3 + k];
                vb[k] = smv[3 * c + k] / sm[c];
                dvc[3 * c + k] = dp[k] / sm[c];
                vdp[0] += vb[k] * cP[6 * c + k]; vdp[1] += vb[k] * cP[6 * c + 3 + k];
                dp2 += dp[k] * dp[k];
                tot[k] += dp[k];
            }
            // kinetic change of the cell's markers: vb . dP + dP^2 / (2 M); the rest of dE is heat
            const double qe = cE[2 * c] - vdp[0] - dp2 / (2 * sm[c]), qi = cE[2 * c + 1] - vdp[1];
            dte[c] = sz[c] > 0 ? qe / (1.5 * sz[c]) : 0.0;
            dti[c] = qi / (1.5 * sw[c]);
            tot[3] += cE[2 * c] + cE[2 * c + 1];
        }
        double def = 0;
        for (size_t p = 0; p < n; ++p) {
            const long c = mc[p];
            if (c < 0 || !(sm[size_t(c)] > 0)) continue;
            H.vx[p] += dvc[3 * c]; H.vy[p] += dvc[3 * c + 1]; H.vz[p] += dvc[3 * c + 2];
            H.te[p] += dte[size_t(c)]; H.ti[p] += dti[size_t(c)];
            if (H.te[p] < 0) { def -= 1.5 * H.zb[p] * H.w[p] * H.te[p]; H.te[p] = 0; }
            if (H.ti[p] < 0) { def -= 1.5 * H.w[p] * H.ti[p]; H.ti[p] = 0; }
        }
        double r[5] = {tot[0], tot[1], tot[2], tot[3], def};
        comm.allreduce_sum(r, 5);
        for (int k = 0; k < 3; ++k) coll_impulse[k] += r[k];
        coll_energy += r[3];
        coll_deficit += r[4];
    }
    std::vector<double> dv[3], dq(n, 0.0);
    for (int a = 0; a < 3; ++a) dv[a].assign(n, 0.0);
    double gi[6] = {0, 0, 0, 0, 0, 0}, *gl = gi + 3;
    auto gather = [&](int c, const Field& G, size_t p, const std::function<double(size_t, double)>& g) {
        const double r[3] = {H.x[p], H.y[p], H.z[p]};
        Nodes N;
        nodes(d, c, r, N);
        double s = 0;
        each(N, d.flat, [&](int i, int j, int k, double w) { s += w * g(G.idx(i, j, k), w); });
        return s;
    };
    for (int c = 0; c < 3; ++c) {
        // the impulse by mass, the heat by electrons (the shares of a node add up to 1 over all markers and ranks)
        deposit(d, comm, H, c, sa, [&](size_t p) { return H.w[p] * (M_ + H.zb[p]); });
        deposit(d, comm, H, c, sb, [&](size_t p) { return H.w[p] * H.zb[p]; });
        comm.exchange(d, {&f[3 * c], &f[3 * c + 1], &f[3 * c + 2], &q[c]});
        const std::vector<double> ms = sa.host(), es = sb.host(), qh = q[c].host();
        if (cfg.force)                                 // all three components held at the nodes of current c
            for (int a = 0; a < 3; ++a) {
                const std::vector<double> fh = f[3 * c + a].host();
                for (int k = 0; k < d.n[2]; ++k)           // bookkeeping: the grid impulse, the part at nodes without mass
                    for (int j = 0; j < d.n[1]; ++j)
                        for (int i = 0; i < d.n[0]; ++i) {
                            const size_t ix = sa.idx(i, j, k);
                            gi[a] += fh[ix] * dV;
                            if (!(ms[ix] > 0)) gl[a] += fh[ix] * dV;
                        }
                for (size_t p = 0; p < n; ++p)
                    dv[a][p] += gather(c, sa, p, [&](size_t ix, double) { return ms[ix] > 0 ? fh[ix] * dV / ms[ix] : 0.0; });
            }
        for (size_t p = 0; p < n; ++p)
            dq[p] += H.w[p] * H.zb[p] * gather(c, sb, p, [&](size_t ix, double) { return es[ix] > 0 ? qh[ix] * dV / es[ix] : 0.0; });
    }
    if (cfg.pressure) {
        // -grad p in the material-point (MPM) form on the Jx nodes with quadratic B-spline weights S_i (3 nodes per axis, the
        // gradient continuous: no cell-crossing noise): the nodal force f_i = sum_p w_p th_p grad S_i(x_p) (th = Z T_e + T_i:
        // w th = V p of the marker), the nodal mass m_i = sum_p w_p m S_i(x_p), and every marker takes the nodal acceleration
        // f_i / m_i with its weights S_i(x_p). sum_i grad S_i = 0: the momentum is exact, every force sits on a node where the
        // marker has mass, a lone marker feels no force of its own. Continuum: f_i / dV = -grad p.
        // (The first form, the central difference D p of the linear deposit shared by the mass at each node, pinned lone
        // markers to the cell centres (a self-force ~ (f - 1/2) th / dx) and dropped the impulse at nodes without mass: the
        // vacuum front of H1 stalled at -1.8 c0 instead of -3 c0. An SPH-type pair form (pairing) and MPM with linear weights
        // (cell crossing) fixed that but were noisy where the markers thin out.)
        const int na = d.flat ? 2 : 3;
        const size_t sz = sa.host().size();
        std::vector<double> mq(sz, 0.0), fa[3];
        for (int a = 0; a < na; ++a) fa[a].assign(sz, 0.0);
        std::vector<QNodes> qs_(n);
        for (size_t p = 0; p < n; ++p) {
            const double r[3] = {H.x[p], H.y[p], H.z[p]};
            qnodes(d, r, qs_[p]);
            const double m = H.w[p] * (M_ + H.zb[p]), wt = H.w[p] * (H.zb[p] * H.te[p] + H.ti[p]);
            qeach(d, sa, qs_[p], [&](size_t ix, double S, const double* G) {
                mq[ix] += m * S;
                for (int a = 0; a < na; ++a) fa[a][ix] += wt * G[a];
            });
        }
        sa.upload(mq);
        comm.add_guards(d, {&sa});
        comm.exchange(d, {&sa});
        const std::vector<double> ms = sa.host();
        std::vector<double> fh[3];
        for (int a = 0; a < na; ++a) {
            sc[3 + a].upload(fa[a]);
            comm.add_guards(d, {&sc[3 + a]});
            comm.exchange(d, {&sc[3 + a]});
            fh[a] = sc[3 + a].host();
        }
        for (size_t p = 0; p < n; ++p)
            qeach(d, sa, qs_[p], [&](size_t ix, double S, const double*) {
                if (ms[ix] > 0)
                    for (int a = 0; a < na; ++a) dv[a][p] += Dh * S * fh[a][ix] / ms[ix];
            });
    }
    double qs = 0;
    for (size_t p = 0; p < n; ++p) {
        H.vx[p] += dv[0][p]; H.vy[p] += dv[1][p]; H.vz[p] += dv[2][p];
        if (dq[p] != 0.0) H.te[p] += dq[p] / (1.5 * H.zb[p] * H.w[p]);
        qs += dq[p];
        H.x[p] += Dh * H.vx[p]; H.y[p] += Dh * H.vy[p];
        if (!d.flat) H.z[p] += Dh * H.vz[p];
    }
    comm.allreduce_sum(&qs, 1);
    heat += qs;
    comm.allreduce_sum(gi, 6);
    for (int a = 0; a < 3; ++a) { impulse[a] += gi[a]; lost[a] += gl[a]; }
    put(*this, H);
    migrate(mk, d, comm);
    const bool conv = cfg.return_density > 0 && pic && pic_e >= 0 && pic_i >= 0;
    if (cfg.gamma != 1.0 || conv) {                    // adiabatic: T ~ n^(gamma - 1), n the ion density at the marker
        Host G = get(*this);
        const std::vector<double> ns = marker_density(d, comm, G, sa);
        if (cfg.gamma != 1.0) {
            for (size_t p = 0; p < G.x.size(); ++p) {
                if (G.nl[p] > 0 && ns[p] > 0) {
                    const double fct = std::pow(ns[p] / G.nl[p], cfg.gamma - 1);
                    G.te[p] *= fct; G.ti[p] *= fct;
                }
                G.nl[p] = ns[p];
            }
            put(*this, G);
        }
        // markers below return_density become PIC particles (after the adiabatic update: their temperatures at the new density)
        if (conv) to_particles(d, comm, *(*pic)[size_t(pic_e)], *(*pic)[size_t(pic_i)], ns, cfg.return_density, step);
    }
    wp2max = deposit_medium(d, comm, M);
    for (int a = 0; a < 9; ++a) f[a].fill(0);
    for (int a = 0; a < 3; ++a) q[a].fill(0);
    nacc = 0;
    ++msteps;
}

void Hybrid::sums(double& kin, double& th, double p[3]) const {
    const Host H = get(*this);
    const double M_ = cfg.M;
    kin = th = 0;
    p[0] = p[1] = p[2] = 0;
    for (size_t i = 0; i < H.x.size(); ++i) {
        const double m = H.w[i] * (M_ + H.zb[i]);
        kin += 0.5 * m * (H.vx[i] * H.vx[i] + H.vy[i] * H.vy[i] + H.vz[i] * H.vz[i]);
        th += 1.5 * H.w[i] * (H.zb[i] * H.te[i] + H.ti[i]);
        p[0] += m * H.vx[i]; p[1] += m * H.vy[i]; p[2] += m * H.vz[i];
    }
}

std::vector<double> Hybrid::densities(const Domain& d, Comm& comm) {
    const Host H = get(*this);
    return marker_density(d, comm, H, sa);
}

size_t Hybrid::to_particles(const Domain& d, Comm& comm, Species& e, Species& ion, const std::vector<double>& ns, double thr, long step) {
    (void)d;
    if (ion.zslot < 0) throw std::runtime_error("hybrid.return_density: the ion species " + ion.name + " has no charge_state attribute");
    const Host H = get(*this);
    const size_t n = H.x.size();
    if (ns.size() != n) throw std::runtime_error("hybrid: densities do not match the markers");
    std::vector<double> he[Species::NC], hi[Species::NC];
    std::vector<int> zs, perm, gone;
    perm.reserve(n);
    double loc[4] = {0, 0, 0, 0};                     // count, ions, energy of the markers, energy error
    // a pair u = v +- s n of total weight 2 wp, mass m, whose energy is that of the marker part: wp m v^2 (the marker's
    // kinetic energy of this part, non-relativistic) + 3 wp T; s by bisection on m (gamma(v + s n) + gamma(v - s n) - 2)
    auto pair = [&](std::vector<double>* h, std::mt19937_64& g, size_t p, double wp, double m, double T) {
        std::uniform_real_distribution<double> U(0.0, 1.0);
        const double ct = 2 * U(g) - 1, ph = 2 * M_PI * U(g), st = std::sqrt(std::max(0.0, 1 - ct * ct));
        const double nv[3] = {st * std::cos(ph), st * std::sin(ph), ct};
        const double v[3] = {H.vx[p], H.vy[p], H.vz[p]}, v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        const double E = m * v2 + 3 * T;               // energy of the pair per wp (target)
        auto en = [&](double s) {
            double a = 1, b = 1;
            for (int k = 0; k < 3; ++k) { a += (v[k] + s * nv[k]) * (v[k] + s * nv[k]); b += (v[k] - s * nv[k]) * (v[k] - s * nv[k]); }
            return m * (std::sqrt(a) + std::sqrt(b) - 2);
        };
        double s = 0;
        if (en(0) < E) {
            double hi_ = std::sqrt(E / m) + 1e-300;
            while (en(hi_) < E) hi_ *= 2;
            double lo = 0;
            for (int it = 0; it < 200 && hi_ - lo > 1e-15 * hi_; ++it) {
                const double mid = 0.5 * (lo + hi_);
                (en(mid) < E ? lo : hi_) = mid;
            }
            s = 0.5 * (lo + hi_);
        }
        loc[3] += wp * (en(s) - E);
        for (int sg = -1; sg <= 1; sg += 2) {
            const double val[Species::NC] = {H.x[p], H.y[p], H.z[p], v[0] + sg * s * nv[0], v[1] + sg * s * nv[1], v[2] + sg * s * nv[2], wp};
            for (int r = 0; r < Species::NC; ++r) h[r].push_back(val[r]);
        }
    };
    for (size_t p = 0; p < n; ++p) {
        if (!(H.zb[p] * ns[p] < thr)) { perm.push_back(int(p)); continue; }
        gone.push_back(int(p));
        unsigned long long key = 0;                    // random numbers from the step and the marker position (any rank count)
        for (double x : {H.x[p], H.y[p], H.z[p]}) { unsigned long long b; std::memcpy(&b, &x, 8); key = mix64(key ^ b); }
        std::mt19937_64 g(mix64(seed ^ mix64(key ^ (0x9e3779b97f4a7c15ULL * (unsigned long long)(step + 1)))));
        const double w = H.w[p], z = H.zb[p];
        pair(he, g, p, 0.5 * z * w, e.m, H.te[p]);
        int z2[2];
        double f2[2];
        const int k2 = plasma_state_charges(z, zmax, false, z2, f2);
        for (int t = 0; t < k2; ++t) {
            pair(hi, g, p, 0.5 * f2[t] * w, ion.m, H.ti[p]);
            zs.push_back(z2[t]); zs.push_back(z2[t]);
        }
        const double v2 = H.vx[p] * H.vx[p] + H.vy[p] * H.vy[p] + H.vz[p] * H.vz[p];
        loc[0] += 1; loc[1] += w;
        loc[2] += 0.5 * w * (cfg.M + z) * v2 + 1.5 * w * (z * H.te[p] + H.ti[p]);
    }
    const size_t nc = gone.size();
    if (nc > 0) {
        perm.insert(perm.end(), gone.begin(), gone.end());
        mk.permute(perm);
        mk.resize(n - nc);
        e.append(he);
        const size_t first = ion.size();
        ion.append(hi);
        if (ion.zslot >= 0) {
            std::vector<int> Z = ion.get_as<int>(ion.zslot);
            for (size_t q = 0; q < zs.size(); ++q) Z[first + q] = zs[q];
            ion.set_as<int>(ion.zslot, Z);
        }
    }
    comm.allreduce_sum(loc, 4);
    conv_count += loc[0]; conv_weight += loc[1]; conv_energy += loc[2]; conv_error += loc[3];
    return nc;
}

namespace {
class HybridOp : public Operator {
public:
    const char* name() const override { return "hybrid"; }
    Stage stage() const override { return Stage::Migrate; }
    void apply(Simulation& s) override {
        Hybrid& H = *s.hybrid;
        H.accumulate(s.dom, s.comm, *s.medium, *s.fields);
        if (H.nacc >= H.cfg.every) {
            std::vector<Species*> pic;
            for (Species& sp : s.species) pic.push_back(&sp);
            H.advance(s.dom, s.comm, *s.medium, &pic, s.istep);
        }
        if (H.cfg.profile_every > 0 && (s.istep + 1) % H.cfg.profile_every == 0) hybrid_profile(s);
    }
};
}  // namespace

std::unique_ptr<Operator> make_hybrid_operator() { return std::make_unique<HybridOp>(); }

// dir/hybrid.txt: the markers' energies and momentum, the heat given to them, the medium energy booked at the rebuilds, and the
// total W_field + W_kin + K_medium + kinetic + thermal + (dissipated, not yet given as heat) + rebuild
void hybrid_diagnostics(Simulation& s, bool root, double wtot) {
    Hybrid& H = *s.hybrid;
    double v[6] = {0, 0, 0, 0, 0, double(H.mk.size())};
    H.sums(v[0], v[1], v + 2);
    s.comm.allreduce_sum(v, 6);
    const double K = s.medium_energy();               // collective
    if (!root) return;
    if (!s.hybrid_f) {
        bool fresh;
        s.hybrid_f = open_log(s.cfg.dir + "/hybrid.txt", s.restart_step, fresh);
        if (fresh)
            std::fprintf(s.hybrid_f, "# step  t  markers  kinetic  thermal  heat  rebuild  px  py  pz  "
                                     "W_field+W_kin+K_medium+kinetic+thermal+pending_heat+rebuild  marker_steps  collision_px  collision_py  collision_pz  collision_energy  collision_deficit  "
                                     "converted  converted_ions  converted_energy  conversion_error\n");
    }
    const double pend = s.medium->dissipated - H.heat;
    std::fprintf(s.hybrid_f, "%ld %.6e %.0f %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %ld %.12e %.12e %.12e %.12e %.12e %.0f %.12e %.12e %.12e\n", s.istep, s.t, v[5], v[0], v[1], H.heat,
                 H.rebuild, v[2], v[3], v[4], wtot + K + v[0] + v[1] + pend + H.rebuild, H.msteps, H.coll_impulse[0], H.coll_impulse[1],
                 H.coll_impulse[2], H.coll_energy, H.coll_deficit, H.conv_count, H.conv_weight, H.conv_energy, H.conv_error);
    std::fflush(s.hybrid_f);
}

// dir/hybrid_profile.txt: per global cell along x (all cells across summed) the markers' n_e = sum Z w / V, n_i = sum w / V
// (V the volume of the slab of one cell along x: dx times the box across), T_e (electron-weighted), T_i (ion-weighted) in eV,
// v_x (mass-weighted) in c; only cells with markers. One block "# step t" per call. A line of N_x values (5 sums) per call,
// reduced over the ranks: no field or particle array is gathered.
void hybrid_profile(Simulation& s) {
    Hybrid& H = *s.hybrid;
    const Domain& d = s.dom;
    const int nx = d.N[0];
    std::vector<double> a(size_t(5) * nx, 0.0);
    {
        const Host h = get(H);
        for (size_t p = 0; p < h.x.size(); ++p) {
            const int i = int(std::floor(h.x[p] / d.h[0]));
            if (i < 0 || i >= nx) continue;
            const double w = h.w[p], ze = h.zb[p] * w, m = w * (H.cfg.M + h.zb[p]);
            a[5 * size_t(i)] += w; a[5 * size_t(i) + 1] += ze; a[5 * size_t(i) + 2] += ze * h.te[p];
            a[5 * size_t(i) + 3] += w * h.ti[p]; a[5 * size_t(i) + 4] += m * h.vx[p];
        }
    }
    s.comm.allreduce_sum(a.data(), int(a.size()));
    if (s.comm.rank != 0) return;
    const bool fresh = !H.prof;
    if (!H.prof) H.prof = std::fopen((s.cfg.dir + "/hybrid_profile.txt").c_str(), "w");
    if (!H.prof) return;
    if (fresh) std::fprintf(H.prof, "# markers per cell along x: x_center [k0^-1]  n_e [n_c]  n_i [n_c]  T_e [eV]  T_i [eV]  v_x [c]\n");
    double V = d.h[0];
    for (int a2 = 1; a2 < (d.flat ? 2 : 3); ++a2) V *= d.L(a2);
    if (d.flat) V *= d.h[2];
    const double mc2 = 510998.95;
    std::fprintf(H.prof, "# step %ld t %.9e\n", s.istep, s.t);
    for (int i = 0; i < nx; ++i) {
        const double* b = &a[5 * size_t(i)];
        if (!(b[0] > 0)) continue;
        const double mass = b[0] * H.cfg.M + b[1];
        std::fprintf(H.prof, "%.9e %.9e %.9e %.9e %.9e %.9e\n", (i + 0.5) * d.h[0], b[1] / V, b[0] / V, b[2] / b[1] * mc2, b[3] / b[0] * mc2,
                     b[4] / mass);
    }
    std::fflush(H.prof);
}
