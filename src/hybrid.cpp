// Hybrid fluid markers (hybrid.hpp, docs/specs/hybrid.md, decision 132).
#include "hybrid.hpp"
#include "lee_more.hpp"
#include <algorithm>
#include <functional>
#include <random>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include "atomic.hpp"
#include "collision_kernels.hpp"
#include "collisions.hpp"
#include "comm.hpp"
#include "deck.hpp"
#include "fields.hpp"
#include "filter.hpp"
#include "fsutil.hpp"
#include "impact.hpp"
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
        if (d.has(b, "switch_atoms")) throw std::runtime_error("hybrid.switch_atoms: only with plasma_state");
        h.Z = d.num(b, "charge_state", Kind::None, 1.0);
        if (d.has(b, "density") == d.has(b, "ion_density")) throw std::runtime_error("hybrid: density (n_e) or ion_density (n_i), one of them");
        if (d.has(b, "density")) h.ne = d.num(b, "density", Kind::Density);
        else {                                       // n_i given: Z = 0 allowed (neutral markers that ionize)
            const double ni = d.num(b, "ion_density", Kind::Density);
            if (!(ni > 0)) throw std::runtime_error("hybrid.ion_density > 0");
            h.ni = ni;
            h.ne = h.Z * ni;
        }
    }
    const double u_me = 1822.888486209;              // atomic mass unit / m_e (CODATA 2018)
    if (d.has(b, "element") && d.has(b, "mass")) throw std::runtime_error("hybrid: element or mass (m_e), not both");
    if (d.has(b, "element")) {
        const Element* el = find_element(d.str(b, "element"));
        if (!el) throw std::runtime_error("hybrid.element: unknown element " + d.str(b, "element"));
        h.M = el->mass_u * u_me;
        h.element = el->symbol;
        if (h.Z > el->Z) throw std::runtime_error("hybrid.charge_state above the atomic number of " + el->symbol);
    } else {
        if (!d.has(b, "mass")) throw std::runtime_error("hybrid: give element or mass (m_e) of the ions (hydrogen: element = H)");
        h.M = d.num(b, "mass", Kind::None);            // decision 148: no silent proton
    }
    const double mec2 = 0.51099895000;               // MeV (Kind::Energy is in MeV)
    h.Te = d.num(b, "T_e", Kind::Energy, 0.0) / mec2;
    h.Ti = d.num(b, "T_i", Kind::Energy, 0.0) / mec2;
    if (d.has(b, "collision_frequency") && d.str(b, "collision_frequency") == "spitzer") h.spitzer = true;
    else if (d.has(b, "collision_frequency") && d.str(b, "collision_frequency") == "lee_more") h.spitzer = h.lee_more = true;
    else if (!d.has(b, "collision_frequency") && !h.pstate.empty()) h.spitzer = true;   // a hydro plasma: decision 148
    else {
        h.nu_given = d.has(b, "collision_frequency");
        h.nu = d.num(b, "collision_frequency", Kind::None, 0.0);
    }
    h.ei_exchange = d.flag(b, "ei_exchange", h.spitzer);
    h.conduction = d.flag(b, "heat_conduction", h.spitzer);
    if ((h.ei_exchange || h.conduction) && !h.spitzer && !(h.nu > 0))
        throw std::runtime_error("hybrid.ei_exchange, heat_conduction: need collision_frequency (spitzer, lee_more or a number > 0)");
    h.flux_limit = d.num(b, "heat_flux_limit", Kind::None, 0.1);
    if (h.flux_limit < 0) throw std::runtime_error("hybrid.heat_flux_limit >= 0 (0: no limit)");
    h.gamma = d.num(b, "gamma", Kind::None, 5.0 / 3.0);
    h.ppc[0] = int(d.integer(b, "ppc_x", 2));
    h.ppc[1] = int(d.integer(b, "ppc_y", 2));
    h.ppc[2] = flat ? 1 : int(d.integer(b, "ppc_z", 2));
    h.every = int(d.integer(b, "every", 10));
    h.force = d.flag(b, "force", true);
    h.pressure = d.flag(b, "pressure", true);
    // decision 148: on by default (the field pays the work of the medium force: energy conserved), off where it does not work yet
    const bool filtered = d.str("numerics", "mover", "explicit") == "implicit" && d.integer("numerics", "filter_passes", 0) > 0;
    const bool stiff = d.has("numerics", "medium_theta") && d.str("numerics", "medium_theta") != "0.5";
    h.motional = d.flag(b, "motional", !filtered && !stiff);
    h.motional_off = !d.has(b, "motional") && !h.motional;
    {
        const std::string f = d.str(b, "motional_form", "charge");
        if (f != "charge" && f != "dipole") throw std::runtime_error("hybrid.motional_form: charge or dipole");
        h.motional_form = f == "charge" ? 1 : 0;
    }
    {
        const std::string f = d.str(b, "motional_current", "markers");
        if (f != "markers" && f != "grid") throw std::runtime_error("hybrid.motional_current: markers or grid");
        h.carry = f == "markers";
        h.sweeps = int(d.integer(b, "motional_sweeps", 10));
        if (h.sweeps < 0) throw std::runtime_error("hybrid.motional_sweeps >= 0");
    }
    h.profile_every = d.integer(b, "profile_every", 0);
    h.collisions = d.flag(b, "collisions", true);
    h.coulomb_log = d.num(b, "coulomb_log", Kind::None, 0.0);
    if (h.coulomb_log < 0) throw std::runtime_error("hybrid.coulomb_log >= 0 (0: automatic)");
    {
        const std::string f = d.str(b, "coulomb_log_form", "perez");
        if (f != "perez" && f != "multifs") throw std::runtime_error("hybrid.coulomb_log_form: perez (default) or multifs");
        h.log_multifs = f == "multifs";
        if (h.log_multifs && h.coulomb_log > 0) throw std::runtime_error("hybrid.coulomb_log_form = multifs: is automatic, not with coulomb_log > 0");
    }
    if (d.has(b, "return_density") && h.pstate.empty()) throw std::runtime_error("hybrid.return_density: only with plasma_state");
    if (!h.pstate.empty()) {
        h.return_density = d.has(b, "return_density") ? d.num(b, "return_density", Kind::Density) : h.switch_density;
        if (h.return_density < 0) throw std::runtime_error("hybrid.return_density >= 0 (0: markers stay markers)");
        h.electron_return = d.flag(b, "electron_return", h.return_density > 0 && h.motional && h.motional_form == 1);
        if (h.electron_return && !(h.return_density > 0 && h.motional && h.motional_form == 1))
            throw std::runtime_error("hybrid.electron_return: needs return_density > 0 and motional with motional_form = charge");
        const std::string rf = d.str(b, "return_density_from", "all");
        if (rf != "markers" && rf != "all") throw std::runtime_error("hybrid.return_density_from: markers or all");
        h.return_all = rf == "all";
        h.switch_atoms = d.num(b, "switch_atoms", Kind::Density, 0.0);
        if (h.switch_atoms < 0) throw std::runtime_error("hybrid.switch_atoms >= 0 (0: the switch on n_e only)");
        h.return_atoms = d.has(b, "return_atoms") ? d.num(b, "return_atoms", Kind::Density) : h.switch_atoms;
        if (h.return_atoms < 0) throw std::runtime_error("hybrid.return_atoms >= 0");
    } else if (d.has(b, "electron_return")) throw std::runtime_error("hybrid.electron_return: only with plasma_state");
    else if (d.has(b, "return_atoms")) throw std::runtime_error("hybrid.return_atoms: only with plasma_state");
    h.ionization = d.flag(b, "ionization", false);
    if (h.ionization && h.element.empty()) throw std::runtime_error("hybrid.ionization: needs element (the ionization energies)");
    h.recombination = d.flag(b, "recombination", false);
    if (h.recombination && !h.ionization) throw std::runtime_error("hybrid.recombination: needs ionization = true");
    if (h.profile_every < 0) throw std::runtime_error("hybrid.profile_every >= 0");
    const bool z0 = h.ni > 0 && h.Z == 0;           // ion_density with charge_state = 0: neutral markers
    if (!(h.ne > 0 || z0) || !(h.Z > 0 || z0) || h.Z < 0 || !(h.M > 0) || h.Te < 0 || h.Ti < 0 || h.nu < 0 || !(h.gamma >= 1))
        throw std::runtime_error("hybrid: density > 0, charge_state > 0 (0 only with ion_density), mass > 0, T_e, T_i >= 0, "
                                 "collision_frequency >= 0, gamma >= 1");
    if (h.ppc[0] < 1 || h.ppc[1] < 1 || h.ppc[2] < 1 || h.every < 1) throw std::runtime_error("hybrid: ppc_x, ppc_y, ppc_z, every >= 1");
    if (d.has(b, "profile")) {
        std::string t = d.str(b, "profile");
        if (t.size() >= 2 && t.front() == '"' && t.back() == '"') t = t.substr(1, t.size() - 2);
        const UnitFn u = [k0](const std::string& n, double& f) { return unit_to_code(n, k0, f); };
        try { h.profile = Expr(t, {"x", "y", "z"}, u); }
        catch (const std::exception& ex) { throw std::runtime_error(std::string("hybrid.profile: ") + ex.what()); }
    }
    // decision 140: kind 0 from the block hybrid, one more per block hybrid_ions <name>; all kinds form one fluid
    {
        HybridKindConfig k;
        k.name = "hybrid"; k.pstate = h.pstate; k.element = h.element; k.ne = h.ne; k.ni = h.ni; k.profile = h.profile;
        k.Z = h.Z; k.M = h.M; k.Te = h.Te; k.Ti = h.Ti;
        h.kinds.push_back(k);
    }
    for (const std::string& bn : d.block_names()) {
        if (bn.rfind("hybrid_ions ", 0) != 0 || !d.flag(bn, "enabled", true)) continue;
        HybridKindConfig k;
        k.name = bn.substr(12);
        const std::string e = "hybrid_ions " + k.name + ".";
        for (const HybridKindConfig& o : h.kinds)
            if (o.name == k.name) throw std::runtime_error("hybrid_ions " + k.name + ": two blocks of that name");
        k.pstate = d.str(bn, "plasma_state", "");
        if (k.pstate.empty() != h.pstate.empty())
            throw std::runtime_error(e + "plasma_state: every kind of markers from the plasma state file, or none (as hybrid.plasma_state)");
        if (d.has(bn, "element") && d.has(bn, "mass")) throw std::runtime_error(e + "element or mass (m_e), not both");
        if (d.has(bn, "element")) {
            const Element* el = find_element(d.str(bn, "element"));
            if (!el) throw std::runtime_error(e + "element: unknown element " + d.str(bn, "element"));
            k.M = el->mass_u * u_me;
            k.element = el->symbol;
        } else {
            if (!d.has(bn, "mass")) throw std::runtime_error(e + "element or mass (m_e) of the ions: give one");
            k.M = d.num(bn, "mass", Kind::None);
        }
        if (!(k.M > 0)) throw std::runtime_error(e + "mass > 0");
        if (h.ionization && k.element.empty()) throw std::runtime_error(e + "element: needed with hybrid.ionization (the ionization energies)");
        if (!k.pstate.empty()) {
            if (k.element.empty()) throw std::runtime_error(e + "plasma_state: needs element");
            for (const char* key : {"density", "ion_density", "profile", "charge_state", "T_e", "T_i"})
                if (d.has(bn, key)) throw std::runtime_error(e + key + ": not with plasma_state (the file sets the plasma)");
            k.Z = 1;
        } else {
            k.Z = d.num(bn, "charge_state", Kind::None, 1.0);
            if (d.has(bn, "density") == d.has(bn, "ion_density")) throw std::runtime_error(e + "density (n_e) or ion_density (n_i), one of them");
            if (d.has(bn, "density")) k.ne = d.num(bn, "density", Kind::Density);
            else { k.ni = d.num(bn, "ion_density", Kind::Density); k.ne = k.Z * k.ni; }
            const bool z0 = k.ni > 0 && k.Z == 0;
            if (!(k.ne > 0 || z0) || !(k.Z > 0 || z0) || k.Z < 0)
                throw std::runtime_error(e + "density > 0, charge_state > 0 (0 only with ion_density)");
            if (!k.element.empty() && k.Z > find_element(k.element)->Z)
                throw std::runtime_error(e + "charge_state above the atomic number of " + k.element);
            k.Te = d.num(bn, "T_e", Kind::Energy, h.Te * mec2) / mec2;
            k.Ti = d.num(bn, "T_i", Kind::Energy, h.Ti * mec2) / mec2;
            if (k.Te < 0 || k.Ti < 0) throw std::runtime_error(e + "T_e, T_i >= 0");
            if (d.has(bn, "profile")) {
                std::string t = d.str(bn, "profile");
                if (t.size() >= 2 && t.front() == '"' && t.back() == '"') t = t.substr(1, t.size() - 2);
                const UnitFn u = [k0](const std::string& n, double& f) { return unit_to_code(n, k0, f); };
                try { k.profile = Expr(t, {"x", "y", "z"}, u); }
                catch (const std::exception& ex) { throw std::runtime_error(e + "profile: " + ex.what()); }
            } else k.profile = h.profile;   // default: the profile of the block hybrid
        }
        for (const HybridKindConfig& o : h.kinds)
            if (!k.pstate.empty() && o.pstate == k.pstate) throw std::runtime_error(e + "plasma_state = " + k.pstate + ": in two kinds");
        h.kinds.push_back(k);
    }
    h.equilibrate = d.flag(b, "equilibrate", true);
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
    static const double off[4][3] = {{0, 0, 0}, {0.5, 0.5, 0}, {0.5, 0, 0.5}, {0.5, 0, 0}};   // 3: the charge positions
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
    std::vector<int> kd;         // the kind of each marker (decision 140)
    std::vector<double> M;       // the mass per ion of each marker [m_e] (its kind's)
};
Host get(const Hybrid& H) {
    const Species& m = H.mk;
    Host h{m.get(Species::X), m.get(Species::Y), m.get(Species::Z), m.get(Species::UX), m.get(Species::UY), m.get(Species::UZ),
           m.get(Species::W), m.get(H.ste), m.get(H.sti), m.get(H.snl), m.get(H.szb), {}, {}};
    h.kd.assign(h.x.size(), 0);
    if (H.skd >= 0) {
        const std::vector<double> k = m.get(H.skd);
        for (size_t p = 0; p < k.size(); ++p) h.kd[p] = int(k[p]);
    }
    const double M0 = H.kinds.empty() ? H.cfg.M : H.kinds[0].M;
    h.M.assign(h.x.size(), M0);
    if (H.kinds.size() > 1) for (size_t p = 0; p < h.kd.size(); ++p) h.M[p] = H.kinds[size_t(h.kd[p])].M;
    return h;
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
// val (optional): deposit val[p] instead of w_p (decision 140: Z w for the electron density, w of one kind)
inline std::vector<double> marker_density(const Domain& d, Comm& comm, const Host& h, Field& F, const std::vector<double>* val = nullptr) {
    const double iv = 1.0 / d.cell_volume();
    std::vector<double> a(F.host().size(), 0.0), out(h.x.size(), 0.0);
    for (size_t p = 0; p < h.x.size(); ++p) {
        const double r[3] = {h.x[p], h.y[p], h.z[p]};
        QNodes q;
        qnodes(d, r, q);
        qeach(d, F, q, [&](size_t ix, double S, const double*) { a[ix] += (val ? (*val)[p] : h.w[p]) * iv * S; });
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
// the number density of the PIC species sp at each marker, sum_q w_q S_i(x_q) / dV gathered with S_i(x_p) (the quadratic
// weights of marker_density; F: scratch)
inline std::vector<double> species_density_at(const Domain& d, Comm& comm, const Host& h, const Species& sp, Field& F) {
    const double iv = 1.0 / d.cell_volume();
    std::vector<double> a(F.host().size(), 0.0), out(h.x.size(), 0.0);
    {
        const std::vector<double> X = sp.get(Species::X), Y = sp.get(Species::Y), Z = sp.get(Species::Z), W = sp.get(Species::W);
        for (size_t p = 0; p < X.size(); ++p) {
            const double r[3] = {X[p], Y[p], Z[p]};
            QNodes q;
            qnodes(d, r, q);
            qeach(d, F, q, [&](size_t ix, double S, const double*) { a[ix] += W[p] * iv * S; });
        }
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
// motional_current = markers (decision 138): before the move, the markers take the electron velocity of the Drude current.
// u_c of each marker is fitted afresh in every step, from u = 0, by motional_sweeps Jacobi sweeps u += S^T (J - D(u)) / wp^2, where
// D(u) = sum Z w S u / dV is the current the markers carry (S the linear weights of wp^2, so the mass matrix lumped is wp^2 dV;
// each sweep moves sum J dV exactly into sum D dV for the part it takes, and converges because the consistent mass over the
// lumped one has its eigenvalues in (0, 1]). What they cannot carry, jr = J - D(u), stays on the grid. deposit_medium then sets
// J = jr + D(u) at the new positions: J moves with the fluid and is exactly unchanged when the markers do not move. The
// remapping error shows in rebuild (H7b, beta = +-0.02: 1.3e-3 / 5.4e-4 W0 with 10 sweeps). Starting from u = 0 keeps u in the
// range of S^T: a u kept from the last step accumulated the parts the grid does not see (opposite u of markers sharing a
// cell), each move turned some of them into current, and the field grew exponentially (H7d: x3 per 1200 steps at 30 n_c).
void carry_prepare(Hybrid& Y, const Domain& d, Comm& comm, Medium& M, const Host& H) {
    const double iv = 1.0 / d.cell_volume();
    const size_t n = H.x.size();
    for (int c = 0; c < 3; ++c) {
        std::vector<double> u(n, 0.0);
        for (int it = 0; it <= Y.cfg.sweeps; ++it) {
            deposit(d, comm, H, c, Y.sa, [&](size_t p) { return H.zb[p] * H.w[p] * iv * u[p]; });
            const FV J = M.J[c].view(), D = Y.sa.view(), W = M.wp2[c].view(), R = Y.sb.view(), Q = Y.jr[c].view();
            if (it == Y.cfg.sweeps) {                  // the remainder that stays on the grid
                for_owned(d, [=] HD(int i, int j, int k) { Q(i, j, k) = J(i, j, k) - D(i, j, k); });
                break;
            }
            for_owned(d, [=] HD(int i, int j, int k) { const double w = W(i, j, k); R(i, j, k) = w > 0 ? (J(i, j, k) - D(i, j, k)) / w : 0.0; });
            comm.exchange(d, {&Y.sb});
            const std::vector<double> r = Y.sb.host();
            for (size_t p = 0; p < n; ++p) {
                const double x[3] = {H.x[p], H.y[p], H.z[p]};
                Nodes N;
                nodes(d, c, x, N);
                double s = 0;
                each(N, d.flat, [&](int i, int j, int k, double w) { s += w * r[Y.sb.idx(i, j, k)]; });
                u[p] += s;
            }
        }
        Y.mk.set(Y.sje[c], u);
    }
    Y.jpend = true;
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
    {                                                 // kind 0 is always the fields of cfg (tests may change them after hybrid_block)
        if (cfg.kinds.empty()) cfg.kinds.emplace_back();
        HybridKindConfig& k = cfg.kinds[0];
        k.name = "hybrid"; k.pstate = cfg.pstate; k.element = cfg.element; k.ne = cfg.ne; k.ni = cfg.ni; k.profile = cfg.profile;
        k.Z = cfg.Z; k.M = cfg.M; k.Te = cfg.Te; k.Ti = cfg.Ti;
    }
    kinds.assign(cfg.kinds.size(), HybridKind());
    for (size_t t = 0; t < kinds.size(); ++t) {
        HybridKind& K = kinds[t];
        K.M = cfg.kinds[t].M;
        K.element = cfg.kinds[t].element;
        if (const Element* el = K.element.empty() ? nullptr : find_element(K.element)) K.zmax = el->Z;
        if (!cfg.ionization) continue;                // the rate and impact tables of the element (I_k from the NIST table)
        const Element* el = find_element(K.element);
        if (!el || !impact_element_ok(el->Z)) throw std::runtime_error("hybrid.ionization: element " + K.element + " not in the tables");
        if (!(lambda0 > 0)) throw std::runtime_error("hybrid.ionization: lambda0 not set");
        const double kre = 2 * M_PI / lambda0 * 2.8179403262e-15;
        hybrid_rate_table(el->Z, el->ip_eV, kre, K.rate_tab);
        impact_tables(el->Z, el->ip_eV, kre, K.imp_cs, K.imp_te, K.imp_le);
        K.ip.assign(size_t(el->Z), 0.0);
        K.ipc.assign(size_t(el->Z) + 1, 0.0);
        for (int k = 0; k < el->Z; ++k) { K.ip[size_t(k)] = el->ip_eV[size_t(k)] / 510998.95; K.ipc[size_t(k) + 1] = K.ipc[size_t(k)] + K.ip[size_t(k)]; }
    }
    if (cfg.ionization) {                             // kind 0 also in the members of decision 139 (tests read them)
        zmax = kinds[0].zmax; rate_tab = kinds[0].rate_tab; imp_cs = kinds[0].imp_cs; imp_te = kinds[0].imp_te;
        imp_le = kinds[0].imp_le; ip = kinds[0].ip; ipc = kinds[0].ipc;
    }
    if (kinds.size() > 1) skd = mk.require("kd", Attr::F64, 0);
    ste = mk.require("te", Attr::F64, cfg.Te);
    sti = mk.require("ti", Attr::F64, cfg.Ti);
    snl = mk.require("nl", Attr::F64, 0);
    szb = mk.require("zb", Attr::F64, cfg.Z);
    if (cfg.recombination) {
        szf = mk.require("zf", Attr::F64, cfg.Z);
        const double nc = 8.8541878128e-12 * 9.1093837015e-31 * std::pow(2 * M_PI * 299792458.0 / lambda0, 2) / std::pow(1.602176634e-19, 2);
        kdeg = nc * std::pow(2.42631023867e-12, 3) / std::pow(2 * M_PI, 1.5);   // n_e Lambda^3 = n_e [n_c] kdeg T^-3/2
    }
    if (cfg.motional && cfg.carry)
        for (int c = 0; c < 3; ++c) { sje[c] = mk.require("je" + std::to_string(c), Attr::F64, 0); jr[c].resize(d); }
    for (int a = 0; a < 9; ++a) { f[a].resize(d); f[a].fill(0); }
    for (int a = 0; a < 3; ++a) { q[a].resize(d); q[a].fill(0); }
    rm.resize(d); sa.resize(d); sb.resize(d);
    for (Field& s : sc) s.resize(d);
    const int px = cfg.ppc[0], py = cfg.ppc[1], pz = d.flat ? 1 : cfg.ppc[2];
    const double vol = d.cell_volume() / (px * py * pz);
    std::vector<double> h[Species::NC], te, ti, zb, kd;
    for (size_t kind = 0; kind < cfg.kinds.size(); ++kind) {
    const HybridKindConfig& KC = cfg.kinds[kind];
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
                            s.kind = int(kind);
                            if (sample) {                  // the plasma state file: n_i, Z, T_e, T_i, v at the point
                                const double p[3] = {x, y, z};
                                if (!sample(p, s) || !(s.ni > 0)) continue;
                                // Z = 0 only through switch_atoms (n_e = Z n_i >= switch_density > 0 implies Z > 0); with several
                                // kinds the switch is on the sum over the kinds, so one kind may be neutral at the point
                                if (!(s.z > 0) && !(cfg.switch_atoms > 0) && cfg.kinds.size() == 1)
                                    throw std::runtime_error("hybrid.plasma_state: a marker point with charge state 0 above the switch");
                            } else {
                                const double fp = KC.profile.empty() ? 1.0 : KC.profile({x, y, z});
                                if (!(fp > 0)) continue;
                                s.ni = (KC.ni > 0 ? KC.ni : KC.ne / KC.Z) * fp; s.z = KC.Z; s.te = KC.Te; s.ti = KC.Ti;
                            }
                            const double v[Species::NC] = {x, y, z, s.v[0], s.v[1], d.flat ? 0.0 : s.v[2], s.ni * vol};
                            for (int r = 0; r < Species::NC; ++r) h[r].push_back(v[r]);
                            te.push_back(s.te); ti.push_back(s.ti); zb.push_back(s.z); kd.push_back(double(kind));
                        }
    }
    mk.append(h);
    if (skd >= 0) mk.set(skd, kd);
    Host H = get(*this);                              // the density at each marker: the reference of the adiabatic law
    H.te = te; H.ti = ti; H.zb = zb;
    H.nl = marker_density(d, comm, H, sa);
    put(*this, H);
    if (szf >= 0) mk.set(szf, H.zb);                  // the floor of recombination: Z at load
    mk.require("id", Attr::I64, 0);                   // random numbers of the conversion (to_particles)
    assign_ids(mk, 0x6d6b);
    wp2max = deposit_medium(d, comm, M);
    rebuild = 0;
}

double hybrid_coulomb_log(double ne, double ni, double z, double te, double ti, double lambda0, double z2n) {
    const double k0 = 2 * M_PI / lambda0, kre = k0 * 2.8179403262e-15, lc = 3.8615926796e-13 * k0, th = std::max(te, 1e-12);
    const double ild2 = ne / th + (z2n > 0 ? z2n : z * z * ni) / std::max(ti, 1e-12);            // omega_p^2 = n: lengths in 1 / k0
    const double r = std::cbrt(3 * kre / std::max(ne, ni)), b = std::max(z * kre / (3 * th), lc / (2 * std::sqrt(3 * th)));
    return std::max(2.0, 0.5 * std::log(1 + std::max(1 / ild2, r * r) / (b * b)));
}
double hybrid_spitzer_nu(double ne, double ni, double z, double te, double ti, double lambda0, double lnl_fixed, bool cap, double z2n) {
    constexpr double RE_SI = 2.8179403262e-15, LCBAR_SI = 3.8615926796e-13;
    if (!(ne > 0) || !(ni > 0) || !(z > 0)) return 0;
    const double k0 = 2 * M_PI / lambda0, kre = k0 * RE_SI, th = std::max(te, 1e-12);
    const double lnl = lnl_fixed > 0 ? lnl_fixed : hybrid_coulomb_log(ne, ni, z, te, ti, lambda0, z2n);
    const double nsp = std::sqrt(2 * M_PI) / (3 * M_PI) * z * ne * kre * lnl / std::pow(th, 1.5);
    if (!cap) return nsp;
    // the cap v_e / r_a (code units: densities in k0^3 are n / (4 pi k0 r_e))
    const double nek = ne / (4 * M_PI * kre), nik = ni / (4 * M_PI * kre);
    const double vf = LCBAR_SI * k0 * std::cbrt(3 * M_PI * M_PI * nek), ve = std::sqrt(3 * th + vf * vf);
    const double ra = std::cbrt(3 / (4 * M_PI * nik));
    return std::min(nsp, ve / ra);
}

// <sigma_k v> over the Maxwell-Juettner distribution f(gamma) ~ gamma p exp(-eps / theta) d eps (eps = gamma - 1 the kinetic
// energy, p = sqrt(gamma^2 - 1)): numerator from the threshold I_k, eps = theta (x_k + s^2), denominator eps = theta s^2
// (the substitution removes the square-root behaviour at both lower ends); trapezoid in s on [0, 9] (exp(-81) beyond).
void hybrid_rate_table(int Z, const std::vector<double>& ip_eV, double kre, std::vector<double>& S) {
    S.assign(size_t(Z) * (HYB_NT + 1), 0.0);          // R_k(T) = <sigma_k v> exp(I_k / T) (smooth in T), then I_k at Z * HYB_NT + k
    for (int k = 0; k < Z; ++k) S[size_t(Z) * HYB_NT + size_t(k)] = ip_eV[size_t(k)] / 510998.95;
    constexpr int NS = 400;
    constexpr double SM = 9.0, hs = SM / NS;
    for (int i = 0; i < HYB_NT; ++i) {
        const double th = HYB_T0 * std::exp(i / HYB_TA);
        double den = 0;
        for (int j = 1; j <= NS; ++j) {
            const double s = j * hs, e = th * s * s, g = 1 + e, p = std::sqrt(e * (e + 2));
            den += (j == NS ? 0.5 : 1.0) * 2 * s * g * p * std::exp(-s * s);
        }
        for (int k = 0; k < Z; ++k) {
            const double ik = ip_eV[size_t(k)] / 510998.95, xk = ik / th;
            double num = 0;
            for (int j = 1; j <= NS; ++j) {
                const double s = j * hs, e = th * (xk + s * s), g = 1 + e, p = std::sqrt(e * (e + 2));
                num += (j == NS ? 0.5 : 1.0) * 2 * s * impact_cross_section(Z, ip_eV, kre, k, e) * (p / g) * g * p * std::exp(-s * s);
            }
            S[size_t(k) * HYB_NT + size_t(i)] = num / den;
        }
    }
}

double hybrid_rate_tilde(const std::vector<double>& S, int k, int zmax, double te) {
    if (k < 0 || k >= zmax || !(te > 0)) return 0;
    const double x = HYB_TA * std::log(te / HYB_T0);
    const double* R = S.data() + size_t(k) * HYB_NT;
    if (x <= 0) return R[0];
    if (x >= HYB_NT - 1) return R[HYB_NT - 1];
    const int i = int(x);
    const double f = x - i, a = R[i], b = R[i + 1];
    if (a > 0 && b > 0) return a * std::pow(b / a, f);
    return a + f * (b - a);
}

double hybrid_rate(const std::vector<double>& S, int k, int zmax, double te) {
    if (k < 0 || k >= zmax || !(te > 0)) return 0;
    const double x = HYB_TA * std::log(te / HYB_T0);
    const double* R = S.data() + size_t(k) * HYB_NT;
    const size_t Z = S.size() / (HYB_NT + 1);
    const double e = std::exp(-S[Z * HYB_NT + size_t(k)] / te);   // exp(-I_k / T) exactly; R_k = <sigma v> exp(I_k / T) is smooth
    if (x <= 0) return 0;                              // below 0.05 eV
    if (x >= HYB_NT - 1) return R[HYB_NT - 1] * e;
    const int i = int(x);
    const double f = x - i, a = R[i], b = R[i + 1];
    if (a > 0 && b > 0) return a * std::pow(b / a, f) * e;   // log-linear in T
    return (a + f * (b - a)) * e;
}

double hybrid_ion_cum(const std::vector<double>& ipc, const std::vector<double>& ip, double z) {
    const int zm = int(ip.size());
    if (!(z > 0)) return 0;
    if (z >= zm) return ipc[size_t(zm)];
    const int fl = int(std::floor(z));
    return ipc[size_t(fl)] + (z - fl) * ip[size_t(fl)];
}

double hybrid_thermal_ionize(const std::vector<double>& S, const std::vector<double>& ip, const std::vector<double>& ipc, int zmax,
                             double ni, double& z, double& te, double dt, double kdeg, double zfloor) {
    const double c0 = hybrid_ion_cum(ipc, ip, z);
    const double zf = std::max(zfloor, HYB_ZREC);       // recombination stops at the floor (and never below HYB_ZREC)
    // dz / dt at (z, T_e): the mix of floor(z) and floor(z) + 1 (the convention of the loader and of the return to particles);
    // ionization of both states minus the three-body recombination of both (state k + 1 -> k at n_e^2 S~_k Lambda^3 / 2)
    const size_t Zt = S.size() / (HYB_NT + 1);
    // S~_k(T) = <sigma_k v> exp(I_k / T) at the table coordinate x (log-linear in T, as hybrid_rate; one log per evaluation)
    auto tab = [&](int k, double x) {
        if (k < 0 || k >= zmax) return 0.0;
        const double* R = S.data() + size_t(k) * HYB_NT;
        if (x <= 0) return R[0];
        if (x >= HYB_NT - 1) return R[HYB_NT - 1];
        const int i = int(x);
        const double f = x - i, a = R[i], b = R[i + 1];
        return a > 0 && b > 0 ? a * std::pow(b / a, f) : a + f * (b - a);
    };
    auto ion = [&](int k, double x, double tt) {        // = hybrid_rate (0 below the table)
        if (k < 0 || k >= zmax || x <= 0) return 0.0;
        return tab(k, x) * std::exp(-S[Zt * HYB_NT + size_t(k)] / tt);
    };
    auto rate = [&](double zz, double tt) {
        if (!(zz > 0) || !(tt > 0)) return 0.0;
        const int fl = int(std::floor(zz));
        const double f = zz - fl, ne = zz * ni, x = HYB_TA * std::log(tt / HYB_T0);
        double r = zz < zmax ? ne * ((1 - f) * ion(fl, x, tt) + f * ion(fl + 1, x, tt)) : 0.0;
        if (kdeg > 0 && zz > zf) {
            const double g = 0.5 * ne * ne * kdeg / (tt * std::sqrt(tt));
            r -= g * (f * tab(fl, x) + (1 - f) * tab(fl - 1, x));
        }
        return r;
    };
    // T_e after reaching z1 from (z, te): 3/2 z1 T1 = 3/2 z te - (C(z1) - C(z))
    auto temp = [&](double z0, double t0, double z1) {
        return (1.5 * z0 * t0 - (hybrid_ion_cum(ipc, ip, z1) - hybrid_ion_cum(ipc, ip, z0))) / (1.5 * z1);
    };
    // the equilibrium between z and z1 on the energy curve from (z, te): rate = 0 (bisection; the rates change sign there)
    // (regula falsi, Illinois, kept inside the bracket; bisection where the rate is not usable; to 1e-13 in z)
    auto settle = [&](double z1) {
        double lo = z, hi = z1, flo = rate(z, te);
        const double s0 = flo > 0 ? 1.0 : -1.0;
        const double th = temp(z, te, z1);
        double fhi = th > 0 ? rate(z1, th) : -s0;
        int side = 0;
        for (int b = 0; b < 200 && std::abs(hi - lo) > 1e-13 * std::max(1.0, std::abs(z)); ++b) {
            double m = (s0 * fhi < 0 && s0 * flo > 0 && flo != fhi) ? (lo * fhi - hi * flo) / (fhi - flo) : 0.5 * (lo + hi);
            if (!((m - lo) * (m - hi) < 0) || b % 8 == 7) m = 0.5 * (lo + hi);   // safeguard: a bisection now and then
            const double tm = temp(z, te, m), fm = tm > 0 ? rate(m, tm) : -s0;
            if (s0 * fm > 0) { lo = m; flo = fm; if (side == -1) fhi *= 0.5; side = -1; }
            else { hi = m; fhi = fm; if (side == 1) flo *= 0.5; side = 1; }
        }
        return lo;
    };
    double t = 0;
    for (int it = 0; it < 1000000 && t < dt; ++it) {
        const double r0 = rate(z, te);
        if (r0 == 0 || !(r0 == r0)) break;
        if (r0 < 0 && z <= zf) break;
        if (kdeg > 0 && r0 > 0 && z <= zf * (1 + 1e-12)) {   // at the floor: ionization only if it beats the recombination just above
            const double ze = zf * (1 + 1e-9) + 1e-12, tz = temp(z, te, ze);
            if (!(tz > 0) || !(rate(ze, tz) > 0)) break;
        }
        const int fl = int(std::floor(z));
        const double cost = ip[size_t(std::max(0, std::min(r0 > 0 ? fl : fl - 1, zmax - 1)))] + 1.5 * te;   // energy per electron
        const double dzmax = std::min(0.02, 0.02 * 1.5 * z * te / cost);
        double h = std::min(dt - t, dzmax / std::abs(r0));
        double zm = std::min(z + 0.5 * h * r0, double(zmax));
        if (r0 < 0) zm = std::max(zm, zf);
        const double tm = temp(z, te, zm);
        const double rm = tm > 0 ? rate(zm, tm) : 0.0;
        if (rm * r0 <= 0) {                            // the equilibrium (or the floor) is within the step: go there and stay
            const double z1 = settle(zm);
            const double t1 = temp(z, te, z1);
            if (t1 >= 0) { z = z1; te = t1; }
            break;
        }
        h = std::min(h, dzmax / std::abs(rm));
        double z1 = std::min(z + h * rm, double(zmax));
        if (rm < 0) z1 = std::max(z1, zf);
        double t1 = temp(z, te, z1);
        if (t1 < 0) {                                  // not reachable with the sub-step limit; keep T_e >= 0
            double lo = z, hi = z1;
            for (int b = 0; b < 100; ++b) { const double m = 0.5 * (lo + hi); (temp(z, te, m) >= 0 ? lo : hi) = m; }
            z1 = lo; t1 = std::max(0.0, temp(z, te, z1));
        }
        z = z1; te = t1; t += h;
    }
    return hybrid_ion_cum(ipc, ip, z) - c0;
}

// the electron-ion logarithm handed to the rates: fixed, MULTI-fs (from n_e, T_e, Z), or 0 = automatic
static double ei_log(const HybridConfig& c, double lambda0, double ne, double z, double te) {
    if (!c.log_multifs) return c.coulomb_log;
    const double k0 = 2 * M_PI / lambda0;
    return coll_log_multifs(ne, te, z, k0 * 2.8179403262e-15, k0 * 3.8615926796e-13);
}

// sum Z^2 n_i over the kinds at every marker, for the ion screening in the automatic lnL of spitzer (empty: one kind, or not needed)
static std::vector<double> marker_z2n(const Domain& d, Comm& comm, const Host& H, Field& F, const HybridConfig& c, size_t nkinds) {
    if (nkinds < 2 || !c.spitzer || c.lee_more || c.coulomb_log > 0 || c.log_multifs) return {};
    std::vector<double> v(H.x.size());
    for (size_t p = 0; p < v.size(); ++p) v[p] = H.zb[p] * H.zb[p] * H.w[p];
    return marker_density(d, comm, H, F, &v);
}

namespace {
// n_i and n_e at the markers (n_e: the electrons of all kinds)
void marker_ne_ni(const Domain& d, Comm& comm, const Host& H, Field& F, size_t nkinds, std::vector<double>& ne, std::vector<double>& ni) {
    ni = marker_density(d, comm, H, F);
    ne.resize(ni.size());
    if (nkinds > 1) {
        for (size_t p = 0; p < ne.size(); ++p) ne[p] = H.zb[p] * H.w[p];
        const std::vector<double> zw = ne;
        ne = marker_density(d, comm, H, F, &zw);
    } else
        for (size_t p = 0; p < ne.size(); ++p) ne[p] = H.zb[p] * ni[p];
}
double t_over_tf(double ne, double te, double lambda0) {   // T_e / T_F
    const double k0 = 2 * M_PI / lambda0, kre = k0 * 2.8179403262e-15;
    const double vf = 3.8615926796e-13 * k0 * std::cbrt(3 * M_PI * M_PI * ne / (4 * M_PI * kre));
    return te / (0.5 * vf * vf);
}
// 1 / tau_e, the momentum collision rate of the electrons with the ions of this marker: Braginskii's (capped as the medium's nu);
// lee_more: with the degeneracy, without the factor A^alpha g_ee that the medium's nu contains; a given number: that number
double marker_rate(const HybridConfig& c, double lambda0, double ne, double ni, double z, double te, double ti, double z2n) {
    if (!c.spitzer) return c.nu;
    if (!c.lee_more) return hybrid_spitzer_nu(ne, ni, z, te, ti, lambda0, ei_log(c, lambda0, ne, z, te), true, z2n);
    return hybrid_lee_more_nu(ne, ni, z, te, ti, lambda0, ei_log(c, lambda0, ne, z, te)) * lee_more_sigma_factor(t_over_tf(ne, te, lambda0), z);
}
// the matrix of the heat solve: heat capacities c, conductances g of the faces to the next node along x, y, z
struct HeatOp {
    FV c, gx, gy, gz;
    bool d3;
    int nx, ny;
    HD double diag(int i, int j, int k) const {
        double s = c(i, j, k) + gx(i, j, k) + gx(i - 1, j, k) + gy(i, j, k) + gy(i, j - 1, k);
        if (d3) s += gz(i, j, k) + gz(i, j, k - 1);
        return s > 0 ? s : 1.0;
    }
};
// out = sum over the faces of g (u_neighbour - u): the heat a node gains
void heat_gain(const Domain& d, const HeatOp o, const FV u, const FV out) {
    for_owned(d, [=] HD(int i, int j, int k) {
        const double u0 = u(i, j, k);
        double s = o.gx(i, j, k) * (u(i + 1, j, k) - u0) - o.gx(i - 1, j, k) * (u0 - u(i - 1, j, k)) +
                   o.gy(i, j, k) * (u(i, j + 1, k) - u0) - o.gy(i, j - 1, k) * (u0 - u(i, j - 1, k));
        if (o.d3) s += o.gz(i, j, k) * (u(i, j, k + 1) - u0) - o.gz(i, j, k - 1) * (u0 - u(i, j, k - 1));
        out(i, j, k) = s;
    });
}
// sum a b (/ diagonal) over all ranks
double heat_dot(const Domain& d, Comm& comm, const HeatOp o, const FV a, const FV b, bool jac) {
    double s = par_sum(d.owned(), [=] HD(long q) {
        const int i = int(q % o.nx), j = int((q / o.nx) % o.ny), k = int(q / (long(o.nx) * o.ny));
        return a(i, j, k) * b(i, j, k) / (jac ? o.diag(i, j, k) : 1.0);
    });
    comm.allreduce_sum(&s, 1);
    return s;
}
}  // namespace

// Electron-ion heat exchange inside every marker: 3/2 Z d T_e = -3/2 d T_i, d T_i / dt = 2 (m_e / M) Z (T_e - T_i) / tau_e. For a
// fixed tau_e exact (T_e - T_i decays with 2 (1 + Z) / (M tau_e)); tau_e at the middle of the step. In a mixture tau_e of the
// marker's own kind is ~ Z_p n_e (n_e of all kinds), so each kind gains at its rate Z_k^2 n_e / M_k.
// The cap of the rate (mean free path >= r_a) acts on every electron, as in the binary collisions of the particles, not on the
// thermal average as in the medium's nu and the conduction: slow electrons carry most of the exchange (decision 155).
void Hybrid::exchange_heat(const Domain& d, Comm& comm, double dtm) {
    Host H = get(*this);
    std::vector<double> ne, ni;
    marker_ne_ni(d, comm, H, sa, kinds.size(), ne, ni);
    const std::vector<double> z2 = marker_z2n(d, comm, H, sa, cfg, kinds.size());
    std::vector<double> nk = ni;                       // the ions of the marker's own kind
    if (kinds.size() > 1) {
        std::vector<double> v(nk.size());
        for (size_t k = 0; k < kinds.size(); ++k) {
            for (size_t p = 0; p < v.size(); ++p) v[p] = size_t(H.kd[p]) == k ? H.w[p] : 0.0;
            const std::vector<double> n1 = marker_density(d, comm, H, sa, &v);
            for (size_t p = 0; p < v.size(); ++p)
                if (size_t(H.kd[p]) == k) nk[p] = n1[p];
        }
    }
    double dq = 0;
    for (size_t p = 0; p < H.x.size(); ++p) {
        const double z = H.zb[p];
        if (!(z > 0) || !(ne[p] > 0) || !(ni[p] > 0)) continue;
        const double te = H.te[p], ti = H.ti[p], tm = (z * te + ti) / (z + 1);
        auto rate = [&](double e, double i) {
            return cfg.spitzer ? hybrid_exchange_nu(cfg.lee_more, ne[p], ni[p], nk[p], z, e, i, lambda0, ei_log(cfg, lambda0, ne[p], z, e), z2.empty() ? 0.0 : z2[p]) : cfg.nu;
        };
        auto after = [&](double nu, double t) { return tm + (te - tm) * std::exp(-2 * (1 + z) * nu / H.M[p] * t); };
        const double th = after(rate(te, ti), 0.5 * dtm);
        const double tn = after(rate(th, ti + z * (te - th)), dtm);
        H.te[p] = tn;
        H.ti[p] = ti + z * (te - tn);
        dq += 1.5 * H.w[p] * z * (te - tn);
    }
    comm.allreduce_sum(&dq, 1);
    ei_energy += dq;
    put(*this, H);
}

// Electron heat conduction among the markers: 3/2 n_e dT/dt = div(kappa grad T), kappa = g(Z) n_e T tau_e / m_e, on the Jx nodes with
// the quadratic weights S_i of the pressure. T_i the electron-weighted mean of the markers at node i, C_i = 3/2 sum Z w S_i its
// heat capacity. One implicit (Euler) step with kappa and the flux limiter of the old T: (C + dt L) dT = -dt L T, symmetric
// positive definite, conjugate gradients (Jacobi). The heat Q_i of each node is then the sum of its face fluxes at the
// new T: it adds up to zero over the grid to round-off whatever the tolerance. Nodes without markers have no conductance: no heat
// leaves the markers (the kinetic electrons exchange heat with them by collisions). A node that gains shares Q_i by electrons, one
// that loses by the markers' electron heat: the sum is exact and no T_e becomes negative (Q_i > -C_i T_i, the maximum principle).
void Hybrid::conduct_heat(const Domain& d, Comm& comm, double dtm) {
    Host H = get(*this);
    const size_t n = H.x.size();
    std::vector<double> ne, ni;
    marker_ne_ni(d, comm, H, sa, kinds.size(), ne, ni);
    const std::vector<double> z2 = marker_z2n(d, comm, H, sa, cfg, kinds.size());
    Field &C = sc[0], &T = sc[1], &K = sc[2], &X = sc[6], &R = sc[7], &P = sc[8], &A = sb;
    std::vector<double> a[3];
    for (auto& v : a) v.assign(sa.host().size(), 0.0);
    std::vector<QNodes> qn(n);
    for (size_t p = 0; p < n; ++p) {
        const double r[3] = {H.x[p], H.y[p], H.z[p]}, z = H.zb[p], cw = 1.5 * z * H.w[p];
        qnodes(d, r, qn[p]);
        if (!(cw > 0)) continue;
        double kap = 0;
        const double nu = ne[p] > 0 && ni[p] > 0 && H.te[p] > 0 ? marker_rate(cfg, lambda0, ne[p], ni[p], z, H.te[p], H.ti[p], z2.empty() ? 0.0 : z2[p]) : 0.0;
        if (nu > 0) kap = (cfg.lee_more ? lee_more_kappa_factor(t_over_tf(ne[p], H.te[p], lambda0), z) : heat_conduction_factor(z)) * ne[p] * H.te[p] / nu;
        qeach(d, sa, qn[p], [&](size_t ix, double S, const double*) {
            a[0][ix] += cw * S; a[1][ix] += cw * S * H.te[p]; a[2][ix] += cw * S * kap;
        });
    }
    Field* dst[3] = {&C, &T, &K};
    for (int c = 0; c < 3; ++c) {                      // owned nodes only: a guard outside an open boundary stays 0
        sa.upload(a[c]);
        comm.add_guards(d, {&sa});
        dst[c]->fill(0);
        const FV S = sa.view(), D = dst[c]->view(), CV = C.view();
        if (c == 0) for_owned(d, [=] HD(int i, int j, int k) { D(i, j, k) = S(i, j, k) > 1e-300 ? S(i, j, k) : 0.0; });
        else for_owned(d, [=] HD(int i, int j, int k) { D(i, j, k) = CV(i, j, k) > 0 ? S(i, j, k) / CV(i, j, k) : 0.0; });
    }
    comm.exchange(d, {&C, &T, &K});
    const int na = d.flat ? 2 : 3;
    const double dV = d.cell_volume(), fl = cfg.flux_limit;
    const FV c = C.view(), t = T.view(), kp = K.view();
    for (int ax = 0; ax < 3; ++ax) sc[3 + ax].fill(0);
    for (int ax = 0; ax < na; ++ax) {                  // the conductance dt kappa dV / h^2 of the face to the next node along ax
        const FV G = sc[3 + ax].view();
        const int di = ax == 0, dj = ax == 1, dk = ax == 2;
        const double h = d.h[ax], g0 = dtm * dV / (h * h);
        for_owned(d, [=] HD(int i, int j, int k) {
            const double c0 = c(i, j, k), c1 = c(i + di, j + dj, k + dk);
            double g = 0;
            if (c0 > 0 && c1 > 0) {
                const double t0 = t(i, j, k), t1 = t(i + di, j + dj, k + dk), kf = 0.5 * (kp(i, j, k) + kp(i + di, j + dj, k + dk));
                const double tf = 0.5 * (t0 + t1), nf = 0.5 * (c0 + c1) / (1.5 * dV);
                double lim = 1;
                if (fl > 0 && tf > 0) lim = 1 / (1 + kf * fabs(t1 - t0) / h / (fl * nf * tf * sqrt(tf)));
                g = g0 * kf * lim;
            }
            G(i, j, k) = g;
        });
    }
    comm.exchange(d, {&sc[3], &sc[4], &sc[5]});
    const FV gx = sc[3].view(), gy = sc[4].view(), gz = sc[5].view(), x = X.view(), r = R.view(), p_ = P.view(), ap = A.view();
    const HeatOp op{c, gx, gy, gz, !d.flat, d.n[0], d.n[1]};
    X.fill(0); P.fill(0);
    heat_gain(d, op, t, r);                                      // the residual of dT = 0
    for_owned(d, [=] HD(int i, int j, int k) { p_(i, j, k) = r(i, j, k) / op.diag(i, j, k); });
    double g0 = heat_dot(d, comm, op, r, r, true), gn = g0;
    cond_iter = 0;
    while (gn > 1e-20 * g0 && gn > 0 && cond_iter < 2000) {
        comm.exchange(d, {&P});
        heat_gain(d, op, p_, ap);
        for_owned(d, [=] HD(int i, int j, int k) { ap(i, j, k) = c(i, j, k) * p_(i, j, k) - ap(i, j, k); });
        const double pa = heat_dot(d, comm, op, p_, ap, false);
        if (!(pa > 0)) break;
        const double al = gn / pa;
        for_owned(d, [=] HD(int i, int j, int k) { x(i, j, k) += al * p_(i, j, k); r(i, j, k) -= al * ap(i, j, k); });
        const double g1 = heat_dot(d, comm, op, r, r, true), be = g1 / gn;
        for_owned(d, [=] HD(int i, int j, int k) { p_(i, j, k) = r(i, j, k) / op.diag(i, j, k) + be * p_(i, j, k); });
        gn = g1;
        ++cond_iter;
    }
    if (gn > 1e-12 * g0) throw std::runtime_error("hybrid.heat_conduction: the heat solve did not converge");
    for_owned(d, [=] HD(int i, int j, int k) { x(i, j, k) += t(i, j, k); });
    comm.exchange(d, {&X});
    A.fill(0);
    heat_gain(d, op, x, ap);                                      // Q_i, the face fluxes at the new T
    comm.exchange(d, {&A});
    const int nx = d.n[0], ny = d.n[1];
    double mv = 0.5 * par_sum(d.owned(), [=] HD(long q) { return fabs(ap(int(q % nx), int((q / nx) % ny), int(q / (long(nx) * ny)))); });
    comm.allreduce_sum(&mv, 1);
    cond_energy += mv;
    const std::vector<double> Q = A.host(), Ch = C.host(), Th = T.host();
    for (size_t p = 0; p < n; ++p) {
        if (!(H.zb[p] > 0)) continue;
        double add = 0, mul = 0;
        qeach(d, sa, qn[p], [&](size_t ix, double S, const double*) {
            if (!(Ch[ix] > 0)) return;
            if (Q[ix] < 0 && Th[ix] > 0) mul += S * std::max(-1.0, Q[ix] / (Ch[ix] * Th[ix]));
            else add += S * Q[ix] / Ch[ix];
        });
        H.te[p] = std::max(0.0, H.te[p] * (1 + mul) + add);
    }
    put(*this, H);
}

double Hybrid::deposit_medium(const Domain& d, Comm& comm, Medium& M) {
    double k0 = M.energy(d);
    const Host H = get(*this);
    const double iv = 1.0 / d.cell_volume(), nu = cfg.nu;
    std::vector<double> nup;                           // Spitzer: nu of each marker from its density, Z, T_e
    if (cfg.spitzer) {
        const std::vector<double> ns = marker_density(d, comm, H, sa);
        nup.resize(H.x.size());
        if (kinds.size() > 1) {
            // a mixture (decision 140): n_e the electrons of all kinds at the marker, nu_p ~ Z_p n_e; the electron-weighted mean at
            // a node, sum Z_p w_p nu_p / sum Z w, is then n_e sum Z^2 n / sum Z n = sum_k Z_k^2 n_k, Braginskii's mixture sum
            std::vector<double> zw(H.x.size());
            for (size_t p = 0; p < zw.size(); ++p) zw[p] = H.zb[p] * H.w[p];
            const std::vector<double> ne = marker_density(d, comm, H, sa, &zw), z2 = marker_z2n(d, comm, H, sa, cfg, kinds.size());
            for (size_t p = 0; p < nup.size(); ++p)   // lee_more (decision 143): degeneracy from the n_e of the mixture
                nup[p] = cfg.lee_more ? hybrid_lee_more_nu(ne[p], ns[p], H.zb[p], H.te[p], H.ti[p], lambda0, ei_log(cfg, lambda0, ne[p], H.zb[p], H.te[p]))
                                      : hybrid_spitzer_nu(ne[p], ns[p], H.zb[p], H.te[p], H.ti[p], lambda0, ei_log(cfg, lambda0, ne[p], H.zb[p], H.te[p]), true, z2.empty() ? 0.0 : z2[p]);
        } else
            for (size_t p = 0; p < nup.size(); ++p)
                nup[p] = cfg.lee_more ? hybrid_lee_more_nu(H.zb[p] * ns[p], ns[p], H.zb[p], H.te[p], H.ti[p], lambda0, ei_log(cfg, lambda0, H.zb[p] * ns[p], H.zb[p], H.te[p]))
                                      : hybrid_spitzer_nu(H.zb[p] * ns[p], ns[p], H.zb[p], H.te[p], H.ti[p], lambda0, ei_log(cfg, lambda0, H.zb[p] * ns[p], H.zb[p], H.te[p]));
    }
    if (jpend) {                                       // motional_current = markers: J = jr + the current of the markers at their new positions
        for (int c = 0; c < 3; ++c) {
            const std::vector<double> u = mk.get(sje[c]);
            deposit(d, comm, H, c, sa, [&](size_t p) { return H.zb[p] * H.w[p] * iv * u[p]; });
            const FV J = M.J[c].view(), D = sa.view(), Q = jr[c].view();
            for_owned(d, [=] HD(int i, int j, int k) { J(i, j, k) = Q(i, j, k) + D(i, j, k); });
        }
        jpend = false;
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
    if (M.mot)                                         // decision 138: V = sum m S v / sum m S at the three current positions
        for (int c = 0; c < 3; ++c) {
            deposit(d, comm, H, c, sa, [&](size_t p) { return H.w[p] * (H.M[p] + H.zb[p]); });
            M.mm[c].upload(sa.host());                   // the mass at current c: weights of the charge form
            for (int a = 0; a < 3; ++a) {
                const std::vector<double>& v = a == 0 ? H.vx : a == 1 ? H.vy : H.vz;
                deposit(d, comm, H, c, M.mv[3 * c + a], [&](size_t p) { return H.w[p] * (H.M[p] + H.zb[p]) * v[p]; });
                const FV V = M.mv[3 * c + a].view(), S = sa.view();
                for_owned(d, [=] HD(int i, int j, int k) { V(i, j, k) = S(i, j, k) > 0 ? V(i, j, k) / S(i, j, k) : 0.0; });
            }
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
        Field* ef[3] = {&ep[0], &ep[1], &ep[2]};
        if (fpass > 0) {
            // with the current filter the medium is pushed by T^t E, the field the PIC particles feel (implicit mover, decision
            // 137): the near-Nyquist field of the frozen polarization charge, which the filtered particles cannot screen, then
            // pushes neither (sc[3..5] are free here, advance uses them later; sc[6] the filter's work array)
            for (int a = 0; a < 3; ++a) {
                const FV O = ep[a].view(), T = sc[3 + a].view();
                for_owned(d, [=] HD(int i, int j, int k) { T(i, j, k) = O(i, j, k); });
                ef[a] = &sc[3 + a];
            }
            comm.exchange(d, {ef[0], ef[1], ef[2]});
            filter_binomial_adjoint(ef, sc[6], d, comm, fpass);
        }
        const FV Ex = ef[0]->view(), Ey = ef[1]->view(), Ez = ef[2]->view(), Bx = bp[0].view(), By = bp[1].view(), Bz = bp[2].view();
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
        // decision 138, charge form: rho E at the charges instead of (P . grad) E, shared to the current nodes around the charge
        // (i+1/2, j, k) by their mass (the weights of V in medium_motional: the field pays exactly this work): Jx (i, i+1),
        // Jy (j-1, j), Jz (k-1, k). A charge of P_b always has the node of this P_b, where markers are: none of its force is lost
        // (with the two Jx nodes alone it was, at tilted surfaces; decision 150)
        const bool qf = M.mot && M.mform == 1;
        const double pk = qf ? 0.0 : 1.0;
        if (qf) {
            comm.exchange(d, {&M.mm[0], &M.mm[1], &M.mm[2]});
            const FV G0 = sc[3].view(), G1 = sc[4].view(), G2 = sc[5].view();
            const FV M0 = M.mm[0].view(), M1 = M.mm[1].view(), M2 = M.mm[2].view();
            const bool flat = d.flat, sq = M.qs.size() > 0;   // decision 157: the electrons exchanged with the particles
            const FV QS = sq ? M.qs.view() : P0;
            for_owned(d, [=] HD(int i, int j, int k) {
                double rho = -(P0(i + 1, j, k) - P0(i, j, k)) * ix - (P1(i, j, k) - P1(i, j - 1, k)) * iy;
                double ms = M0(i, j, k) + M0(i + 1, j, k) + M1(i, j - 1, k) + M1(i, j, k);
                if (!flat) {
                    rho -= (P2(i, j, k) - P2(i, j, k - 1)) * iz;
                    ms += M2(i, j, k - 1) + M2(i, j, k);
                }
                if (sq) rho += QS(i, j, k);
                const double q = ms > 0 ? D * rho / ms : 0.0;
                G0(i, j, k) = q * E0(i, j, k); G1(i, j, k) = q * E1(i, j, k); G2(i, j, k) = q * E2(i, j, k);
            });
            comm.exchange(d, {&sc[3], &sc[4], &sc[5]});
            for_owned(d, [=] HD(int i, int j, int k) {
                const double mx = M0(i, j, k), my = M1(i, j, k), mz = flat ? 0.0 : M2(i, j, k);
                Fx0(i, j, k) += mx * (G0(i - 1, j, k) + G0(i, j, k));
                Fx1(i, j, k) += mx * (G1(i - 1, j, k) + G1(i, j, k));
                Fx2(i, j, k) += mx * (G2(i - 1, j, k) + G2(i, j, k));
                Fy0(i, j, k) += my * (G0(i, j, k) + G0(i, j + 1, k));
                Fy1(i, j, k) += my * (G1(i, j, k) + G1(i, j + 1, k));
                Fy2(i, j, k) += my * (G2(i, j, k) + G2(i, j + 1, k));
                if (flat) return;
                Fz0(i, j, k) += mz * (G0(i, j, k) + G0(i, j, k + 1));
                Fz1(i, j, k) += mz * (G1(i, j, k) + G1(i, j, k + 1));
                Fz2(i, j, k) += mz * (G2(i, j, k) + G2(i, j, k + 1));
            });
        }
        for_owned(d, [=] HD(int i, int j, int k) {
            {   // Jx (i, j, k): ux x (By, Bz); Px d_x E
                const double u = U0(i, j, k), p = P0(i, j, k) * ix * pk;
                const double bz = 0.5 * (Bz(i, j - 1, k) + Bz(i, j, k)), by = 0.5 * (By(i, j, k - 1) + By(i, j, k));
                Fx0(i, j, k) += D * p * (E0(i, j, k) - E0(i - 1, j, k));
                Fx1(i, j, k) += D * (p * (E1(i, j, k) - E1(i - 1, j, k)) - u * bz);
                Fx2(i, j, k) += D * (p * (E2(i, j, k) - E2(i - 1, j, k)) + u * by);
            }
            {   // Jy (i+1/2, j+1/2, k): uy x (Bz, Bx); Py d_y E
                const double u = U1(i, j, k), p = P1(i, j, k) * iy * pk;
                const double bz = 0.5 * (Bz(i, j, k) + Bz(i + 1, j, k));
                const double bx = 0.25 * (Bx(i, j, k - 1) + Bx(i + 1, j, k - 1) + Bx(i, j, k) + Bx(i + 1, j, k));
                Fy0(i, j, k) += D * (p * (E0(i, j + 1, k) - E0(i, j, k)) + u * bz);
                Fy1(i, j, k) += D * p * (E1(i, j + 1, k) - E1(i, j, k));
                Fy2(i, j, k) += D * (p * (E2(i, j + 1, k) - E2(i, j, k)) - u * bx);
            }
            {   // Jz (i+1/2, j, k+1/2): uz x (By, Bx); Pz d_z E
                const double u = U2(i, j, k), p = P2(i, j, k) * iz * pk;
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
    if (M.theta != 0.5 && M.xq[0].size() > 0) {      // decision 145: the extra damping of theta > 1/2 is heat of the electrons too
        const FV X0 = M.xq[0].view(), X1 = M.xq[1].view(), X2 = M.xq[2].view();
        for_owned(d, [=] HD(int i, int j, int k) {
            Q0(i, j, k) += X0(i, j, k); Q1(i, j, k) += X1(i, j, k); Q2(i, j, k) += X2(i, j, k);
        });
    }
}

void hybrid_collide(const HybridBg& b, size_t n, double* ux, double* uy, double* uz, const double* w, const double* q, double m,
                    double dt, double coulomb_log, double lambda0, unsigned long long seed, double dP[2][3], double dE[2],
                    HybridImpact* imp, double lnl_ei) {
    constexpr double RE_SI = 2.8179403262e-15, LCBAR_SI = 3.8615926796e-13;   // as collisions.cpp
    const double k0 = 2 * M_PI / lambda0;
    CollParams P;
    P.kre = k0 * RE_SI; P.bq = 0.5 * LCBAR_SI * k0; P.lt = std::pow(3 * P.kre, -1.0 / 3.0); P.lnL = coulomb_log; P.angle = 0;
    // the Debye length of the background (as debye_lengths in collisions.cpp: a cold population screens completely; not below
    // the interatomic distance)
    double inv = 0;
    if (b.ne > 0) inv += b.te > 0 ? b.ne / b.te : 1e100;
    if (b.ni > 0 && b.zb > 0) inv += b.ti > 0 ? b.zb * b.zb * b.ni / b.ti : 1e100;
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
    // impact ionization of the background ions by electrons: the ions at the drift (ion frame = the background frame), the
    // charge state of the event drawn from the mix of floor(zb), floor(zb) + 1; several levels in one step as in the PIC impact
    // ionization (impact_pair, Nuter et al.), the electron slowed by the mean lost energy of each
    ImpactTable IT;
    const bool ionize = imp && imp->cs && b.ni > 0 && m == 1.0;
    if (ionize) { IT.cs = imp->cs; IT.te = imp->te; IT.le = imp->le; IT.zn = imp->zmax; }
    const double ui[3] = {gb * b.v[0], gb * b.v[1], gb * b.v[2]};
    for (size_t p = 0; p < n; ++p) {
        for (int s = 0; s < 2; ++s) {
            if (!(nn[s] > 0) || q[p] == 0 || qq[s] == 0) continue;   // neutral markers (zb = 0): no Coulomb collision with the ions
            double u1[3] = {ux[p], uy[p], uz[p]};
            const double th = std::sqrt(std::max(TT[s], 0.0) / mm[s]);
            double u2[3];
            for (int a = 0; a < 3; ++a) u2[a] = gb * b.v[a] + th * g(rng);
            const double c2 = std::cbrt(nn[s]), U1 = un(rng), U2 = un(rng);
            P.lnL = s == 1 && lnl_ei > 0 && m == 1 && q[p] == -1 ? lnl_ei : coulomb_log;
            double lnL;
            const double g0 = std::sqrt(1 + u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]);
            const double sv = coll_pair(u1, u2, m, mm[s], q[p], qq[s], dt * nn[s], n1_23, c2 * c2, d2, P, U1, U2, true, false, lnL);
            if (sv == 0) continue;
            const double g1 = std::sqrt(1 + u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]), wm = w[p] * m;
            dP[s][0] -= wm * (u1[0] - ux[p]); dP[s][1] -= wm * (u1[1] - uy[p]); dP[s][2] -= wm * (u1[2] - uz[p]);
            dE[s] -= wm * (g1 - g0);
            ux[p] = u1[0]; uy[p] = u1[1]; uz[p] = u1[2];
        }
        if (ionize && q[p] == -1.0) {
            const int fl = int(std::floor(b.zb));
            const double U0 = un(rng), U1 = un(rng);
            int z = fl + (U0 < b.zb - fl ? 1 : 0);
            if (z >= imp->zmax) continue;
            double ue[3] = {ux[p], uy[p], uz[p]};
            const double g0 = std::sqrt(1 + ue[0] * ue[0] + ue[1] * ue[1] + ue[2] * ue[2]);
            double eion = 0;
            const int k = impact_pair(IT, imp->ip, ue, ui, z, 1.0, 1.0, dt * b.ni, U1, 0.0, [](const double*, int) {}, eion);
            if (k == 0) continue;
            const double g1 = std::sqrt(1 + ue[0] * ue[0] + ue[1] * ue[1] + ue[2] * ue[2]), wm = w[p] * m;
            imp->dN += w[p] * k;
            imp->dE -= wm * (g1 - g0);
            for (int a = 0; a < 3; ++a) imp->dP[a] -= wm * (ue[a] - (a == 0 ? ux[p] : a == 1 ? uy[p] : uz[p]));
            ux[p] = ue[0]; uy[p] = ue[1]; uz[p] = ue[2];
        }
    }
}

void Hybrid::advance(const Domain& d, Comm& comm, Medium& M, const std::vector<Species*>* pic, long step) {
    if (nacc == 0) return;
    const double Dh = nacc * dt, dV = d.cell_volume();   // per marker: mass w (M + Z) (M of its kind), electrons Z w
    Host H = get(*this);
    const size_t n = H.x.size();
    if (cfg.motional && cfg.carry) carry_prepare(*this, d, comm, M, H);   // before the move (decision 138)
    // Ionization of marker p to the mean charge z1 with the energy `heat` given to its electrons besides (the ionization energy is
    // already taken out of it): the mass w (M + z) changes, v is scaled to keep the momentum, the kinetic energy lost goes to the
    // electrons; 3/2 w z1 T_e' = 3/2 w z T_e + heat + kinetic loss. The new electrons are born at rest: the Drude velocity the
    // marker carries (motional_current = markers) is scaled by z / z1 (the electrons' momentum kept). Totals in ion_loc.
    double ion_loc[5] = {0, 0, 0, 0, 0};               // sum w dz (net), the part by PIC electrons, sum w dC, T_e deficit, recombined
    std::vector<double> uscale;
    auto set_z = [&](size_t p, double z1, double heat) {
        const double z = H.zb[p], w = H.w[p];
        if (z1 == z && heat == 0) return;
        const double m0 = H.M[p] + z, m1 = H.M[p] + z1, f = m0 / m1;
        const double v2 = H.vx[p] * H.vx[p] + H.vy[p] * H.vy[p] + H.vz[p] * H.vz[p];
        H.vx[p] *= f; H.vy[p] *= f; H.vz[p] *= f;
        const double e = 1.5 * w * z * H.te[p] + heat + 0.5 * w * m0 * v2 * (1 - f);
        if (z1 > 0) H.te[p] = e / (1.5 * w * z1);
        if (!(z1 > 0) || H.te[p] < 0) { ion_loc[3] += e; H.te[p] = 0; }
        if (cfg.motional && cfg.carry && z1 > 0 && z1 != z) {
            if (uscale.empty()) uscale.assign(n, 1.0);
            uscale[p] *= z / z1;
        }
        ion_loc[0] += w * (z1 - z);
        H.zb[p] = z1;
    };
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
        // per kind (decision 140): each kind of a cell is a background population of its own (ions of that kind and their
        // electrons); all kinds drift with the mass-weighted v of the cell (one fluid)
        const size_t NK = kinds.size();
        std::vector<double> kw(NK * nc, 0.0), kz(NK * nc, 0.0), kzt(NK * nc, 0.0), kwt(NK * nc, 0.0);
        std::vector<long> mc(n);
        for (size_t p = 0; p < n; ++p) {
            const long c = cell(H.x[p], H.y[p], H.z[p]);
            mc[p] = c;
            if (c < 0) continue;
            const double w = H.w[p], ze = H.zb[p] * w, m = w * (H.M[p] + H.zb[p]);
            sw[c] += w; sz[c] += ze; szt[c] += ze * H.te[p]; swt[c] += w * H.ti[p]; sm[c] += m;
            const size_t ck = size_t(H.kd[p]) * nc + size_t(c);
            kw[ck] += w; kz[ck] += ze; kzt[ck] += ze * H.te[p]; kwt[ck] += w * H.ti[p];
            smv[3 * c] += m * H.vx[p]; smv[3 * c + 1] += m * H.vy[p]; smv[3 * c + 2] += m * H.vz[p];
        }
        std::vector<double> cP(6 * nc, 0.0), cE(2 * nc, 0.0);   // per cell: dP[2][3], dE[2]
        std::vector<double> cN(cfg.ionization ? NK * nc : 0, 0.0), cQ(cfg.ionization ? nc : 0, 0.0), cPi(cfg.ionization ? 3 * nc : 0, 0.0);
        // impact ionization by the PIC electrons: per cell the ionizations sum w, the energy and momentum the electrons lost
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
            // the random numbers of a cell go through its particles in order: by id (the storage order depends on the ranks)
            if (sp.slot("id") >= 0) {
                assign_ids(sp, int(is));
                const std::vector<long long> id = sp.get_as<long long>(sp.slot("id"));
                for (size_t c = 0; c < nc; ++c)
                    std::sort(idx.begin() + long(start[c]), idx.begin() + long(start[c + 1]),
                              [&](size_t p, size_t q) { return id[p] != id[q] ? id[p] < id[q] : p < q; });
            }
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
                const long gi = d.off[0] + long(c % nx), gj = d.off[1] + long((c / nx) % ny), gk = d.off[2] + long(c / (size_t(nx) * ny));
                for (size_t kk = 0; kk < NK; ++kk) {   // one background population per kind present in the cell
                    const size_t ck = kk * nc + c;
                    if (!(kw[ck] > 0)) continue;
                    const HybridKind& K = kinds[kk];
                    HybridBg bg;
                    bg.ni = kw[ck] / dV; bg.ne = kz[ck] / dV; bg.zb = kz[ck] / kw[ck]; bg.M = K.M;
                    bg.te = kz[ck] > 0 ? kzt[ck] / kz[ck] : 0.0; bg.ti = kwt[ck] / kw[ck]; bg.npic = npic / dV;
                    for (int k = 0; k < 3; ++k) bg.v[k] = smv[3 * c + k] / sm[c];
                    unsigned long long sd = mix64(seed ^ mix64(0x68796272ULL + is + 64ULL * (step + 1000003ULL * (gi + 1000003ULL * (gj + 1000003ULL * gk)))));
                    if (kk > 0) sd = mix64(sd ^ (0x6b696e64ULL + kk));   // kind 0 keeps the random numbers of one kind
                    double dP[2][3] = {{0, 0, 0}, {0, 0, 0}}, dE[2] = {0, 0};
                    HybridImpact hi;
                    if (cfg.ionization) { hi.cs = K.imp_cs.data(); hi.te = K.imp_te.data(); hi.le = K.imp_le.data(); hi.ip = K.ip.data(); hi.zmax = K.zmax; }
                    hybrid_collide(bg, e - a, ux.data(), uy.data(), uz.data(), ww.data(), qq.data(), sp.m, Dh, cfg.coulomb_log, lambda0, sd, dP, dE,
                                   cfg.ionization ? &hi : nullptr, cfg.log_multifs ? ei_log(cfg, lambda0, bg.ne, bg.zb, bg.te) : 0.0);
                    if (cfg.ionization) { cN[ck] += hi.dN; cQ[c] += hi.dE; for (int k = 0; k < 3; ++k) cPi[3 * c + k] += hi.dP[k]; }
                    for (int s = 0; s < 2; ++s) {
                        for (int k = 0; k < 3; ++k) cP[6 * c + 3 * s + k] += dP[s][k];
                        cE[2 * c + s] += dE[s];
                    }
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
            double vpi = 0;                            // impact ionization: its momentum moves the markers too
            for (int k = 0; k < 3; ++k) {
                const double pi = cfg.ionization ? cPi[3 * c + k] : 0.0;
                dp[k] = cP[6 * c + k] + cP[6 * c + 3 + k] + pi;
                vb[k] = smv[3 * c + k] / sm[c];
                dvc[3 * c + k] = dp[k] / sm[c];
                vdp[0] += vb[k] * cP[6 * c + k]; vdp[1] += vb[k] * cP[6 * c + 3 + k]; vpi += vb[k] * pi;
                dp2 += dp[k] * dp[k];
                tot[k] += dp[k];
            }
            // kinetic change of the cell's markers: vb . dP + dP^2 / (2 M); the rest of dE is heat (the impact part: ionization
            // energy and heat of the new electrons, below)
            const double qe = cE[2 * c] - vdp[0] - dp2 / (2 * sm[c]), qi = cE[2 * c + 1] - vdp[1];
            dte[c] = sz[c] > 0 ? qe / (1.5 * sz[c]) : 0.0;
            dti[c] = (qi + (sz[c] > 0 ? 0.0 : qe)) / (1.5 * sw[c]);   // neutral markers (no electrons): all heat to the ions
            tot[3] += cE[2 * c] + cE[2 * c + 1];
            if (cfg.ionization) { cQ[c] -= vpi; tot[3] += cQ[c] + vpi; }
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
        if (cfg.ionization) {
            // impact ionization by the PIC electrons: the cell's ionizations sum w go to its markers as the same dz for all (capped
            // at zmax); the electrons' lost energy minus the ionization energy C(z') - C(z) heats the new electrons (shared by w dz)
            // several kinds: the ionizations of kind k go to the markers of kind k (dz = their sum w / the kind's sum w in the cell)
            std::vector<double> z1(n), swd(nc, 0.0), sdc(nc, 0.0), cNt(nc, 0.0);
            for (size_t c = 0; c < nc; ++c)
                for (size_t kk = 0; kk < NK; ++kk) cNt[c] += cN[kk * nc + c];
            for (size_t p = 0; p < n; ++p) {
                const long c = mc[p];
                z1[p] = H.zb[p];
                if (c < 0) continue;
                const size_t ck = size_t(H.kd[p]) * nc + size_t(c);
                if (!(cN[ck] > 0)) continue;
                const HybridKind& K = kinds[size_t(H.kd[p])];
                z1[p] = std::min(H.zb[p] + cN[ck] / kw[ck], double(K.zmax));
                swd[size_t(c)] += H.w[p] * (z1[p] - H.zb[p]);
                sdc[size_t(c)] += H.w[p] * (hybrid_ion_cum(K.ipc, K.ip, z1[p]) - hybrid_ion_cum(K.ipc, K.ip, H.zb[p]));
            }
            for (size_t p = 0; p < n; ++p) {
                const long c = mc[p];
                if (c < 0 || !(cN[size_t(H.kd[p]) * nc + size_t(c)] > 0)) continue;
                const size_t cc = size_t(c);
                const HybridKind& K = kinds[size_t(H.kd[p])];
                const double dc = H.w[p] * (hybrid_ion_cum(K.ipc, K.ip, z1[p]) - hybrid_ion_cum(K.ipc, K.ip, H.zb[p]));
                const double share = swd[cc] > 0 ? H.w[p] * (z1[p] - H.zb[p]) / swd[cc] : 0.0;
                ion_loc[1] += H.w[p] * (z1[p] - H.zb[p]);
                ion_loc[2] += dc;
                set_z(p, z1[p], share * (cQ[cc] - sdc[cc]));
            }
            // cells whose markers were all at zmax already: the electrons' lost energy is heat of the markers' electrons
            for (size_t p = 0; p < n; ++p) {
                const long c = mc[p];
                if (c < 0 || !(cNt[size_t(c)] > 0) || swd[size_t(c)] > 0 || !(sz[size_t(c)] > 0)) continue;
                set_z(p, H.zb[p], cQ[size_t(c)] * H.w[p] * H.zb[p] / sz[size_t(c)]);
            }
        }
        double r[5] = {tot[0], tot[1], tot[2], tot[3], def};
        comm.allreduce_sum(r, 5);
        for (int k = 0; k < 3; ++k) coll_impulse[k] += r[k];
        coll_energy += r[3];
        coll_deficit += r[4];
    }
    if (cfg.ionization) {
        // thermal impact ionization by the markers' own electrons, n_e = z n_i at T_e (n_i: the marker density of the last step),
        // the energy C(z') - C(z) from T_e (hybrid_thermal_ionize)
        const std::vector<double> zf = szf >= 0 ? mk.get(szf) : std::vector<double>();
        // several kinds (decision 140): the electrons of all kinds ionize; n_e at the marker from the deposit of Z w, passed as
        // the ion density n_e / z of the marker (hybrid_thermal_ionize uses n_e = z n_i)
        std::vector<double> nek;
        if (kinds.size() > 1) {
            std::vector<double> zw(n);
            for (size_t p = 0; p < n; ++p) zw[p] = H.zb[p] * H.w[p];
            nek = marker_density(d, comm, H, sa, &zw);
        }
        for (size_t p = 0; p < n; ++p) {
            const HybridKind& K = kinds[size_t(H.kd[p])];
            const double nip = nek.empty() ? H.nl[p] : (H.zb[p] > 0 ? nek[p] / H.zb[p] : 0.0);
            if (!(H.zb[p] > 0) || !(H.te[p] > 0) || (H.zb[p] >= K.zmax && zf.empty()) || !(nip > 0)) continue;
            double z = H.zb[p], te = H.te[p];
            const double dc = hybrid_thermal_ionize(K.rate_tab, K.ip, K.ipc, K.zmax, nip, z, te, Dh, kdeg, zf.empty() ? 0.0 : zf[p]);
            if (z == H.zb[p]) continue;
            if (z < H.zb[p]) ion_loc[4] += H.w[p] * (H.zb[p] - z);   // net recombination of this step
            ion_loc[2] += H.w[p] * dc;
            set_z(p, z, -H.w[p] * dc);
        }
        comm.allreduce_sum(ion_loc, 5);
        ion_count += ion_loc[0]; ion_count_pic += ion_loc[1]; ion_energy += ion_loc[2]; ion_deficit += ion_loc[3];
        rec_count += ion_loc[4];
        if (!uscale.empty())
            for (int c = 0; c < 3; ++c) {
                std::vector<double> u = mk.get(sje[c]);
                for (size_t p = 0; p < n; ++p) u[p] *= uscale[p];
                mk.set(sje[c], u);
            }
    }
    if (cfg.ei_exchange) {                             // before the kinds share their temperatures
        put(*this, H);
        exchange_heat(d, comm, Dh);
        H.te = mk.get(ste); H.ti = mk.get(sti);
    }
    if (kinds.size() > 1 && cfg.equilibrate) {
        // decision 140: in each cell (nearest cell) the kinds reach one mean T_e (electron-weighted, sum Z w T_e kept) and one mean
        // T_i (ion-weighted, sum w T_i kept): e-e exchange is fast, and so is i-i in the dense plasma the markers stand for (a
        // choice, open to Alexander). Every marker of kind k is scaled by Tbar / T_k (the kind's mean in the cell), so the spread
        // within a kind stays: setting all markers of a cell to the cell mean also smoothed T inside one species, which a run with
        // one kind does not do (D-T vs one kind of the mean mass differed by 1e-3 in H10a).
        const int nx = d.n[0], ny = d.n[1], nz = d.flat ? 1 : d.n[2];
        const size_t nc = size_t(nx) * ny * nz;
        std::vector<long> mc(n);
        const size_t NK = kinds.size();
        std::vector<double> se(NK * nc, 0.0), sz(NK * nc, 0.0), si(NK * nc, 0.0), sw(NK * nc, 0.0);
        for (size_t p = 0; p < n; ++p) {
            const int i = int(std::floor((H.x[p] - d.lo(0)) / d.h[0])), j = int(std::floor((H.y[p] - d.lo(1)) / d.h[1]));
            const int k = d.flat ? 0 : int(std::floor((H.z[p] - d.lo(2)) / d.h[2]));
            mc[p] = (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) ? -1 : long(i) + long(nx) * (j + long(ny) * k);
            if (mc[p] < 0) continue;
            const size_t c = size_t(H.kd[p]) * nc + size_t(mc[p]);
            se[c] += H.zb[p] * H.w[p] * H.te[p]; sz[c] += H.zb[p] * H.w[p];
            si[c] += H.w[p] * H.ti[p]; sw[c] += H.w[p];
        }
        std::vector<double> te(nc, 0.0), ti(nc, 0.0);   // the cell means
        for (size_t c = 0; c < nc; ++c) {
            double a[4] = {0, 0, 0, 0};
            for (size_t k = 0; k < NK; ++k) { a[0] += se[k * nc + c]; a[1] += sz[k * nc + c]; a[2] += si[k * nc + c]; a[3] += sw[k * nc + c]; }
            te[c] = a[1] > 0 ? a[0] / a[1] : 0.0; ti[c] = a[3] > 0 ? a[2] / a[3] : 0.0;
        }
        double de = 0;
        for (size_t p = 0; p < n; ++p) {
            if (mc[p] < 0) continue;
            const size_t c = size_t(mc[p]), ck = size_t(H.kd[p]) * nc + c;
            const double e0 = 1.5 * H.w[p] * (H.zb[p] * H.te[p] + H.ti[p]);
            if (H.zb[p] > 0 && sz[ck] > 0) H.te[p] = se[ck] > 0 ? H.te[p] * te[c] * sz[ck] / se[ck] : te[c];
            if (sw[ck] > 0) H.ti[p] = si[ck] > 0 ? H.ti[p] * ti[c] * sw[ck] / si[ck] : ti[c];
            de += std::abs(1.5 * H.w[p] * (H.zb[p] * H.te[p] + H.ti[p]) - e0);
        }
        comm.allreduce_sum(&de, 1);
        equil_energy += 0.5 * de;                      // the energy moved between markers (diagnostics)
    }
    if (cfg.conduction) {
        put(*this, H);
        conduct_heat(d, comm, Dh);
        H.te = mk.get(ste);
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
        deposit(d, comm, H, c, sa, [&](size_t p) { return H.w[p] * (H.M[p] + H.zb[p]); });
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
    std::vector<double> dvf[3];                        // diagnostics: the velocity change by the medium force alone
    for (int a = 0; a < 3; ++a) dvf[a] = dv[a];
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
            const double m = H.w[p] * (H.M[p] + H.zb[p]), wt = H.w[p] * (H.zb[p] * H.te[p] + H.ti[p]);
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
    double qs = 0, wk[2] = {0, 0};
    for (size_t p = 0; p < n; ++p) {
        {   // the kinetic energy given by the medium force (first) and by the pressure (then): neither is taken from the field
            const double m = 0.5 * H.w[p] * (H.M[p] + H.zb[p]);
            const double v0[3] = {H.vx[p], H.vy[p], H.vz[p]};
            double e0 = 0, e1 = 0, e2 = 0;
            for (int a = 0; a < 3; ++a) {
                e0 += v0[a] * v0[a];
                e1 += (v0[a] + dvf[a][p]) * (v0[a] + dvf[a][p]);
                e2 += (v0[a] + dv[a][p]) * (v0[a] + dv[a][p]);
            }
            wk[0] += m * (e1 - e0); wk[1] += m * (e2 - e1);
        }
        H.vx[p] += dv[0][p]; H.vy[p] += dv[1][p]; H.vz[p] += dv[2][p];
        if (dq[p] != 0.0) H.te[p] += dq[p] / (1.5 * H.zb[p] * H.w[p]);
        qs += dq[p];
        H.x[p] += Dh * H.vx[p]; H.y[p] += Dh * H.vy[p];
        if (!d.flat) H.z[p] += Dh * H.vz[p];
    }
    comm.allreduce_sum(&qs, 1);
    comm.allreduce_sum(wk, 2);
    heat += qs;
    work_force += wk[0]; work_pressure += wk[1];
    comm.allreduce_sum(gi, 6);
    for (int a = 0; a < 3; ++a) { impulse[a] += gi[a]; lost[a] += gl[a]; }
    put(*this, H);
    migrate(mk, d, comm);
    bool conv = cfg.return_density > 0 && pic && pic_e >= 0 && pic_i >= 0;
    for (const HybridKind& K : kinds) if (kinds.size() > 1 && K.pic_i < 0) conv = false;   // decision 140: every kind needs its PIC species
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
        if (conv) {
            // return_density_from = all: the threshold on the full n_e = Z ns + n_e of the PIC electrons at the marker (passed as
            // the ion density ns + n_e,PIC / Z). With the markers alone a marker at the foil surface sees about half the density
            // (no markers on the vacuum side) and the surface erodes layer by layer.
            // Several kinds (decision 140): the electrons of all kinds, n_e = sum Z w deposited, passed as n_e / Z of the marker, so
            // that the markers of all kinds at one point see the same n_e and convert together.
            std::vector<double> nse;
            if (kinds.size() > 1) {
                Host G1 = get(*this);
                std::vector<double> zw(G1.x.size());
                for (size_t p = 0; p < zw.size(); ++p) zw[p] = G1.zb[p] * G1.w[p];
                nse = marker_density(d, comm, G1, sa, &zw);
                for (size_t p = 0; p < nse.size(); ++p) nse[p] = G1.zb[p] > 0 ? nse[p] / G1.zb[p] : ns[p];
            }
            const std::vector<double>& nsm = nse.empty() ? ns : nse;
            std::vector<double> nsf;
            if (cfg.return_all) {
                Host G1 = get(*this);
                const std::vector<double> npe = species_density_at(d, comm, G1, *(*pic)[size_t(pic_e)], sa);
                nsf = nsm;
                for (size_t p = 0; p < nsf.size(); ++p) if (G1.zb[p] > 0) nsf[p] += npe[p] / G1.zb[p];
            }
            std::vector<Species*> ions;
            for (const HybridKind& K : kinds) ions.push_back((*pic)[size_t(kinds.size() > 1 ? K.pic_i : pic_i)]);
            double nc = double(to_particles(d, comm, *(*pic)[size_t(pic_e)], ions, cfg.return_all ? nsf : nsm, cfg.return_density, step, &ns));
            comm.allreduce_sum(&nc, 1);
            // The reference density of the remaining markers without the converted ones: otherwise the markers next to them see
            // their density fall at the next step and cool as if they had expanded, with no pressure work to pay for it. In the
            // long foil run the energy fell in the first steps, while the edge converted.
            if (cfg.gamma != 1.0 && nc > 0) {
                Host G2 = get(*this);
                const std::vector<double> n2 = marker_density(d, comm, G2, sa);
                for (size_t p = 0; p < G2.x.size(); ++p) G2.nl[p] = n2[p];
                put(*this, G2);
            }
            if (cfg.electron_return && order > 0) return_electrons(d, comm, M, *(*pic)[size_t(pic_e)], step, Dh);
        }
    }
    wp2max = deposit_medium(d, comm, M);
    for (int a = 0; a < 9; ++a) f[a].fill(0);
    for (int a = 0; a < 3; ++a) q[a].fill(0);
    nacc = 0;
    ++msteps;
}

void Hybrid::sums(double& kin, double& th, double p[3]) const {
    const Host H = get(*this);
    kin = th = 0;
    p[0] = p[1] = p[2] = 0;
    for (size_t i = 0; i < H.x.size(); ++i) {
        const double m = H.w[i] * (H.M[i] + H.zb[i]);
        kin += 0.5 * m * (H.vx[i] * H.vx[i] + H.vy[i] * H.vy[i] + H.vz[i] * H.vz[i]);
        th += 1.5 * H.w[i] * (H.zb[i] * H.te[i] + H.ti[i]);
        p[0] += m * H.vx[i]; p[1] += m * H.vy[i]; p[2] += m * H.vz[i];
    }
}

std::vector<double> Hybrid::densities(const Domain& d, Comm& comm) {
    const Host H = get(*this);
    return marker_density(d, comm, H, sa);
}

std::vector<int> Hybrid::marker_kinds() const { return get(*this).kd; }

std::vector<double> Hybrid::kind_density(const Domain& d, Comm& comm, int k) {
    const Host H = get(*this);
    std::vector<double> w(H.x.size(), 0.0);
    for (size_t p = 0; p < w.size(); ++p) if (H.kd[p] == k) w[p] = H.w[p];
    return marker_density(d, comm, H, sa, &w);
}

size_t Hybrid::to_particles(const Domain& d, Comm& comm, Species& e, Species& ion, const std::vector<double>& ns, double thr, long step,
                            const std::vector<double>* ni) {
    return to_particles(d, comm, e, std::vector<Species*>(std::max<size_t>(kinds.size(), 1), &ion), ns, thr, step, ni);
}

size_t Hybrid::to_particles(const Domain& d, Comm& comm, Species& e, const std::vector<Species*>& ions, const std::vector<double>& ns,
                            double thr, long step, const std::vector<double>* ni) {
    (void)d;
    for (const Species* s : ions)
        if (s->zslot < 0) throw std::runtime_error("hybrid.return_density: the ion species " + s->name + " has no charge_state attribute");
    const Host H = get(*this);
    const size_t n = H.x.size();
    if (ns.size() != n) throw std::runtime_error("hybrid: densities do not match the markers");
    const size_t NI = ions.size();
    std::vector<std::vector<double>> hiv(NI * Species::NC);   // per ion species: the NC columns of its new particles
    std::vector<std::vector<int>> zsv(NI);
    std::vector<double> he[Species::NC];
    std::vector<int> perm, gone;
    const int mid = mk.slot("id");
    std::vector<long long> mids;
    if (mid >= 0) mids = mk.get_as<long long>(mid);
    std::vector<long long> ide;                       // ids of the new particles, from the marker's
    std::vector<std::vector<long long>> idi(NI);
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
        if (!(H.zb[p] * ns[p] < thr) || (ni && cfg.return_atoms > 0 && (*ni)[p] >= cfg.return_atoms)) { perm.push_back(int(p)); continue; }
        gone.push_back(int(p));
        unsigned long long key = 0;                    // random numbers from the step and the marker's id (any rank count; its
        // position differs at round-off between decompositions)
        if (mid >= 0) key = mix64((unsigned long long)mids[p] ^ mix64(0x6b64ULL + (unsigned long long)H.kd[p]));
        else for (double x : {H.x[p], H.y[p], H.z[p]}) { unsigned long long b; std::memcpy(&b, &x, 8); key = mix64(key ^ b); }
        std::mt19937_64 g(mix64(seed ^ mix64(key ^ (0x9e3779b97f4a7c15ULL * (unsigned long long)(step + 1)))));
        const double w = H.w[p], z = H.zb[p];
        auto new_id = [&](int q) { return (long long)(mix64(key ^ mix64(0x1dULL + (unsigned long long)q)) | 1ULL); };
        if (z > 0) {                                   // neutral markers (switch_atoms): ions only
            pair(he, g, p, 0.5 * z * w, e.m, H.te[p]);
            ide.push_back(new_id(0)); ide.push_back(new_id(1));
        }
        int z2[2];
        double f2[2];
        const size_t ki = std::min(size_t(H.kd[p]), NI - 1);   // the ion species of this marker's kind
        const int zm = kinds.size() > 1 ? kinds[size_t(H.kd[p])].zmax : zmax;
        const int k2 = plasma_state_charges(z, zm, false, z2, f2);
        for (int t = 0; t < k2; ++t) {
            pair(hiv.data() + ki * Species::NC, g, p, 0.5 * f2[t] * w, ions[ki]->m, H.ti[p]);
            zsv[ki].push_back(z2[t]); zsv[ki].push_back(z2[t]);
            idi[ki].push_back(new_id(2 + 2 * t)); idi[ki].push_back(new_id(3 + 2 * t));
        }
        const double v2 = H.vx[p] * H.vx[p] + H.vy[p] * H.vy[p] + H.vz[p] * H.vz[p];
        loc[0] += 1; loc[1] += w;
        loc[2] += 0.5 * w * (H.M[p] + z) * v2 + 1.5 * w * (z * H.te[p] + H.ti[p]);
    }
    const size_t nc = gone.size();
    if (nc > 0) {
        perm.insert(perm.end(), gone.begin(), gone.end());
        mk.permute(perm);
        mk.resize(n - nc);
        auto put_ids = [](Species& sp, size_t first, const std::vector<long long>& v) {
            const int sl = sp.slot("id");
            if (sl < 0 || v.empty()) return;
            std::vector<long long> id = sp.get_as<long long>(sl);
            for (size_t q = 0; q < v.size(); ++q) id[first + q] = v[q];
            sp.set_as<long long>(sl, id);
        };
        const size_t e0 = e.size();
        e.append(he);
        put_ids(e, e0, ide);
        for (size_t k = 0; k < NI; ++k) {
            if (zsv[k].empty()) continue;
            Species& ion = *ions[k];
            const size_t first = ion.size();
            ion.append(hiv.data() + k * Species::NC);
            std::vector<int> Z = ion.get_as<int>(ion.zslot);
            for (size_t q = 0; q < zsv[k].size(); ++q) Z[first + q] = zsv[k][q];
            ion.set_as<int>(ion.zslot, Z);
            put_ids(ion, first, idi[k]);
        }
    }
    comm.allreduce_sum(loc, 4);
    conv_count += loc[0]; conv_weight += loc[1]; conv_energy += loc[2]; conv_error += loc[3];
    return nc;
}

// Electrons between the medium and the particles (decision 157). Kinetic electrons that enter the dense plasma are neutralized by a
// return current of the medium; its electrons flow to the front of the medium and, without this exchange, stay there as a charge
// at rest (-div P < 0) that neutralizes the ions of the particles but has no temperature, pressure or collisions.
// Which nodes: rho = <-div P> over one laser period (the oscillating surface charge of the laser averages out) + led, the
// electrons already exchanged at this node counted at the nearest node; the smooth deposit of the particles would leave a
// remainder at the node that is emitted again and again.
//   out: rho < 0 where the markers have less than return_density of electrons (or none at a neighbouring current node). Pairs of
//        total weight wr = return_density dV / (markers per cell); one standard deviation of the noise of the particles, wr
//        sqrt(markers per cell), is left where there are markers, so that noise is not turned into a steady exchange.
//        The energy comes from the markers around the node by their electron heat (linear weights, twice smoothed: two to three
//        cells), at most half of it. The pair has no net momentum.
//   in:  rho > 0 in cells with at least return_density of marker electrons: PIC electrons below 3/2 T_e in the frame of the markers.
//        The charge of a node goes half to each of its cells in y (and z), so every electron belongs to one cell of one rank.
// qs takes minus the deposited charge of the electrons out and plus that of the electrons in: the total charge does not change.
bool Hybrid::return_electrons(const Domain& d, Comm& comm, Medium& M, Species& e, long step, double dtm, bool now) {
    if (qm.size() == 0) {
        qm.resize(d); qm.fill(0);
        M.qs.resize(d); M.qs.fill(0);
        led.assign(qm.host().size(), 0.0);
        tqm = 0; nqm = 0;
    }
    comm.exchange(d, {&M.P[0], &M.P[1], &M.P[2]});
    {
        const FV P0 = M.P[0].view(), P1 = M.P[1].view(), P2 = M.P[2].view(), R = qm.view();
        const double ix = 1.0 / d.h[0], iy = 1.0 / d.h[1], iz = 1.0 / d.h[2];
        const bool flat = d.flat;
        for_owned(d, [=] HD(int i, int j, int k) {
            double rho = -(P0(i + 1, j, k) - P0(i, j, k)) * ix - (P1(i, j, k) - P1(i, j - 1, k)) * iy;
            if (!flat) rho -= (P2(i, j, k) - P2(i, j, k - 1)) * iz;
            R(i, j, k) += rho;
        });
    }
    tqm += dtm; ++nqm;
    if (!now && tqm < 2 * M_PI) return false;          // one period of the laser (time in 1 / omega0)
    const double dV = d.cell_volume(), iv = 1.0 / dV, thr = cfg.return_density;
    const int npc = std::max(1, cfg.ppc[0] * cfg.ppc[1] * (d.flat ? 1 : cfg.ppc[2]));
    const double wr = thr * dV / npc, noise = wr * std::sqrt(double(npc));
    Host H = get(*this);
    const size_t n = H.x.size();
    std::vector<double> rho = qm.host();
    for (double& v : rho) v /= nqm;
    // the markers' electrons and their heat 3/2 Z w T_e at the charge positions; smoothed for the payment
    deposit(d, comm, H, 3, sa, [&](size_t p) { return H.zb[p] * H.w[p]; });
    deposit(d, comm, H, 3, sb, [&](size_t p) { return 1.5 * H.zb[p] * H.w[p] * H.te[p]; });
    const std::vector<double> ne = sa.host();
    const int na = d.flat ? 2 : 3;
    auto smooth = [&](Field& F) {                      // (1, 2, 1) / 4 twice along every axis: symmetric, so also its own adjoint
        for (int pass = 0; pass < 2; ++pass)
            for (int a = 0; a < na; ++a) {
                const std::vector<double> v = F.host();
                std::vector<double> o(v.size(), 0.0);
                const int di = a == 0, dj = a == 1, dk = a == 2;
                for (int k = 0; k < (d.flat ? 1 : d.n[2]); ++k)
                    for (int j = 0; j < d.n[1]; ++j)
                        for (int i = 0; i < d.n[0]; ++i)
                            o[F.idx(i, j, k)] = 0.5 * v[F.idx(i, j, k)] + 0.25 * (v[F.idx(i - di, j - dj, k - dk)] + v[F.idx(i + di, j + dj, k + dk)]);
                F.upload(o);
                comm.exchange(d, {&F});
            }
    };
    smooth(sa); smooth(sb);
    const std::vector<double> ns = sa.host(), hs = sb.host();
    comm.exchange(d, {&M.wp2[0], &M.wp2[1], &M.wp2[2]});
    const std::vector<double> w0 = M.wp2[0].host(), w1 = M.wp2[1].host(), w2 = M.wp2[2].host();
    double loc[5] = {0, 0, 0, 0, 0};                   // sum w out, in; energy out, in; left at the front
    std::vector<double> he[Species::NC], pay(rho.size(), 0.0);
    std::vector<long long> ide;
    for (int k = 0; k < (d.flat ? 1 : d.n[2]); ++k)
        for (int j = 0; j < d.n[1]; ++j)
            for (int i = 0; i < d.n[0]; ++i) {
                const size_t ix = sa.idx(i, j, k);
                bool edge = ne[ix] * iv < thr || w0[ix] == 0 || w0[sa.idx(i + 1, j, k)] == 0 || w1[ix] == 0 || w1[sa.idx(i, j - 1, k)] == 0;
                if (!d.flat) edge = edge || w2[ix] == 0 || w2[sa.idx(i, j, k - 1)] == 0;
                const double q = -(rho[ix] + led[ix]) * dV;    // electrons (sum w) at rest on this node
                if (!edge || !(q > 0)) continue;
                const long np = long(std::floor((q - (ne[ix] > 0 ? noise : 0.0)) / wr));
                if (np > 0) {
                    const long gi = d.off[0] + i, gj = d.off[1] + j, gk = d.off[2] + k;
                    const unsigned long long key = mix64(seed ^ mix64(0x72657475ULL + 64ULL * (step + 1000003ULL * (gi + 1000003ULL * (gj + 1000003ULL * gk)))));
                    std::mt19937_64 g(key);
                    std::uniform_real_distribution<double> U(0.0, 1.0);
                    std::normal_distribution<double> G(0.0, 1.0);
                    const double T = ns[ix] > 0 ? std::min(hs[ix] / (1.5 * ns[ix]), 0.25 * hs[ix] / (np * wr)) : 0.0;
                    std::vector<double> s(size_t(3 * np));
                    double E = 0;
                    auto energy = [&]() {
                        E = 0;
                        for (long t = 0; t < np; ++t) {
                            const double u2 = s[3 * t] * s[3 * t] + s[3 * t + 1] * s[3 * t + 1] + s[3 * t + 2] * s[3 * t + 2];
                            E += wr * e.m * u2 / (std::sqrt(1 + u2) + 1);   // gamma - 1
                        }
                    };
                    const double st = std::sqrt(T / e.m);
                    for (double& v : s) v = st * G(g);
                    energy();
                    if (E > 0.5 * hs[ix]) {            // (gamma - 1 grows at most as u^2: the energy stays below the half)
                        const double f = std::sqrt(0.5 * hs[ix] / E);
                        for (double& v : s) v *= f;
                        energy();
                    }
                    pay[ix] = E > 0 ? E / hs[ix] : 0.0;
                    for (long t = 0; t < np; ++t) {
                        const double x = d.lo(0) + (i + U(g)) * d.h[0], y = d.lo(1) + (j - 0.5 + U(g)) * d.h[1];
                        const double z = d.lo(2) + (d.flat ? 0.5 : k - 0.5 + U(g)) * d.h[2];
                        for (int sg = -1; sg <= 1; sg += 2) {
                            const double v[Species::NC] = {x, y, z, sg * s[3 * t], sg * s[3 * t + 1], sg * s[3 * t + 2], 0.5 * wr};
                            for (int r = 0; r < Species::NC; ++r) he[r].push_back(v[r]);
                            ide.push_back((long long)(mix64(key ^ mix64(0x1dULL + 2ULL * t + (sg > 0))) | 1ULL));
                        }
                    }
                    led[ix] += np * wr * iv;
                    loc[0] += np * wr; loc[2] += E;
                }
                loc[4] += q - std::max(0L, np) * wr;
            }
    // the markers pay: each loses the fraction sum_node S (smoothed pay) of its electron heat; the sum over the markers is the energy out
    sa.upload(pay);
    comm.exchange(d, {&sa});
    smooth(sa);
    {
        const std::vector<double> f = sa.host();
        double paid = 0;
        for (size_t p = 0; p < n; ++p) {
            const double r[3] = {H.x[p], H.y[p], H.z[p]};
            Nodes N;
            nodes(d, 3, r, N);
            double s = 0;
            each(N, d.flat, [&](int i, int j, int k, double w) { s += w * f[sa.idx(i, j, k)]; });
            paid += 1.5 * H.zb[p] * H.w[p] * H.te[p] * s;
            H.te[p] *= 1 - s;
        }
        loc[2] = paid;                                 // what the markers gave (= the energy of the new electrons to round-off)
    }
    // in: the PIC electrons that have cooled inside the dense plasma
    std::vector<int> perm, gone;
    std::vector<double> ab[Species::NC];
    std::vector<double> dl(led.size(), 0.0);
    {
        std::vector<double> bud(rho.size());
        for (size_t q = 0; q < bud.size(); ++q) bud[q] = std::max(0.0, rho[q] + led[q]);
        sb.upload(bud);
        comm.exchange(d, {&sb});
        bud = sb.host();
        const int nx = d.n[0], ny = d.n[1], nz = d.flat ? 1 : d.n[2], sub = d.flat ? 2 : 4;   // the parts of a cell (halves in y, z)
        const size_t nc = size_t(nx) * ny * nz;
        auto cell = [&](double x, double y, double z, int& part, int c[3]) -> long {
            const double fy = (y - d.lo(1)) / d.h[1], fz = (z - d.lo(2)) / d.h[2];
            const int i = int(std::floor((x - d.lo(0)) / d.h[0])), j = int(std::floor(fy)), k = d.flat ? 0 : int(std::floor(fz));
            if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) return -1;
            const int hy = fy - j >= 0.5, hz = !d.flat && fz - k >= 0.5;
            part = hy + 2 * hz;
            c[0] = i; c[1] = j + hy; c[2] = k + hz;    // the nearest charge node
            return long(i) + long(nx) * (j + long(ny) * k);
        };
        std::vector<double> sz(nc, 0.0), szt(nc, 0.0), sm(nc, 0.0), smv(3 * nc, 0.0), cP(3 * nc, 0.0), cE(nc, 0.0);
        std::vector<long> mc(n);
        int part, c[3];
        for (size_t p = 0; p < n; ++p) {
            const long q = mc[p] = cell(H.x[p], H.y[p], H.z[p], part, c);
            if (q < 0) continue;
            const double ze = H.zb[p] * H.w[p], m = H.w[p] * (H.M[p] + H.zb[p]);
            sz[q] += ze; szt[q] += ze * H.te[p]; sm[q] += m;
            smv[3 * q] += m * H.vx[p]; smv[3 * q + 1] += m * H.vy[p]; smv[3 * q + 2] += m * H.vz[p];
        }
        const size_t np = e.size();
        const std::vector<double> X = e.get(Species::X), Y = e.get(Species::Y), Z = e.get(Species::Z), W = e.get(Species::W);
        const std::vector<double> UX = e.get(Species::UX), UY = e.get(Species::UY), UZ = e.get(Species::UZ);
        std::vector<long long> id;
        if (e.slot("id") >= 0) { assign_ids(e, pic_e); id = e.get_as<long long>(e.slot("id")); }
        struct Cand { long key; unsigned long long h; int p; size_t node; };
        std::vector<Cand> cand;
        for (size_t p = 0; p < np; ++p) {
            const long q = cell(X[p], Y[p], Z[p], part, c);
            if (q < 0 || !(sz[q] * iv >= thr)) continue;
            const size_t node = sb.idx(c[0], c[1], c[2]);
            if (!(bud[node] > 0)) continue;
            const double u[3] = {UX[p] - smv[3 * q] / sm[q], UY[p] - smv[3 * q + 1] / sm[q], UZ[p] - smv[3 * q + 2] / sm[q]};
            const double u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
            if (e.m * u2 / (std::sqrt(1 + u2) + 1) > 1.5 * szt[q] / sz[q]) continue;
            cand.push_back({q * sub + part, mix64((unsigned long long)(id.empty() ? (long long)p : id[p]) ^ mix64((unsigned long long)step)), int(p), node});
        }
        std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.key != b.key ? a.key < b.key : a.h != b.h ? a.h < b.h : a.p < b.p; });
        std::vector<char> out(np, 0);
        long key = -1;
        double left = 0;
        for (const Cand& a : cand) {
            if (a.key != key) { key = a.key; left = bud[a.node] * dV / sub; }
            const size_t p = size_t(a.p), q = size_t(a.key / sub);
            if (W[p] > left) continue;
            left -= W[p];
            out[p] = 1;
            const double u2 = UX[p] * UX[p] + UY[p] * UY[p] + UZ[p] * UZ[p], en = W[p] * e.m * u2 / (std::sqrt(1 + u2) + 1);
            cP[3 * q] += W[p] * e.m * UX[p]; cP[3 * q + 1] += W[p] * e.m * UY[p]; cP[3 * q + 2] += W[p] * e.m * UZ[p];
            cE[q] += en;
            dl[a.node] -= W[p] * iv;
            loc[1] += W[p]; loc[3] += en;
            const double v[Species::NC] = {X[p], Y[p], Z[p], UX[p], UY[p], UZ[p], -W[p]};
            for (int r = 0; r < Species::NC; ++r) ab[r].push_back(v[r]);
        }
        for (size_t p = 0; p < np; ++p) (out[p] ? gone : perm).push_back(int(p));
        for (size_t p = 0; p < n; ++p) {
            const long q = mc[p];
            if (q < 0 || !(cE[q] > 0)) continue;
            double vp = 0, p2 = 0;
            for (int a = 0; a < 3; ++a) { vp += smv[3 * q + a] / sm[q] * cP[3 * q + a]; p2 += cP[3 * q + a] * cP[3 * q + a]; }
            H.te[p] += (cE[q] - vp - p2 / (2 * sm[q])) / (1.5 * sz[q]);
            H.vx[p] += cP[3 * q] / sm[q]; H.vy[p] += cP[3 * q + 1] / sm[q]; H.vz[p] += cP[3 * q + 2] / sm[q];
        }
        sb.upload(dl);
        comm.add_guards(d, {&sb});
        dl = sb.host();
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) led[sb.idx(i, j, k)] += dl[sb.idx(i, j, k)];
    }
    put(*this, H);
    // the charge that moved between the particles and the medium, with the deposit of the run
    Species mv;
    mv.q = e.q; mv.m = e.m;
    mv.append(he);
    mv.append(ab);
    rm.fill(0);
    if (mv.size() > 0) deposit_rho(mv, rm, d, order);
    comm.add_guards(d, {&rm});
    {
        const FV Q = M.qs.view(), R = rm.view();
        for_owned(d, [=] HD(int i, int j, int k) { Q(i, j, k) -= R(i, j, k); });
    }
    if (!gone.empty()) {
        const size_t left = perm.size();
        perm.insert(perm.end(), gone.begin(), gone.end());
        e.permute(perm);
        e.resize(left);
    }
    if (!ide.empty()) {
        const size_t first = e.size();
        e.append(he);
        if (const int sl = e.slot("id"); sl >= 0) {
            std::vector<long long> id = e.get_as<long long>(sl);
            for (size_t q = 0; q < ide.size(); ++q) id[first + q] = ide[q];
            e.set_as<long long>(sl, id);
        }
    }
    comm.allreduce_sum(loc, 5);
    ret_out += loc[0]; ret_in += loc[1]; ret_eout += loc[2]; ret_ein += loc[3]; ret_left = loc[4];
    qm.fill(0);
    tqm = 0; nqm = 0;
    return true;
}

namespace {
class HybridOp : public Operator {
public:
    const char* name() const override { return "hybrid"; }
    Stage stage() const override { return Stage::Migrate; }
    void apply(Simulation& s) override {
        Hybrid& H = *s.hybrid;
        if (s.held) return;                            // held start: the markers rest and are not heated (held_start.cpp)
        H.accumulate(s.dom, s.comm, *s.medium, *s.fields);
        if (H.nacc >= H.cfg.every) {
            std::vector<Species*> pic;
            for (Species& sp : s.species) pic.push_back(&sp);
            // the collisions (and impact ionization) with the PIC particles go by owned cell: particles the push took across a
            // rank boundary or a periodic edge would be outside every owned cell until the Migrate stage and miss the marker
            // step (a fraction ~ v dt / L of the rank's slab; 3.9 % slower beam slowing in FT2, decision 143). Migrate them
            // first; the Migrate stage then finds nothing more to move.
            if (H.cfg.collisions && !s.species.empty()) migrate(pic, s.dom, s.comm);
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
    double rg[7];
    hybrid_regime(s, rg);                             // collective (decision 143)
    if (!root) return;
    if (!s.hybrid_f) {
        bool fresh;
        s.hybrid_f = open_log(s.cfg.dir + "/hybrid.txt", s.restart_step, fresh);
        if (fresh)
            std::fprintf(s.hybrid_f, "# step  t  markers  kinetic  thermal  heat  rebuild  px  py  pz  "
                                     "W_field+W_kin+K_medium+kinetic+thermal+pending_heat+rebuild+ionization_energy  marker_steps  collision_px  collision_py  collision_pz  collision_energy  collision_deficit  "
                                     "converted  converted_ions  converted_energy  conversion_error  force_work  pressure_work  lost_px  lost_py  lost_pz  "
                                     "impulse_px  impulse_py  impulse_pz  ionizations  ionizations_pic  ionization_energy  ionization_deficit  recombinations  equilibration  "
                                     "max_vd_cs  max_vd_vte  max_hall  frac_vd_cs  frac_vd_vte  frac_hall  ei_heat  conducted_heat  electrons_out  electrons_in  electrons_out_energy  electrons_in_energy  electrons_left\n");
    }
    const double pend = s.medium->dissipated - H.heat;
    s.energy_all = wtot + K + v[0] + v[1] + pend + H.rebuild + H.ion_energy;
    std::fprintf(s.hybrid_f, "%ld %.6e %.0f %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %ld %.12e %.12e %.12e %.12e %.12e %.0f %.12e %.12e %.12e"
                             " %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.12e %.6e %.6e %.6e %.6e %.6e %.6e %.12e %.12e %.12e %.12e %.12e %.12e %.6e\n", s.istep, s.t, v[5], v[0], v[1], H.heat,
                 H.rebuild, v[2], v[3], v[4], wtot + K + v[0] + v[1] + pend + H.rebuild + H.ion_energy, H.msteps, H.coll_impulse[0], H.coll_impulse[1],
                 H.coll_impulse[2], H.coll_energy, H.coll_deficit, H.conv_count, H.conv_weight, H.conv_energy, H.conv_error,
                 H.work_force, H.work_pressure, H.lost[0], H.lost[1], H.lost[2], H.impulse[0], H.impulse[1], H.impulse[2],
                 H.ion_count, H.ion_count_pic, H.ion_energy, H.ion_deficit, H.rec_count, H.equil_energy, rg[0], rg[1], rg[2], rg[3], rg[4], rg[5],
                 H.ei_energy, H.cond_energy, H.ret_out, H.ret_in, H.ret_eout, H.ret_ein, H.ret_left);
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
    std::vector<double> a(size_t(6) * nx, 0.0);
    {
        const Host h = get(H);
        for (size_t p = 0; p < h.x.size(); ++p) {
            const int i = int(std::floor(h.x[p] / d.h[0]));
            if (i < 0 || i >= nx) continue;
            const double w = h.w[p], ze = h.zb[p] * w, m = w * (h.M[p] + h.zb[p]);
            a[6 * size_t(i)] += w; a[6 * size_t(i) + 1] += ze; a[6 * size_t(i) + 2] += ze * h.te[p];
            a[6 * size_t(i) + 3] += w * h.ti[p]; a[6 * size_t(i) + 4] += m * h.vx[p]; a[6 * size_t(i) + 5] += m;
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
        const double* b = &a[6 * size_t(i)];
        if (!(b[0] > 0)) continue;
        const double mass = b[5];
        std::fprintf(H.prof, "%.9e %.9e %.9e %.9e %.9e %.9e\n", (i + 0.5) * d.h[0], b[1] / V, b[0] / V, b[2] / b[1] * mc2, b[3] / b[0] * mc2,
                     b[4] / mass);
    }
    std::fflush(H.prof);
}
