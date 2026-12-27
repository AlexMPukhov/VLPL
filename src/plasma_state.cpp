// Plasma state from a file (plasma_state.hpp, docs/specs/plasma_state.md, decision 130).
#include "plasma_state.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include "deck.hpp"
#include "h5.hpp"
#include "openpmd.hpp"
#include "sim.hpp"

namespace {

const double c_si = 299792458.0, e_si = 1.602176634e-19, me_si = 9.1093837015e-31, eps0 = 8.8541878128e-12;
const double K_per_eV = 11604.518, mc2_eV = 510998.95;

double nc_si(double lambda0) {                         // critical density [m^-3]
    const double w = 2 * M_PI * c_si / lambda0;
    return eps0 * me_si * w * w / (e_si * e_si);
}

// The geometry of the file: data axes (labels in data order) with the coordinates of the points in code units.
struct Grid {
    std::vector<char> lab;                             // 'z', 'r', 'x', 'y' per data dimension
    std::vector<std::vector<double>> x;                // coordinates per data dimension (code units, file frame)
    int dim(char c) const {
        for (size_t k = 0; k < lab.size(); ++k) if (lab[k] == c) return int(k);
        return -1;
    }
};

}  // namespace

// One record on the block of this rank: values over [lo, lo + n) per data dimension (C order), in code units.
struct PlasmaStateData {
    Grid g;
    bool empty = true;                                 // the box of this rank lies outside the file grid
    std::vector<size_t> lo, n;
    std::vector<std::vector<double>> dens, zbar;       // per deck ion species (the order of ions)
    std::vector<double> te, ti, v[3];                  // v: the run's momentum axes (RZ: z, r; Cart3D: x, y, z)
    std::vector<size_t> ions;                          // deck indices of the ion species, their element charge, mass
    std::vector<int> zmax;
    std::vector<std::string> fname;                    // name in the file
    size_t electrons = size_t(-1);
    // statistics per deck species (local sums): macro-particles, weight loaded and removed (code units: n_c k0^-3)
    std::vector<double> nmacro, wload, wcut, whyb;   // whyb: the weight left to the hybrid markers (above the switch)
};

int plasma_state_charges(double zbar, int zmax, bool round, int z[2], double frac[2]) {
    if (!(zbar > 0)) zbar = 0;                         // also NaN
    if (zbar > zmax) zbar = zmax;
    if (round) { z[0] = int(std::floor(zbar + 0.5)); frac[0] = 1; return 1; }
    const double fl = std::floor(zbar), f = zbar - fl;
    z[0] = int(fl); frac[0] = 1 - f;
    if (f < 1e-12) { frac[0] = 1; return 1; }
    if (f > 1 - 1e-12) { z[0] = int(fl) + 1; frac[0] = 1; return 1; }
    z[1] = int(fl) + 1; frac[1] = f;
    return 2;
}

bool plasma_state_ion(const SpeciesConfig& s) { return !s.pstate.empty() && s.pstate != "electrons"; }

#ifdef RIP_HDF5
namespace {

struct File {
    h5::Id f, meshes, it;           // it: the iteration group
    std::string itname;
};

std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (const auto& x : v) s += (s.empty() ? "" : ", ") + x;
    return s;
}

File open_state(const PlasmaStateConfig& P) {
    File F;
    F.f = h5::open_file(P.path);
    std::string base = h5::has_attr(F.f, "basePath") ? h5::attr_string(F.f, "basePath") : "/data/%T/";
    std::string mp = h5::has_attr(F.f, "meshesPath") ? h5::attr_string(F.f, "meshesPath") : "meshes/";
    const size_t t = base.find("%T");
    if (t == std::string::npos) throw std::runtime_error(P.path + ": basePath without %T");
    const std::string data = base.substr(0, t);
    if (!h5::exists(F.f, data)) throw std::runtime_error(P.path + ": no group " + data + " (not an openPMD file?)");
    h5::Id d = h5::open_group(F.f, data);
    std::vector<std::string> its = h5::children(d);
    if (its.empty()) throw std::runtime_error(P.path + ": no iteration");
    std::sort(its.begin(), its.end(), [](const std::string& a, const std::string& b) { return std::stol(a) < std::stol(b); });
    if (P.iteration >= 0) {
        F.itname = std::to_string(P.iteration);
        if (std::find(its.begin(), its.end(), F.itname) == its.end())
            throw std::runtime_error(P.path + ": no iteration " + F.itname + " (iterations: " + join(its) + ")");
    } else F.itname = its.front();
    F.meshes = h5::open_group(F.f, data + F.itname + base.substr(t + 2) + mp);
    F.it = h5::open_group(F.f, data + F.itname);
    return F;
}

std::vector<double> unit_dim(hid_t o) {
    std::vector<double> u = h5::has_attr(o, "unitDimension") ? h5::attr_vec<double>(o, "unitDimension") : std::vector<double>(7, 0.0);
    u.resize(7, 0.0);
    return u;
}

// The grid of a record (dataset or record group with components), in the run's code units (k0 [1/m])
Grid record_grid(hid_t rec, const std::string& name, double k0, std::vector<hsize_t>& dims, hid_t comp) {
    Grid g;
    const std::vector<std::string> lab = h5::attr_strings(rec, "axisLabels");
    std::vector<double> sp(lab.size(), 1.0), off(lab.size(), 0.0), pos(lab.size(), 0.0);
    if (h5::has_attr(rec, "gridSpacing")) sp = h5::attr_vec<double>(rec, "gridSpacing");
    if (h5::has_attr(rec, "gridGlobalOffset")) off = h5::attr_vec<double>(rec, "gridGlobalOffset");
    if (h5::has_attr(comp, "position")) pos = h5::attr_vec<double>(comp, "position");
    std::vector<std::string> gc(lab.size());
    if (h5::has_attr(rec, "gridCoordinates")) gc = h5::attr_strings(rec, "gridCoordinates");
    const double gu = h5::has_attr(rec, "gridUnitSI") ? h5::attr_num<double>(rec, "gridUnitSI") : 1.0;
    const bool F = h5::has_attr(rec, "dataOrder") && h5::attr_string(rec, "dataOrder") == "F";
    dims = h5::dims(comp);
    if (dims.size() != lab.size() || sp.size() != lab.size() || off.size() != lab.size() || gc.size() != lab.size())
        throw std::runtime_error("plasma_state: mesh " + name + ": axisLabels, gridSpacing, gridGlobalOffset and the dataset "
                                 "must have one entry per axis");
    for (size_t k = 0; k < lab.size(); ++k) {
        const size_t a = F ? lab.size() - 1 - k : k;      // data dimension k <-> attribute entry a
        const std::string& l = lab[a];
        if (l != "z" && l != "r" && l != "x" && l != "y")
            throw std::runtime_error("plasma_state: mesh " + name + ": axis label " + l + " (z, r, x, y)");
        g.lab.push_back(l[0]);
        std::vector<double> x(static_cast<size_t>(dims[k]));   // not x(size_t(dims[k])): nvcc parses that as a function declaration
        if (!gc[a].empty()) {                           // rectilinear: the absolute path of the coordinates of the points,
            h5::Id ds = h5::open_dataset(rec, gc[a]);   // relative to gridGlobalOffset (GEM-PIC-RZ docs/openpmd_rectilinear.md)
            if (h5::dims(ds) != std::vector<hsize_t>{hsize_t(x.size())})
                throw std::runtime_error("plasma_state: mesh " + name + ": " + gc[a] + " needs one value per point along " + l);
            h5::read<double>(ds, x.data(), {0}, {hsize_t(x.size())});
            for (double& v : x) v = (off[a] + v) * gu * k0;
        } else
            for (size_t j = 0; j < x.size(); ++j) x[j] = (off[a] + (double(j) + pos[a]) * sp[a]) * gu * k0;
        for (size_t j = 0; j < x.size(); ++j)
            if (!std::isfinite(x[j]) || (j > 0 && !(x[j] > x[j - 1])))
                throw std::runtime_error("plasma_state: mesh " + name + ": coordinates along " + l + " not strictly increasing");
        if (x.size() < 2) throw std::runtime_error("plasma_state: mesh " + name + ": at least 2 points along " + l);
        g.x.push_back(x);
    }
    return g;
}

}  // namespace
#endif

// ---- deck ----------------------------------------------------------------------------------------------------------

void plasma_state_from_deck(const Deck& d, Config& c, double k0) {
    std::vector<size_t> ps;
    for (size_t i = 0; i < c.species.size(); ++i) if (!c.species[i].pstate.empty()) ps.push_back(i);
    PlasmaStateConfig& P = c.pstate;
    if (!d.has_block("plasma_state")) {
        if (!ps.empty()) throw std::runtime_error("species " + c.species[ps[0]].name + ".plasma_state: needs the block plasma_state");
        if (!c.hybrid.pstate.empty()) throw std::runtime_error("hybrid.plasma_state: needs the block plasma_state");
        return;
    }
    if (ps.empty()) throw std::runtime_error("plasma_state: no species with plasma_state = <species in the file> | electrons");
    P.on = true;
    P.path = d.str("plasma_state", "file");
    P.iteration = d.integer("plasma_state", "iteration", -1);
    const std::string cs = d.str("plasma_state", "charge_states", "mix");
    if (cs != "mix" && cs != "round") throw std::runtime_error("plasma_state.charge_states: mix or round");
    P.round = cs == "round";
    P.min_density = d.num("plasma_state", "min_density", Kind::Density, 0.0);
    if (P.min_density < 0) throw std::runtime_error("plasma_state.min_density >= 0");
    P.hold = d.num("plasma_state", "hold", Kind::Time, 0.0) * c_si * k0;
    // origin: the run's axes (Cart3D x the laser axis = z of the file; RZ z)
    const char* ax = c.rz ? "z" : "xyz";
    for (int a = 0; a < (c.rz ? 1 : (c.flat ? 2 : 3)); ++a)
        P.origin[a] = d.num("plasma_state", std::string(1, ax[a]) + "_origin", Kind::Length, 0.0) * k0;
    if (c.rz && (d.has("plasma_state", "x_origin") || d.has("plasma_state", "y_origin")))
        throw std::runtime_error("plasma_state: in RZ only z_origin (the file's r is the radius)");
    if (c.flat && d.has("plasma_state", "z_origin")) throw std::runtime_error("plasma_state: cartesian2d has no z_origin");
    if (!hdf5_available()) throw std::runtime_error("plasma_state: needs a build with HDF5");
    if (c.window.enabled) throw std::runtime_error("plasma_state: not with a moving window (the entering cells are not in the file block)");
    if (d.has_block("boost")) throw std::runtime_error("plasma_state: not in the boosted frame");
    const SpeciesConfig& s0 = c.species[ps[0]];
    int ne = 0, ni = 0;
    for (size_t i : ps) {
        const SpeciesConfig& s = c.species[i];
        if (s.pstate == "electrons") {
            ++ne;
            if (s.q != -1 || s.m != 1 || s.ion.on || s.ion.states)
                throw std::runtime_error("species " + s.name + ": plasma_state = electrons needs charge = -1, mass = 1");
        } else ++ni;
        if (s.t_start > 0 || s.self_field || !s.density_fn.empty())
            throw std::runtime_error("species " + s.name + ": plasma_state not with t_start, self_field, density_function");
        for (int a = 0; a < 3; ++a)
            if (s.ppc[a] != s0.ppc[a] || s.rmin[a] != s0.rmin[a] || s.rmax[a] != s0.rmax[a])
                throw std::runtime_error("species " + s.name + ": all plasma_state species need the same ppc and bounds as " + s0.name +
                                         " (they are loaded at the same points, so that every point is neutral)");
        for (const SpeciesConfig& o : c.species)
            if (&o != &s && o.pstate == s.pstate) throw std::runtime_error("plasma_state = " + s.pstate + ": in two species");
    }
    if (ne != 1 || ni < 1)
        throw std::runtime_error("plasma_state: one species with plasma_state = electrons and at least one ion species "
                                 "(plasma_state = <species in the file>, with element)");
    if (!c.hybrid.pstate.empty()) {                    // the markers take the dense part of this one ion species
        const SpeciesConfig* ion = nullptr;
        for (size_t i : ps) if (c.species[i].pstate == c.hybrid.pstate) ion = &c.species[i];
        if (!ion) throw std::runtime_error("hybrid.plasma_state = " + c.hybrid.pstate + ": no ion species with plasma_state = " + c.hybrid.pstate +
                                           " (it takes the plasma below the switch density)");
        // decision 140: every ion species of the plasma state is one kind of markers (block hybrid or hybrid_ions <name>): the
        // switch is on the sum over the species, so a species without its markers would lose its dense part
        for (size_t i : ps) {
            const SpeciesConfig& s = c.species[i];
            if (s.pstate == "electrons") continue;
            const HybridKindConfig* k = nullptr;
            for (const HybridKindConfig& kk : c.hybrid.kinds) if (kk.pstate == s.pstate) k = &kk;
            if (!k) throw std::runtime_error("plasma_state species " + s.name + " (" + s.pstate + "): no kind of hybrid markers takes its dense part "
                                             "(hybrid_ions <name> { plasma_state = " + s.pstate + ", element = ... })");
            if (s.ion.element != k->element)
                throw std::runtime_error((k->name == "hybrid" ? std::string("hybrid") : "hybrid_ions " + k->name) + ".element " + k->element +
                                         ": species " + s.name + " is " + s.ion.element);
        }
        for (const HybridKindConfig& kk : c.hybrid.kinds) {
            bool found = false;
            for (size_t i : ps) found = found || c.species[i].pstate == kk.pstate;
            if (!found) throw std::runtime_error("hybrid kind " + kk.name + ": no ion species with plasma_state = " + kk.pstate);
        }
        (void)ni; (void)ion;
    }
    plasma_state_check_hold(c);
#ifdef RIP_HDF5
    // the records exist and share one grid (checked on every rank: the file is opened, only attributes read)
    File F = open_state(P);
    Grid g0;
    std::vector<hsize_t> d0;
    bool first = true;
    auto check = [&](const std::string& name, bool group) {
        if (!h5::exists(F.meshes, name)) {
            std::vector<std::string> all = h5::children(F.meshes);
            throw std::runtime_error("plasma_state: " + P.path + " has no mesh " + name + " (meshes: " + join(all) + ")");
        }
        h5::Id rec = group ? h5::open_group(F.meshes, name) : h5::open_dataset(F.meshes, name);
        std::vector<hsize_t> dims;
        h5::Id comp = group ? h5::open_dataset(rec, h5::children(rec).at(0)) : h5::open_dataset(F.meshes, name);
        Grid g = record_grid(rec, name, k0, dims, comp);
        if (first) { g0 = g; d0 = dims; first = false; return; }
        bool same = g.lab == g0.lab && dims == d0;
        for (size_t k = 0; same && k < g.x.size(); ++k)
            for (size_t j = 0; same && j < g.x[k].size(); ++j) same = std::abs(g.x[k][j] - g0.x[k][j]) <= 1e-9 * (1 + std::abs(g0.x[k][j]));
        if (!same) throw std::runtime_error("plasma_state: mesh " + name + " is not on the grid of the others");
    };
    for (size_t i : ps) {
        const SpeciesConfig& s = c.species[i];
        if (s.pstate == "electrons") { check("T_e", false); continue; }
        check(s.pstate + "_density", false);
        check(s.pstate + "_charge_state", false);
        h5::Id r = h5::open_dataset(F.meshes, s.pstate + "_density");
        const std::string el = h5::has_attr(r, "element") ? h5::attr_string(r, "element") : "";
        if (!el.empty() && el != s.ion.element)
            throw std::runtime_error("species " + s.name + ": element " + s.ion.element + ", the file's " + s.pstate + " is " + el);
    }
    check("T_i", false);
    if (h5::exists(F.meshes, "velocity")) check("velocity", true);
    std::string want = c.rz ? "zr" : (c.flat ? "zx" : "zxy");
    std::string got(g0.lab.begin(), g0.lab.end());
    std::string gs = got;
    std::sort(gs.begin(), gs.end());
    std::sort(want.begin(), want.end());
    if (gs != want && gs != "z")
        throw std::runtime_error("plasma_state: the file's axes " + got + " do not fit the run (" +
                                 (c.rz ? "RZ: z, r" : c.flat ? "cartesian2d: z, x" : "Cart3D: z, x, y") + ", or z alone)");
#endif
}

void plasma_state_summary(FILE* f, const Config& c) {
    if (!c.pstate.on) return;
    const PlasmaStateConfig& P = c.pstate;
    std::fprintf(f, "  plasma state from %s%s: charge states %s, min_density %g n_c, origin (%g, %g, %g) k0^-1\n", P.path.c_str(),
                 P.iteration >= 0 ? (" iteration " + std::to_string(P.iteration)).c_str() : "", P.round ? "round" : "mix",
                 P.min_density, P.origin[0], P.origin[1], P.origin[2]);
    if (P.hold > 0)
        std::fprintf(f, "    held start: the plasma is a medium at rest until t = %g (1/omega0); the time of the file is t = %g\n", P.hold, P.hold);
    for (const SpeciesConfig& s : c.species)
        if (!s.pstate.empty())
            std::fprintf(f, "    species %s <- %s%s\n", s.name.c_str(), s.pstate.c_str(),
                         s.pstate == "electrons" ? " (sum Z n_i of the ion species, T_e)" : " (density, charge state, T_i)");
}

void plasma_state_laser(const Deck& d, const Config& c, LaserConfig& L, const std::string& b, double k0) {
    const std::string w = b + ".envelope = plasma_state: ";
    if (!d.has_block("plasma_state")) throw std::runtime_error(w + "needs the block plasma_state (file)");
    if (L.tfsf_x >= 0 || L.antenna || d.has_block("boost"))
        throw std::runtime_error(w + "a laser through the entrance plane of a lab-frame run (no tfsf_x, antenna, boost)");
#ifndef RIP_HDF5
    (void)c; (void)k0;
    throw std::runtime_error(w + "needs a build with HDF5");
#else
    PlasmaStateConfig P;
    P.path = d.str("plasma_state", "file");
    P.iteration = d.integer("plasma_state", "iteration", -1);
    File F = open_state(P);
    if (!h5::exists(F.it, "laserHistory"))
        throw std::runtime_error(w + P.path + " has no group laserHistory (the converter writes it with --laser-input)");
    h5::Id g = h5::open_group(F.it, "laserHistory");
    h5::Id ts = h5::open_dataset(g, "time"), is = h5::open_dataset(g, "intensity");
    const std::vector<hsize_t> nt = h5::dims(ts);
    if (nt.size() != 1 || h5::dims(is) != nt || nt[0] < 2)
        throw std::runtime_error(w + "laserHistory/time and intensity: one-dimensional, same length, >= 2 points");
    std::vector<double> t(nt[0]), I(nt[0]);
    h5::read<double>(ts, t.data(), {0}, nt);
    h5::read<double>(is, I.data(), {0}, nt);
    const double ut = h5::has_attr(ts, "unitSI") ? h5::attr_num<double>(ts, "unitSI") : 1.0;
    const double ui = h5::has_attr(is, "unitSI") ? h5::attr_num<double>(is, "unitSI") : 1.0;
    double Imax = 0;
    size_t kmax = 0;
    for (size_t k = 0; k < I.size(); ++k) {
        I[k] *= ui;
        if (I[k] > Imax) { Imax = I[k]; kmax = k; }
    }
    const double Ipk = h5::has_attr(g, "peakIntensity") ? h5::attr_num<double>(g, "peakIntensity") : Imax;   // W/m^2
    if (!(Ipk > 0)) throw std::runtime_error(w + "peak intensity of the file <= 0");
    if (h5::has_attr(g, "wavelength")) {
        const double lam = h5::attr_num<double>(g, "wavelength");
        if (std::abs(lam - c.lambda0) > 1e-6 * c.lambda0)
            throw std::runtime_error(w + "wavelength of the file " + std::to_string(lam * 1e6) + " um, of the run (grid.lambda0) " +
                                     std::to_string(c.lambda0 * 1e6) + " um");
    }
    std::vector<double> tc(t.size()), lf(t.size());
    for (size_t k = 0; k < t.size(); ++k) {
        tc[k] = t[k] * ut * c_si * k0;                 // s -> 1/omega0 (k0 in 1/m)
        lf[k] = std::log(std::max(I[k] / Ipk, 1e-300));
    }
    const double hold = d.num("plasma_state", "hold", Kind::Time, 0.0) * c_si * k0;
    const double t_cut = tc[0];
    if (hold > 0) for (double& x : tc) x += hold;      // held start: the time of the cut is t = hold; the wave before it: below
    L.env_peak = tc[kmax];
    if (!d.has(b, "a0")) {                             // linear polarization: I = eps0 c E0^2 / 2, a0 = e E0 / (m c omega)
        const double E0 = std::sqrt(2 * Ipk / (eps0 * c_si)), om = 2 * M_PI * c_si / c.lambda0;
        L.a0 = e_si * E0 / (me_si * c_si * om);
    }
    if (!d.has(b, "waist")) {
        if (!h5::has_attr(g, "waist")) throw std::runtime_error(w + "the file has no waist (not a Gaussian beam): give " + b + ".waist");
        L.w0 = h5::attr_num<double>(g, "waist") * k0;
    }
    if (c.rz) L.w0z = L.w0;
    else if (!c.flat && !d.has(b, "waist_z")) L.w0z = L.w0;   // Cart3D: round unless waist_z is given
    if (!d.has(b, "focus")) {                          // best focus of the hydro beam, on the run's laser axis
        const double f = h5::has_attr(g, "focus") ? h5::attr_num<double>(g, "focus") : 0.0;
        L.xf = f * k0 + d.num("plasma_state", c.rz ? "z_origin" : "x_origin", Kind::Length, 0.0) * k0;
    }
    L.tc = -L.xf;                                      // the table time is the time at the focus
    if (hold > 0) {                                    // the intensity of the cut before the cut, risen over HOLD_RAMP at the entrance
        const double a = std::max(0.0, L.xf), b0 = a + HOLD_RAMP;
        if (!(t_cut >= 0) || !(b0 < tc[0]))
            throw std::runtime_error("plasma_state.hold: longer than the way of the light from the left edge to the focus plus 10 laser periods");
        const double l0 = lf[0];
        tc.insert(tc.begin(), {a, b0});
        lf.insert(lf.begin(), {l0 - 18.420680743952367, l0});   // from 1e-8 of the intensity
    }
    laser_envelope_register(L, tc, lf);
    if (!(L.a0 > 0) || !(L.w0 > 0)) throw std::runtime_error(w + "a0 > 0 and waist > 0");
#endif
}

#ifndef RIP_HDF5
double plasma_state_load(Simulation&, size_t, long, int) { throw std::runtime_error("plasma_state: needs a build with HDF5"); }
bool plasma_state_hybrid_point(Simulation&, const double*, HybridPoint&) { throw std::runtime_error("plasma_state: needs a build with HDF5"); }
void plasma_state_finish(Simulation&) {}
#else

// ---- the block of this rank ------------------------------------------------------------------------------------------

namespace {

// The run point (code units; RZ: z, r) in the file's coordinates per data dimension
struct Map {
    bool rz;
    double o[3];
    const Grid* g;
    // run point p: Cart3D (x, y, z), RZ (z, r)
    void file_point(const double* p, double* q) const {
        for (size_t k = 0; k < g->lab.size(); ++k) {
            const char l = g->lab[k];
            q[k] = l == 'z' ? p[0] - o[0] : l == 'r' ? p[1] : l == 'x' ? p[1] - o[1] : p[2] - o[2];
        }
    }
};

// Multilinear stencil at the file point q: up to 8 (index into the block, weight); false outside the grid
struct Stencil {
    size_t idx[8];
    double w[8];
    int n = 0;
};
bool stencil(const PlasmaStateData& D, const double* q, Stencil& S) {
    if (D.empty) return false;
    const size_t na = D.g.lab.size();
    size_t i0[3];
    double t[3];
    for (size_t k = 0; k < na; ++k) {
        const std::vector<double>& x = D.g.x[k];
        double c = q[k];
        if (D.g.lab[k] == 'r' && c < x.front()) c = x.front();          // inside the first radius: its values
        if (!(c >= x.front() && c <= x.back())) return false;            // outside: zero
        size_t j = size_t(std::upper_bound(x.begin(), x.end(), c) - x.begin());
        j = j == 0 ? 0 : j - 1;
        if (j >= x.size() - 1) j = x.size() - 2;
        if (j < D.lo[k] || j + 1 >= D.lo[k] + D.n[k]) return false;      // not in the block (cannot happen inside the box)
        i0[k] = j - D.lo[k];
        t[k] = (c - x[j]) / (x[j + 1] - x[j]);
    }
    S.n = 1 << na;
    for (int m = 0; m < S.n; ++m) {
        size_t id = 0;
        double w = 1;
        for (size_t k = 0; k < na; ++k) {
            const int b = (m >> k) & 1;
            id = id * D.n[k] + i0[k] + size_t(b);
            w *= b ? t[k] : 1 - t[k];
        }
        S.idx[m] = id; S.w[m] = w;
    }
    return true;
}
double at(const std::vector<double>& v, const Stencil& S) {
    if (v.empty()) return 0;
    double s = 0;
    for (int m = 0; m < S.n; ++m) s += S.w[m] * v[S.idx[m]];
    return s;
}

std::unique_ptr<PlasmaStateData> read_block(Simulation& sim) {
    const Config& c = sim.cfg;
    const PlasmaStateConfig& P = c.pstate;
    const Domain& dom = sim.dom;
    const double k0 = 2 * M_PI / c.lambda0;
    auto D = std::make_unique<PlasmaStateData>();
    for (size_t i = 0; i < c.species.size(); ++i) {
        if (c.species[i].pstate.empty()) continue;
        if (c.species[i].pstate == "electrons") { D->electrons = i; continue; }
        D->ions.push_back(i);
        D->zmax.push_back(c.species[i].ion.zmax);
        D->fname.push_back(c.species[i].pstate);
    }
    D->nmacro.assign(c.species.size(), 0.0); D->wload.assign(c.species.size(), 0.0); D->wcut.assign(c.species.size(), 0.0);
    D->whyb.assign(c.species.size(), 0.0);
    File F = open_state(P);
    const std::string first = D->fname[0] + "_density";
    std::vector<hsize_t> dims;
    {
        h5::Id rec = h5::open_dataset(F.meshes, first);
        D->g = record_grid(rec, first, k0, dims, rec);
    }
    const size_t na = D->g.lab.size();
    // the box of this rank in the file frame, one point beyond on each side
    double lo[3], hi[3];
    if (c.rz) { lo[0] = dom.lo(0); hi[0] = dom.hi(0); lo[1] = 0; hi[1] = sim.rz->grid().R(); lo[2] = hi[2] = 0; }
    else for (int a = 0; a < 3; ++a) { lo[a] = dom.lo(a); hi[a] = dom.hi(a); }
    D->lo.resize(na); D->n.resize(na);
    D->empty = false;
    for (size_t k = 0; k < na; ++k) {
        const char l = D->g.lab[k];
        const int a = l == 'z' ? 0 : l == 'y' ? 2 : 1;
        const double sh = l == 'r' ? 0.0 : P.origin[a];
        const double a0 = lo[a] - sh, a1 = hi[a] - sh;
        const std::vector<double>& x = D->g.x[k];
        if (a1 < x.front() || a0 > x.back()) { D->empty = true; break; }
        size_t i0 = size_t(std::upper_bound(x.begin(), x.end(), a0) - x.begin());
        i0 = i0 == 0 ? 0 : i0 - 1;
        size_t i1 = size_t(std::lower_bound(x.begin(), x.end(), a1) - x.begin());
        if (i1 >= x.size()) i1 = x.size() - 1;
        if (l == 'r') i0 = 0;
        if (i1 < i0 + 1) i1 = std::min(x.size() - 1, i0 + 1);
        if (i1 < i0 + 1) i0 = i1 - 1;
        D->lo[k] = i0; D->n[k] = i1 - i0 + 1;
    }
    if (D->empty) return D;
    std::vector<hsize_t> st(na), ct(na);
    size_t tot = 1;
    for (size_t k = 0; k < na; ++k) { st[k] = D->lo[k]; ct[k] = D->n[k]; tot *= D->n[k]; }
    auto read = [&](hid_t ds, double scale) {
        std::vector<double> v(tot);
        h5::read<double>(ds, v.data(), st, ct);
        const double u = (h5::has_attr(ds, "unitSI") ? h5::attr_num<double>(ds, "unitSI") : 1.0) * scale;
        for (double& x : v) {
            if (!std::isfinite(x)) throw std::runtime_error("plasma_state: a value of " + P.path + " is not finite");
            x *= u;
        }
        return v;
    };
    auto expect = [&](hid_t o, const std::string& name, std::vector<double> want) {
        std::vector<double> u = unit_dim(o);
        want.resize(7, 0.0);
        bool zero = true;
        for (double x : u) zero = zero && x == 0;
        if (!zero && u != want) throw std::runtime_error("plasma_state: mesh " + name + ": unitDimension does not fit");
    };
    const double nc = nc_si(c.lambda0);
    for (const std::string& f : D->fname) {
        h5::Id a = h5::open_dataset(F.meshes, f + "_density");
        expect(a, f + "_density", {-3});
        D->dens.push_back(read(a, 1 / nc));
        for (double x : D->dens.back()) if (x < 0) throw std::runtime_error("plasma_state: negative density in " + f + "_density");
        h5::Id z = h5::open_dataset(F.meshes, f + "_charge_state");
        D->zbar.push_back(read(z, 1.0));
    }
    const double tconv = 1.0 / (K_per_eV * mc2_eV);                     // K -> m_e c^2
    for (int e = 0; e < 2; ++e) {
        const std::string n = e ? "T_i" : "T_e";
        if (e == 0 && D->electrons == size_t(-1)) continue;
        h5::Id t = h5::open_dataset(F.meshes, n);
        std::vector<double> u = unit_dim(t);
        bool zero = true;
        for (double x : u) zero = zero && x == 0;
        if (!zero && u != std::vector<double>{0, 0, 0, 0, 1, 0, 0})
            throw std::runtime_error("plasma_state: " + n + ": unitDimension of a temperature (Theta) expected");
        (e ? D->ti : D->te) = read(t, zero ? 1 / mc2_eV : tconv);          // dimensionless: eV
    }
    if (h5::exists(F.meshes, "velocity")) {
        h5::Id g = h5::open_group(F.meshes, "velocity");
        expect(g, "velocity", {1, 0, -1});
        for (const std::string& comp : h5::children(g)) {
            if (comp.size() != 1) continue;
            const char l = comp[0];
            int a = l == 'z' ? 0 : l == 'y' ? 2 : 1;                       // RZ: r -> 1; Cart3D: x -> y (1), y -> z (2)
            if (c.rz && l != 'z' && l != 'r') continue;
            if (!c.rz && l == 'r') continue;
            h5::Id ds = h5::open_dataset(g, comp);
            D->v[a] = read(ds, 1 / c_si);
        }
    }
    return D;
}

// splitmix seed of a cell, as the loaders of sim.cpp / rz_sim.cpp
unsigned long long cell_seed(unsigned long seed, size_t index, long gi, long gj, long gk) {
    return mix64(seed ^ mix64(index + 1000003ULL * (gi + 1000003ULL * (gj + 1000003ULL * gk))));
}

// the charge states of the new particles into the attribute charge_state (a kernel: device memory on the GPU)
void set_charges(Species& s, size_t first, const std::vector<int>& z) {
    if (z.empty()) return;
    Buf<int> b;
    b.resize(z.size());
    b.from_host(z.data(), 0, z.size());
    const int* B = b.data();
    int* Z = s.ptr<int>(s.zslot);
    const long f = long(first);
    par_for(long(z.size()), [=] HD(long q) { Z[f + q] = B[q]; });
}

// the switch criterion of the hybrid markers: n_e = sum_s clamp(Zbar_s, 0, Z_nuc) n_s at the stencil (the mean of mix)
double ne_mean(const PlasmaStateData& D, const Stencil& S) {
    double ne = 0;
    for (size_t s = 0; s < D.ions.size(); ++s) {
        const double n = at(D.dens[s], S), z = std::min(std::max(at(D.zbar[s], S), 0.0), double(D.zmax[s]));
        if (n > 0) ne += n * z;
    }
    return ne;
}
bool hybrid_switch(const Config& c, const PlasmaStateData& D, const Stencil& S) {
    if (c.hybrid.pstate.empty()) return false;
    if (ne_mean(D, S) >= c.hybrid.switch_density) return true;
    if (!(c.hybrid.switch_atoms > 0)) return false;
    double ni = 0;                                     // hybrid.switch_atoms: dense matter whatever its charge state (Z = 0 too)
    for (size_t s = 0; s < D.ions.size(); ++s) { const double n = at(D.dens[s], S); if (n > 0) ni += n; }
    return ni >= c.hybrid.switch_atoms;
}

}  // namespace

bool plasma_state_hybrid_point(Simulation& sim, const double* p, HybridPoint& o) {
    if (!sim.pstate) sim.pstate = read_block(sim);
    const PlasmaStateData& D = *sim.pstate;
    const Config& c = sim.cfg;
    const Map M{c.rz, {c.pstate.origin[0], c.pstate.origin[1], c.pstate.origin[2]}, &D.g};
    double q[3];
    M.file_point(p, q);
    Stencil S;
    if (!stencil(D, q, S)) return false;
    if (!hybrid_switch(c, D, S)) {                     // held start: the plasma below the switch is markers too until the release
        const double ne = sim.held ? ne_mean(D, S) : 0.0;
        if (!(ne > 0) || ne < c.pstate.min_density) return false;
    }
    size_t s = 0;                                      // the file species of the kind asked for (decision 140)
    if (!c.hybrid.kinds.empty()) {
        const std::string& nm = c.hybrid.kinds.at(size_t(o.kind)).pstate;
        while (s < D.fname.size() && D.fname[s] != nm) ++s;
        if (s == D.fname.size()) throw std::runtime_error("hybrid: no ion species " + nm + " in the plasma state");
    }
    o.ni = std::max(0.0, at(D.dens[s], S));
    o.z = std::min(std::max(at(D.zbar[s], S), 0.0), double(D.zmax[s]));
    o.te = std::max(0.0, at(D.te, S));
    o.ti = std::max(0.0, at(D.ti, S));
    for (int a = 0; a < 3; ++a) o.v[a] = sim.held ? 0.0 : at(D.v[a], S);
    return true;
}

double plasma_state_load(Simulation& sim, size_t index, long gi0, int nx) {
    if (nx <= 0) return 0;
    if (!sim.pstate) sim.pstate = read_block(sim);
    PlasmaStateData& D = *sim.pstate;
    const Config& c = sim.cfg;
    const SpeciesConfig& sc = c.species[index];
    Species& sp = sim.species[index];
    const PlasmaStateConfig& P = c.pstate;
    const Domain& dom = sim.dom;
    const bool elec = index == D.electrons;
    int me = -1;                                       // this ion species in D
    for (size_t k = 0; k < D.ions.size(); ++k) if (D.ions[k] == index) me = int(k);
    if (!elec && me < 0) throw std::runtime_error("plasma_state: species " + sc.name + " not in the block");
    if (!elec && sp.zslot < 0) throw std::runtime_error("plasma_state: species " + sc.name + " has no charge_state attribute");
    const Map M{c.rz, {P.origin[0], P.origin[1], P.origin[2]}, &D.g};
    const double m = sc.m;
    std::vector<double> h[Species::NC];
    std::vector<int> zs;
    double fmax = 0;
    std::mt19937_64 rng;
    const int p0 = sc.ppc[0], p1 = sc.ppc[1], p2 = sc.ppc[2];
    std::vector<double> gx, gw;
    if (c.rz) gauss_legendre(p1, gx, gw);
    const int n1 = dom.n[1], n2 = c.rz ? 1 : dom.n[2];
    for (int k = 0; k < n2; ++k)
        for (int j = 0; j < n1; ++j)
            for (int i = 0; i < nx; ++i) {
                const long gi = gi0 + i, gj = dom.off[1] + j, gk = c.rz ? 0 : dom.off[2] + k;
                rng.seed(cell_seed(c.seed, index, gi, gj, gk));
                std::normal_distribution<double> g(0.0, 1.0);
                for (int cc = 0; cc < p2; ++cc)
                    for (int b = 0; b < p1; ++b)
                        for (int a = 0; a < p0; ++a) {
                            double p[3], vol, ph = 0, pos[3];
                            if (c.rz) {
                                const RadialGrid& rg = sim.rz->grid();
                                const double dr = rg.dn[size_t(j)], r = rg.r[size_t(j)] + gx[size_t(b)] * dr;
                                ph = 2 * M_PI * (cc + 0.5) / p2;
                                p[0] = (gi + (a + 0.5) / p0) * dom.h[0]; p[1] = r; p[2] = 0;
                                if (p[0] < sc.rmin[0] || p[0] >= sc.rmax[0] || r < sc.rmin[1] || r >= sc.rmax[1]) continue;
                                vol = 2 * M_PI * r * (dr * gw[size_t(b)]) * (dom.h[0] / p0) / p2;
                                pos[0] = p[0]; pos[1] = r * std::cos(ph); pos[2] = r * std::sin(ph);
                            } else {
                                p[0] = (gi + (a + 0.5) / p0) * dom.h[0];
                                p[1] = (gj + (b + 0.5) / p1) * dom.h[1];
                                p[2] = (gk + (cc + 0.5) / p2) * dom.h[2];
                                bool in = true;
                                for (int q = 0; q < 3; ++q) in = in && p[q] >= sc.rmin[q] && p[q] < sc.rmax[q];
                                if (!in) continue;
                                vol = dom.cell_volume() / (p0 * p1 * p2);
                                for (int q = 0; q < 3; ++q) pos[q] = p[q];
                            }
                            double q[3];
                            M.file_point(p, q);
                            Stencil S;
                            if (!stencil(D, q, S)) continue;
                            // the electron density of the point with the loaded charge states, and this species' density
                            double ne = 0, nme = 0;
                            int zz[2];
                            double fr[2];
                            int nz = 0;
                            for (size_t s = 0; s < D.ions.size(); ++s) {
                                const double n = at(D.dens[s], S);
                                if (!(n > 0)) continue;
                                int z2[2];
                                double f2[2];
                                const int k2 = plasma_state_charges(at(D.zbar[s], S), D.zmax[s], P.round, z2, f2);
                                for (int t = 0; t < k2; ++t) ne += n * f2[t] * z2[t];
                                if (int(s) == me) {
                                    nme = n; nz = k2;
                                    for (int t = 0; t < k2; ++t) { zz[t] = z2[t]; fr[t] = f2[t]; }
                                }
                            }
                            const double nown = elec ? ne : nme;
                            if (!(nown > 0)) continue;
                            if (hybrid_switch(c, D, S)) { D.whyb[index] += nown * vol; continue; }   // the hybrid markers' part
                            if (P.min_density > 0 && ne < P.min_density) { D.wcut[index] += nown * vol; continue; }
                            // momenta: the fluid u = gamma v and the thermal spread
                            double v[3] = {at(D.v[0], S), at(D.v[1], S), 0};
                            double uf[3];
                            if (c.rz) { uf[0] = v[0]; uf[1] = v[1] * std::cos(ph); uf[2] = v[1] * std::sin(ph); }
                            else { v[2] = at(D.v[2], S); for (int t = 0; t < 3; ++t) uf[t] = v[t]; }
                            const double v2 = uf[0] * uf[0] + uf[1] * uf[1] + uf[2] * uf[2];
                            if (v2 >= 1) throw std::runtime_error("plasma_state: fluid velocity >= c");
                            const double gam = 1 / std::sqrt(1 - v2);
                            for (double& x : uf) x *= gam;
                            const double T = std::max(0.0, at(elec ? D.te : D.ti, S));
                            const double uth = std::sqrt(T / m);
                            const int np = elec ? 1 : nz;
                            for (int t = 0; t < np; ++t) {
                                const double w = nown * vol * (elec ? 1.0 : fr[t]);
                                const double val[Species::NC] = {pos[0], pos[1], pos[2], uf[0] + uth * g(rng), uf[1] + uth * g(rng),
                                                                 uf[2] + uth * g(rng), w};
                                for (int r = 0; r < Species::NC; ++r) h[r].push_back(val[r]);
                                if (!elec) zs.push_back(zz[t]);
                                D.nmacro[index] += 1; D.wload[index] += w;
                            }
                            fmax = std::max(fmax, nown);
                        }
            }
    const size_t first = sp.size();
    sp.append(h);
    if (!elec) set_charges(sp, first, zs);
    return fmax;
}

void plasma_state_finish(Simulation& sim) {
    if (!sim.pstate) return;
    const Config& c = sim.cfg;
    PlasmaStateData& D = *sim.pstate;
    // the removed areal density of the electrons on the axis (the line r = 0, or x = y = 0 of the file): the file points
    // along z inside this rank's box, n_e = sum Z n_i with the charge states of the loading
    const PlasmaStateConfig& P = c.pstate;
    const Domain& dom = sim.dom;
    double ax[2] = {0, 0};                             // removed, total [n_c k0^-1]
    const int kz = D.g.dim('z');
    bool owner = !D.empty && kz >= 0;
    if (!c.rz && owner) {                              // the rank whose box holds the axis line
        owner = P.origin[1] >= dom.lo(1) && P.origin[1] < dom.hi(1) && (c.flat || (P.origin[2] >= dom.lo(2) && P.origin[2] < dom.hi(2)));
    }
    if (owner) {
        const std::vector<double>& zx = D.g.x[size_t(kz)];
        const Map M{c.rz, {P.origin[0], P.origin[1], P.origin[2]}, &D.g};
        for (size_t j = 0; j + 1 < zx.size(); ++j) {
            const double z = 0.5 * (zx[j] + zx[j + 1]) + P.origin[0];      // midpoints, weight dz
            if (z < dom.lo(0) || z >= dom.hi(0)) continue;
            const double p[3] = {z, c.rz ? 0.0 : P.origin[1], c.rz ? 0.0 : P.origin[2]};
            double q[3];
            M.file_point(p, q);
            Stencil S;
            if (!stencil(D, q, S)) continue;
            double ne = 0;
            for (size_t s = 0; s < D.ions.size(); ++s) {
                int z2[2];
                double f2[2];
                const int k2 = plasma_state_charges(at(D.zbar[s], S), D.zmax[s], P.round, z2, f2);
                for (int t = 0; t < k2; ++t) ne += at(D.dens[s], S) * f2[t] * z2[t];
            }
            const double dz = zx[j + 1] - zx[j];
            ax[1] += ne * dz;
            if (P.min_density > 0 && ne < P.min_density) ax[0] += ne * dz;
        }
    }
    const size_t ns = c.species.size();
    std::vector<double> v(4 * ns + 2, 0.0);
    for (size_t i = 0; i < ns; ++i) { v[3 * i] = D.nmacro[i]; v[3 * i + 1] = D.wload[i]; v[3 * i + 2] = D.wcut[i]; v[3 * ns + 2 + i] = D.whyb[i]; }
    v[3 * ns] = ax[0]; v[3 * ns + 1] = ax[1];
    sim.comm.allreduce_sum(v.data(), int(v.size()));
    if (sim.comm.rank == 0) {
        const double k0 = 2 * M_PI / c.lambda0, nc = nc_si(c.lambda0);
        // real particles: w n_c / k0^3 (Cart3D); cartesian2d: per dz of the slab; RZ: the whole cylinder
        const double real = nc / (k0 * k0 * k0), areal = nc / k0;      // [1], [m^-2]
        std::string txt = "plasma state " + P.path + ": charge states " + (P.round ? "round" : "mix") + "\n";
        char buf[512];
        for (size_t i = 0; i < ns; ++i) {
            if (c.species[i].pstate.empty()) continue;
            const double L = v[3 * i + 1], R = v[3 * i + 2];
            std::snprintf(buf, sizeof buf, "  %-12s macro-particles %.0f, particles %.6e, removed by min_density %.6e (%.3e of the total)\n",
                          c.species[i].name.c_str(), v[3 * i], L * real, R * real, L + R > 0 ? R / (L + R) : 0.0);
            txt += buf;
            if (!c.hybrid.pstate.empty()) {
                std::snprintf(buf, sizeof buf, "  %-12s left to the hybrid markers (n_e >= %g n_c) %.6e particles\n", "",
                              c.hybrid.switch_density, v[3 * ns + 2 + i] * real);
                txt += buf;
            }
        }
        std::snprintf(buf, sizeof buf, "  axis: areal electron density %.6e m^-2, removed by min_density %.6e m^-2 (%.3e)\n",
                      v[3 * ns + 1] * areal, v[3 * ns] * areal, v[3 * ns + 1] > 0 ? v[3 * ns] / v[3 * ns + 1] : 0.0);
        txt += buf;
        std::fputs(txt.c_str(), stdout);
        if (FILE* f = std::fopen((c.dir + "/plasma_state.txt").c_str(), "w")) { std::fputs(txt.c_str(), f); std::fclose(f); }
    }
    sim.pstate.reset();
}
#endif
