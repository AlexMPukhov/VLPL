// Plasma state from a file (docs/specs/plasma_state.md, decision 130). The test writes plasma state files of fields that the
// bilinear (trilinear) interpolation of the reader reproduces exactly: densities linear in z and in |x|, |y|, r with their
// kinks on grid points, a charge state linear in z. The reference is then the analytic field itself:
//   P1 (RZ, mix): the ion number = the analytic integral (the loader's quadrature is exact for these profiles), sum Z w of
//      the ions against the analytic integral (midpoint error of the z^2 term only), every point neutral (sum q w = 0 to
//      round-off), the two macro-ions of a point carry Zbar(z) exactly, the drift and the thermal spreads (4 sigma).
//   P2 (cartesian2d, round): every electron weight = n_e(point) dV with round(Zbar), the ions round(Zbar) exactly; the
//      low-density cut removes exactly the points with n_e < min_density (the points enumerated here).
//   P3 (Cart3D, mix): electron weights = sum Zbar n_i dV at every point, neutrality.
//   P4: errors of the deck (no element, density with plasma_state, different ppc, no electrons).
//   P6: hybrid markers from the file above hybrid.switch_density, particles below: the split, the marker state, wp^2.
//   P7: markers back to particles below hybrid.return_density: electrons, ions, charge, momentum, T_e, T_i, energy.
//   P8: hybrid.switch_atoms: neutral dense points (Z = 0) as markers; they stay markers (return_atoms).
//   P5: laser.envelope = plasma_state: a0, waist, focus from the file; the envelope against the history; the field against
//      the built-in Gaussian laser of the same pulse; refused decks.
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>
#include <string>
#include "common.hpp"
#include <random>
#include "sim.hpp"
#ifdef RIP_HDF5
#include "h5.hpp"

namespace {
const double LAM = 0.8e-6, C_SI = 299792458.0;
double nc_si() {
    const double w = 2 * M_PI * C_SI / LAM;
    return 8.8541878128e-12 * 9.1093837015e-31 * w * w / (1.602176634e-19 * 1.602176634e-19);
}
// the analytic state (lengths in um; densities in n_c; T in eV; velocities in c)
const double A_AL = 1.0, N_C = 0.2, Z_C = 4.6, TE = 100.0, TI = 20.0, VZ = 1e-3, VR = 2e-4;
double nal(double z, double t1, double t2 = 0) { return A_AL * 0.5 * (1 + z / 2) * (1 - std::abs(t1) / 3) * (1 - std::abs(t2) / 3); }
double zal(double z) { return 3.3 + 0.5 * z; }
const double H_IPK = 2e22, H_TP = 100e-15, H_FW = 20e-15;   // laser history: W/m^2, s, s

// axes of the file in data order (label, first point um, spacing um, points)
struct Ax { std::string l; double x0, dx; int n; };

void write_state(const std::string& path, const std::vector<Ax>& ax, bool rz, bool with_history = true, bool neutral_left = false) {
    h5::Id f = h5::create_file(path);
    for (auto kv : {std::make_pair("openPMD", "1.1.0"), std::make_pair("basePath", "/data/%T/"),
                    std::make_pair("meshesPath", "meshes/"), std::make_pair("iterationEncoding", "fileBased"),
                    std::make_pair("iterationFormat", "state_%T.h5"), std::make_pair("software", "test_plasma_state")})
        h5::attr(f, kv.first, kv.second);
    h5::attr(f, "openPMDextension", 0u);
    h5::Id it = h5::group(f, "data/0");
    h5::attr(it, "time", 0.0); h5::attr(it, "dt", 0.0); h5::attr(it, "timeUnitSI", 1.0);
    // laser history (P5): a Gaussian of intensity FWHM 20 fs peaking at 100 fs at the focus z = 1.5 um, floor 1e-12, every
    // 0.2 fs; peak 2e18 W/cm^2, waist 3 um
    if (with_history) {
        h5::Id g = h5::group(it, "laserHistory");
        std::vector<double> t, I;
        for (int k = 0; k <= 1500; ++k) {
            t.push_back(0.2e-15 * k);
            I.push_back(H_IPK * (1e-12 + std::exp(-4 * std::log(2.0) * std::pow((t.back() - H_TP) / H_FW, 2))));
        }
        const std::vector<hsize_t> n{hsize_t(t.size())};
        h5::Id ts = h5::dataset<double>(g, "time", n);
        h5::write(ts.get(), t.data(), {0}, n);
        h5::attr(ts, "unitSI", 1.0);
        h5::Id is = h5::dataset<double>(g, "intensity", n);
        h5::write(is.get(), I.data(), {0}, n);
        h5::attr(is, "unitSI", 1.0);
        h5::attr(g, "peakIntensity", H_IPK);
        h5::attr(g, "wavelength", LAM);
        h5::attr(g, "waist", 3e-6);
        h5::attr(g, "focus", 1.5e-6);
    }
    h5::Id me = h5::group(it, "meshes");
    std::vector<hsize_t> dims;
    std::vector<std::string> lab;
    std::vector<double> sp, off;
    size_t tot = 1;
    for (const Ax& a : ax) { dims.push_back(hsize_t(a.n)); lab.push_back(a.l); sp.push_back(a.dx); off.push_back(a.x0); tot *= size_t(a.n); }
    auto attrs = [&](hid_t o, std::vector<double> ud, double usi, bool comp) {
        if (!comp) {
            h5::attr(o, "geometry", "cartesian"); h5::attr(o, "dataOrder", "C"); h5::attr(o, "axisLabels", lab);
            h5::attr(o, "gridSpacing", sp); h5::attr(o, "gridGlobalOffset", off); h5::attr(o, "gridUnitSI", 1e-6);
            h5::attr(o, "timeOffset", 0.0); ud.resize(7, 0.0); h5::attr(o, "unitDimension", ud);
        }
        if (usi > 0) { h5::attr(o, "unitSI", usi); h5::attr(o, "position", std::vector<double>(ax.size(), 0.0)); }
    };
    // value of a record at grid point (index list) through the coordinates z, t1, t2
    auto put = [&](hid_t parent, const std::string& name, std::function<double(double, double, double)> fn, std::vector<double> ud,
                   double usi, bool comp, double scale) {
        std::vector<double> v(tot);
        for (size_t q = 0; q < tot; ++q) {
            size_t r = q;
            double c[3] = {0, 0, 0};
            for (int k = int(ax.size()) - 1; k >= 0; --k) {
                const size_t i = r % size_t(ax[size_t(k)].n);
                r /= size_t(ax[size_t(k)].n);
                c[k] = ax[size_t(k)].x0 + double(i) * ax[size_t(k)].dx;
            }
            v[q] = fn(c[0], ax.size() > 1 ? c[1] : 0.0, ax.size() > 2 ? c[2] : 0.0) * scale;
        }
        h5::Id ds = h5::dataset<double>(parent, name, dims);
        h5::write(ds.get(), v.data(), std::vector<hsize_t>(ax.size(), 0), dims);
        attrs(ds, ud, usi, comp);
    };
    const double nc = nc_si();
    put(me, "Al_density", [](double z, double a, double b) { return nal(z, a, b); }, {-3}, 1.0, false, nc);
    h5::attr(h5::open_dataset(me, "Al_density"), "element", "Al");
    put(me, "Al_charge_state", [&](double z, double, double) { return neutral_left && z < 0 ? 0.0 : zal(z); }, {}, 1.0, false, 1);
    put(me, "C_density", [](double, double, double) { return N_C; }, {-3}, 1.0, false, nc);
    put(me, "C_charge_state", [](double, double, double) { return Z_C; }, {}, 1.0, false, 1);
    put(me, "T_e", [](double, double, double) { return TE; }, {0, 0, 0, 0, 1}, 11604.518, false, 1);
    put(me, "T_i", [](double, double, double) { return TI; }, {0, 0, 0, 0, 1}, 11604.518, false, 1);
    h5::Id vg = h5::group(me, "velocity");
    attrs(vg, {1, 0, -1}, 0, false);
    put(vg, "z", [](double, double, double) { return VZ * C_SI; }, {}, 1.0, true, 1);
    put(vg, rz ? "r" : "x", [](double, double t1, double) { return VR * t1 * C_SI; }, {}, 1.0, true, 1);
}

// one writer: every rank reads the file afterwards (all ranks writing the same HDF5 file fail on its lock)
void write_state(Comm& comm, const std::string& path, const std::vector<Ax>& ax, bool rz, bool neutral_left = false) {
    if (comm.rank == 0) write_state(path, ax, rz, true, neutral_left);
    comm.barrier();
}

Config deck(const std::string& text) {
    const std::string p = tmp_deck("plasma_state_tmp.deck");
    if (FILE* f = std::fopen(p.c_str(), "w")) { std::fputs(text.c_str(), f); std::fclose(f); }
    return Config::from_deck(Deck::read(p));
}

struct Sums { double w = 0, qw = 0, aqw = 0; };
double gsum(Comm& comm, double x) { comm.allreduce_sum(&x, 1); return x; }

// P1: RZ, mix
void p1(Comm& comm) {
    write_state(comm, "ps_rz.h5", {{"z", -2, 0.1, 41}, {"r", 0, 0.1, 21}}, true);
    Config c = deck(R"(
grid { geometry = rz
  lambda0 = 0.8 um
  nz = 120
  nr = 30
  dz = 0.05 um
  dr = 0.1 um
  boundary_z = open
  t_end = 0.1 fs }
plasma_state { file = ps_rz.h5
  z_origin = 3 um }
species Al { element = Al
  plasma_state = Al
  ppc_z = 2
  ppc_r = 2
  ppc_theta = 4 }
species C { element = C
  plasma_state = C
  ppc_z = 2
  ppc_r = 2
  ppc_theta = 4 }
species electrons { charge = -1
  mass = 1
  plasma_state = electrons
  ppc_z = 2
  ppc_r = 2
  ppc_theta = 4 }
output { dir = out_plasma_state_rz
  every = 0 }
)");
    Simulation s(c, comm);
    s.init();
    const double k0 = 2 * M_PI / 0.8;                               // 1/um
    const double k3 = k0 * k0 * k0;
    // analytic integrals over z in [-2, 2], r in [0, 2] (um), times k0^3 (code units)
    const double nal_int = 2 * A_AL * 2 * M_PI * 10.0 / 9.0 * k3;
    const double zn_int = A_AL / 2 * 2 * M_PI * 10.0 / 9.0 * (3.3 * 4 + 0.25 * 16.0 / 3.0) * k3;
    const double c_int = N_C * 4 * 4 * M_PI * k3;
    Sums S[3];
    double maxpair = 0, mom[3][3] = {}, var_e = 0, var_i = 0, vr_dev = 0, vr_ref = 0;
    for (size_t i = 0; i < 3; ++i) {
        Species& sp = s.species[i];
        const auto X = sp.get(Species::X), Y = sp.get(Species::Y), Zc = sp.get(Species::Z), W = sp.get(Species::W);
        const auto UX = sp.get(Species::UX), UY = sp.get(Species::UY), UZ = sp.get(Species::UZ);
        std::vector<int> Z;
        if (sp.zslot >= 0) Z = sp.get_as<int>(sp.zslot);
        for (size_t p = 0; p < W.size(); ++p) {
            const double q = Z.empty() ? sp.q : double(Z[p]);
            S[i].w += W[p]; S[i].qw += q * W[p]; S[i].aqw += std::abs(q) * W[p];
            mom[i][0] += W[p] * UX[p];
            const double r = std::hypot(Y[p], Zc[p]);
            if (r > 0 && i < 2) { const double ur = (UY[p] * Y[p] + UZ[p] * Zc[p]) / r; vr_dev += W[p] * ur; vr_ref += W[p] * VR * r / k0; }
            if (i == 2) var_e += W[p] * (UY[p] * UY[p] + UZ[p] * UZ[p]);   // includes the tiny radial drift
            if (i == 0) var_i += W[p] * (UX[p] - VZ) * (UX[p] - VZ);
        }
        if (i == 0)                                    // the macro-ions of one point are consecutive: mean Z = Zbar(z)
            for (size_t p = 0; p + 1 < W.size(); ++p)
                if (X[p] == X[p + 1] && Y[p] == Y[p + 1] && Zc[p] == Zc[p + 1]) {
                    const double zb = (Z[p] * W[p] + Z[p + 1] * W[p + 1]) / (W[p] + W[p + 1]);
                    maxpair = std::max(maxpair, std::abs(zb - zal(X[p] / k0 - 3)));
                    ++p;
                }
    }
    double tot[3][3], qall = 0, aall = 0;
    for (int i = 0; i < 3; ++i) {
        tot[i][0] = gsum(comm, S[i].w); tot[i][1] = gsum(comm, S[i].qw); tot[i][2] = gsum(comm, mom[i][0]);
        qall += tot[i][1]; aall += gsum(comm, S[i].aqw);
    }
    maxpair = comm.allreduce_max(maxpair);
    var_e = gsum(comm, var_e); var_i = gsum(comm, var_i);
    vr_dev = gsum(comm, vr_dev); vr_ref = gsum(comm, vr_ref);
    check("P1 RZ: Al ions = analytic integral", std::abs(tot[0][0] / nal_int - 1) < 1e-12, fmt("rel %.2e", tot[0][0] / nal_int - 1));
    check("P1 RZ: C ions = analytic integral", std::abs(tot[1][0] / c_int - 1) < 1e-12, fmt("rel %.2e", tot[1][0] / c_int - 1));
    check("P1 RZ: sum Z w of Al = analytic (midpoint error of z^2)", std::abs(tot[0][1] / zn_int - 1) < 1e-5,
          fmt("rel %.2e", tot[0][1] / zn_int - 1));
    check("P1 RZ: mean Z of C (mix 4 / 5) = 4.6", std::abs(tot[1][1] / tot[1][0] - Z_C) < 1e-12, fmt("dev %.2e", tot[1][1] / tot[1][0] - Z_C));
    check("P1 RZ: neutral (sum q w / sum |q| w)", std::abs(qall) / aall < 1e-13, fmt("%.2e", std::abs(qall) / aall));
    check("P1 RZ: the macro-ions of a point carry Zbar", maxpair < 1e-12, fmt("max dev %.2e", maxpair));
    // drift: the mean u_z of the ions (thermal u ~ 3e-5) and electrons (u_th = 0.014)
    const double ue = std::sqrt(TE / 510998.95), ui = std::sqrt(TI / 510998.95 / s.species[0].m);
    const double ne_mac = gsum(comm, double(s.species[2].size())), ni_mac = gsum(comm, double(s.species[0].size()));
    const double g = 1 / std::sqrt(1 - VZ * VZ);
    check("P1 RZ: ion drift u_z", std::abs(tot[0][2] / tot[0][0] - g * VZ) < 4 * ui / std::sqrt(ni_mac / 2),
          fmt("%.6e vs %.6e", tot[0][2] / tot[0][0], g * VZ));
    check("P1 RZ: electron drift u_z", std::abs(tot[2][2] / tot[2][0] - g * VZ) < 4 * ue / std::sqrt(ne_mac / 8),
          fmt("%.4e vs %.4e", tot[2][2] / tot[2][0], g * VZ));
    // thermal spreads (weights unequal: a generous 4 sigma of an effective count of N / 8)
    const double te = var_e / tot[2][0] / 2, ti = var_i / tot[0][0];
    check("P1 RZ: electron <u_perp^2>/2 = T_e / m c^2", std::abs(te / (ue * ue) - 1) < 4 * std::sqrt(2.0 / (ne_mac / 8)),
          fmt("ratio %.4f", te / (ue * ue)));
    check("P1 RZ: ion <(u_z - u_f)^2> = T_i / m c^2", std::abs(ti / (ui * ui) - 1) < 4 * std::sqrt(2.0 / (ni_mac / 8)),
          fmt("ratio %.4f", ti / (ui * ui)));
    check("P1 RZ: radial flow v_r = 2e-4 r/um (ions)", std::abs(vr_dev / vr_ref - 1) < 0.1, fmt("ratio %.4f", vr_dev / vr_ref));
}

// enumerates the sampling points of a cartesian2d run (nx x ny cells, ppc 2 x 2) and their n_e (Zbar rounded or mixed)
double ne_point(double zf, double xf, bool round) {
    if (zf < -2 || zf > 2 || xf < -2 || xf > 2) return 0;
    const double za = zal(zf), zr = round ? std::floor(za + 0.5) : za;
    const double zc = round ? 5.0 : Z_C;
    return nal(zf, xf) * zr + N_C * zc;
}

// P2: cartesian2d, round, min_density
void p2(Comm& comm) {
    write_state(comm, "ps_2d.h5", {{"z", -2, 0.1, 41}, {"x", -2, 0.1, 41}}, false);
    const double cut = 2.5;
    Config c = deck(R"(
grid { geometry = cartesian2d
  lambda0 = 0.8 um
  nx = 120
  ny = 60
  dx = 0.05 um
  dy = 0.1 um
  boundary_x = open
  t_end = 0.1 fs }
plasma_state { file = ps_2d.h5
  charge_states = round
  min_density = 2.5
  x_origin = 3 um
  y_origin = 3 um }
species Al { element = Al
  plasma_state = Al
  ppc_x = 2
  ppc_y = 2 }
species C { element = C
  plasma_state = C
  ppc_x = 2
  ppc_y = 2 }
species electrons { charge = -1
  mass = 1
  plasma_state = electrons
  ppc_x = 2
  ppc_y = 2 }
output { dir = out_plasma_state_2d
  every = 0 }
)");
    Simulation s(c, comm);
    s.init();
    const double k0 = 2 * M_PI / 0.8, dv = s.dom.cell_volume() / 4;
    double wdev = 0, zdev = 0, below = 0;
    {
        Species& e = s.species[2];
        const auto X = e.get(Species::X), Y = e.get(Species::Y), W = e.get(Species::W);
        for (size_t p = 0; p < W.size(); ++p) {
            const double ne = ne_point(X[p] / k0 - 3, Y[p] / k0 - 3, true);
            wdev = std::max(wdev, std::abs(W[p] / (ne * dv) - 1));
            if (ne < cut) below += 1;
        }
        Species& a = s.species[0];
        const auto AX = a.get(Species::X);
        const auto Z = a.get_as<int>(a.zslot);
        for (size_t p = 0; p < AX.size(); ++p) zdev = std::max(zdev, std::abs(Z[p] - std::floor(zal(AX[p] / k0 - 3) + 0.5)));
    }
    // the expected electrons: every sampling point of the box with n_e >= cut
    double want = 0, cutw = 0;
    for (int i = 0; i < 120; ++i)
        for (int j = 0; j < 60; ++j)
            for (int b = 0; b < 2; ++b)
                for (int a = 0; a < 2; ++a) {
                    const double x = (i + (a + 0.5) / 2) * 0.05, y = (j + (b + 0.5) / 2) * 0.1;
                    const double ne = ne_point(x - 3, y - 3, true);
                    if (ne >= cut) want += ne * dv; else cutw += ne * dv;
                }
    const double got = gsum(comm, [&] { double x = 0; for (double w : s.species[2].get(Species::W)) x += w; return x; }());
    wdev = comm.allreduce_max(wdev); zdev = comm.allreduce_max(zdev); below = gsum(comm, below);
    check("P2 2D round: electron weight = n_e(point) dV", wdev < 1e-12, fmt("max rel dev %.2e", wdev));
    check("P2 2D round: ion charge = round(Zbar)", zdev == 0, fmt("max dev %g", zdev));
    check("P2 2D: min_density removes exactly the points below", below == 0 && std::abs(got / want - 1) < 1e-12,
          fmt("loaded / expected - 1 = %.2e, removed %.4g", got / want - 1, cutw));
    double qall = 0, aall = 0;
    for (Species& sp : s.species) {
        const auto W = sp.get(Species::W);
        std::vector<int> Z;
        if (sp.zslot >= 0) Z = sp.get_as<int>(sp.zslot);
        for (size_t p = 0; p < W.size(); ++p) { const double q = Z.empty() ? sp.q : Z[p]; qall += q * W[p]; aall += std::abs(q) * W[p]; }
    }
    qall = gsum(comm, qall); aall = gsum(comm, aall);
    check("P2 2D: neutral", std::abs(qall) / aall < 1e-13, fmt("%.2e", std::abs(qall) / aall));
}

// P6: hybrid markers from the file (hybrid.plasma_state, switch_density; decision 132): every sampling point goes either to
// the particles (n_e < switch) or to a marker (n_e >= switch), never both; the marker carries n_i dV, Zbar, T_e, T_i and v of
// the analytic state at its point; particles + markers hold the electrons of all points; wp^2 of the medium sums to them.
void p6(Comm& comm) {
    write_state(comm, "ps_hy.h5", {{"z", -2, 0.1, 41}, {"x", -2, 0.1, 41}}, false);
    const double sw = 2.0;
    Config c = deck(R"(
grid { geometry = cartesian2d
  lambda0 = 0.8 um
  nx = 120
  ny = 60
  dx = 0.05 um
  dy = 0.1 um
  boundary_x = open
  t_end = 0.1 fs }
numerics { solver = irip
  shape = 2 }
plasma_state { file = ps_hy.h5
  x_origin = 3 um
  y_origin = 3 um }
species Al { element = Al
  plasma_state = Al
  ppc_x = 2
  ppc_y = 2 }
species electrons { charge = -1
  mass = 1
  plasma_state = electrons
  ppc_x = 2
  ppc_y = 2 }
hybrid { plasma_state = Al
  element = Al
  switch_density = 2
  ppc_x = 2
  ppc_y = 2 }
output { dir = out_plasma_state_hy
  every = 0 }
)");
    Simulation s(c, comm);
    s.init();
    const double k0 = 2 * M_PI / 0.8, dv = s.dom.cell_volume() / 4, mc2 = 510998.95;
    auto ne_of = [&](double zf, double xf) { return (zf < -2 || zf > 2 || xf < -2 || xf > 2) ? 0.0 : nal(zf, xf) * zal(zf); };
    double pic = 0, above = 0;
    {
        Species& e = s.species[1];
        const auto X = e.get(Species::X), Y = e.get(Species::Y), W = e.get(Species::W);
        for (size_t p = 0; p < W.size(); ++p) {
            pic += W[p];
            if (ne_of(X[p] / k0 - 3, Y[p] / k0 - 3) >= sw) above += 1;
        }
    }
    Hybrid& H = *s.hybrid;
    const auto X = H.mk.get(Species::X), Y = H.mk.get(Species::Y), W = H.mk.get(Species::W), VX = H.mk.get(Species::UX),
               VY = H.mk.get(Species::UY), MTE = H.mk.get(H.ste), MTI = H.mk.get(H.sti), ZB = H.mk.get(H.szb);
    double hyb = 0, below = 0, dev = 0;
    for (size_t p = 0; p < W.size(); ++p) {
        const double zf = X[p] / k0 - 3, xf = Y[p] / k0 - 3;
        hyb += ZB[p] * W[p];
        if (ne_of(zf, xf) < sw) below += 1;
        const double d[6] = {W[p] / (nal(zf, xf) * dv) - 1, ZB[p] - zal(zf), MTE[p] * mc2 / TE - 1, MTI[p] * mc2 / TI - 1,
                             VX[p] / VZ - 1, VY[p] - VR * xf};
        for (double x : d) dev = std::max(dev, std::abs(x));
    }
    double want = 0;                                   // the electrons of every sampling point of the box
    for (int i = 0; i < 120; ++i)
        for (int j = 0; j < 60; ++j)
            for (int b = 0; b < 2; ++b)
                for (int a = 0; a < 2; ++a) want += ne_of((i + (a + 0.5) / 2) * 0.05 - 3, (j + (b + 0.5) / 2) * 0.1 - 3) * dv;
    double wsum = 0;                                   // sum wp^2 dV over the owned Jx nodes
    {
        const std::vector<double> w2 = s.medium->wp2[0].host();
        for (int j = 0; j < s.dom.n[1]; ++j)
            for (int i = 0; i < s.dom.n[0]; ++i) wsum += w2[s.medium->wp2[0].idx(i, j, 0)] * s.dom.cell_volume();
    }
    pic = gsum(comm, pic); hyb = gsum(comm, hyb); above = gsum(comm, above); below = gsum(comm, below); wsum = gsum(comm, wsum);
    dev = comm.allreduce_max(dev);
    const double nm = gsum(comm, double(W.size()));
    check("P6 hybrid: no particle above the switch, no marker below", above == 0 && below == 0 && nm > 0 && pic > 0,
          fmt("markers %.0f, particles or markers on the wrong side %g", nm, above + below));
    check("P6 hybrid: marker n_i dV, Zbar, T_e, T_i, v = the file at its point", dev < 1e-9, fmt("max dev %.2e", dev));
    check("P6 hybrid: particles + markers = the electrons of all points", std::abs((pic + hyb) / want - 1) < 1e-12,
          fmt("(pic + markers) / expected - 1 = %.2e (markers %.3f of it)", (pic + hyb) / want - 1, hyb / want));
    check("P6 hybrid: sum wp^2 dV = sum Z w of the markers", std::abs(wsum / hyb - 1) < 1e-12, fmt("%.2e", wsum / hyb - 1));
}

// P7: markers back to particles (hybrid.return_density, decision 132), the file of P6 (switch 2 n_c). (a) A threshold above
// every marker: all markers become particles; the new electrons hold the electrons of the marker points of the analytic
// state, the new ions their ions, sum Z w of the ions = the electrons (mix of Zbar), the pairs sit at one point, the momentum
// is the markers' (m u = m v), the pairs' spread gives T_e and T_i of the file, the energy is the markers' up to conv_error.
// (b) A threshold between: exactly the markers with Z n < threshold go.
void p7(Comm& comm) {
    write_state(comm, "ps_hy.h5", {{"z", -2, 0.1, 41}, {"x", -2, 0.1, 41}}, false);
    auto make = [&](double ret, const std::string& extra = "") {
        return deck(std::string(R"(
grid { geometry = cartesian2d
  lambda0 = 0.8 um
  nx = 120
  ny = 60
  dx = 0.05 um
  dy = 0.1 um
  boundary_x = open
  t_end = 0.1 fs }
numerics { solver = irip
  shape = 2 }
plasma_state { file = ps_hy.h5
  x_origin = 3 um
  y_origin = 3 um }
species Al { element = Al
  plasma_state = Al
  ppc_x = 2
  ppc_y = 2 }
species electrons { charge = -1
  mass = 1
  plasma_state = electrons
  ppc_x = 2
  ppc_y = 2 }
hybrid { plasma_state = Al
  element = Al
  switch_density = 2
  return_density = )") + fmt("%g", ret) + R"(
  ppc_x = 2
  ppc_y = 2
)" + extra + R"( }
output { dir = out_plasma_state_ret
  every = 0 }
)");
    };
    const double mc2 = 510998.95;
    auto ne_of = [&](double zf, double xf) { return (zf < -2 || zf > 2 || xf < -2 || xf > 2) ? 0.0 : nal(zf, xf) * zal(zf); };
    {
        Config c = make(1000);
        Simulation s(c, comm);
        s.init();
        Hybrid& H = *s.hybrid;
        Species &ion = s.species[0], &el = s.species[1];
        const size_t i0 = ion.size(), e0 = el.size();
        const double dv = s.dom.cell_volume() / 4;
        double mp[3] = {0, 0, 0}, me = 0, mw = 0, mz = 0;   // the markers: momentum, kinetic + thermal energy, ions, electrons
        {
            const auto W = H.mk.get(Species::W), VX = H.mk.get(Species::UX), VY = H.mk.get(Species::UY), VZ_ = H.mk.get(Species::UZ),
                       MTE = H.mk.get(H.ste), MTI = H.mk.get(H.sti), ZB = H.mk.get(H.szb);
            for (size_t p = 0; p < W.size(); ++p) {
                const double m = W[p] * (H.cfg.M + ZB[p]);
                mp[0] += m * VX[p]; mp[1] += m * VY[p]; mp[2] += m * VZ_[p];
                me += 0.5 * m * (VX[p] * VX[p] + VY[p] * VY[p] + VZ_[p] * VZ_[p]) + 1.5 * W[p] * (ZB[p] * MTE[p] + MTI[p]);
                mw += W[p]; mz += ZB[p] * W[p];
            }
        }
        const std::vector<double> ns = H.densities(s.dom, s.comm);
        H.to_particles(s.dom, s.comm, el, ion, ns, H.cfg.return_density, 0);
        double pp[3] = {0, 0, 0}, pe = 0, ew = 0, iw = 0, iq = 0, te[2] = {0, 0}, ti[2] = {0, 0}, qmax = 0, apart = 0;
        {
            const auto X = el.get(Species::X), Y = el.get(Species::Y), UX = el.get(Species::UX), UY = el.get(Species::UY),
                       UZ = el.get(Species::UZ), W = el.get(Species::W);
            for (size_t p = e0; p < W.size(); ++p) {
                const double u[3] = {UX[p], UY[p], UZ[p]}, g = std::sqrt(1 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                for (int k = 0; k < 3; ++k) pp[k] += W[p] * el.m * u[k];
                pe += W[p] * el.m * (g - 1); ew += W[p];
            }
            for (size_t p = e0; p + 1 < W.size(); p += 2) {   // pairs: T = m |u1 - u2|^2 / 12 (non-relativistic)
                const double d2 = (UX[p] - UX[p + 1]) * (UX[p] - UX[p + 1]) + (UY[p] - UY[p + 1]) * (UY[p] - UY[p + 1]) +
                                  (UZ[p] - UZ[p + 1]) * (UZ[p] - UZ[p + 1]);
                te[0] += 2 * W[p] * el.m * d2 / 12; te[1] += 2 * W[p];
                if (X[p] != X[p + 1] || Y[p] != Y[p + 1]) apart += 1;
            }
        }
        {
            const auto UX = ion.get(Species::UX), UY = ion.get(Species::UY), UZ = ion.get(Species::UZ), W = ion.get(Species::W);
            const auto Z = ion.get_as<int>(ion.zslot);
            for (size_t p = i0; p < W.size(); ++p) {
                const double u[3] = {UX[p], UY[p], UZ[p]}, g = std::sqrt(1 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                for (int k = 0; k < 3; ++k) pp[k] += W[p] * ion.m * u[k];
                pe += W[p] * ion.m * (g - 1); iw += W[p]; iq += Z[p] * W[p];
                qmax = std::max(qmax, double(Z[p]));
            }
            for (size_t p = i0; p + 1 < W.size(); p += 2) {
                const double d2 = (UX[p] - UX[p + 1]) * (UX[p] - UX[p + 1]) + (UY[p] - UY[p + 1]) * (UY[p] - UY[p + 1]) +
                                  (UZ[p] - UZ[p + 1]) * (UZ[p] - UZ[p + 1]);
                ti[0] += 2 * W[p] * ion.m * d2 / 12; ti[1] += 2 * W[p];
            }
        }
        double want = 0;                               // the electrons of the marker points of the analytic state
        for (int i = 0; i < 120; ++i)
            for (int j = 0; j < 60; ++j)
                for (int b = 0; b < 2; ++b)
                    for (int a = 0; a < 2; ++a) {
                        const double ne = ne_of((i + (a + 0.5) / 2) * 0.05 - 3, (j + (b + 0.5) / 2) * 0.1 - 3);
                        if (ne >= 2.0) want += ne * dv;
                    }
        double v[19] = {double(H.mk.size()), mp[0], mp[1], mp[2], me, mw, mz, pp[0], pp[1], pp[2], pe, ew, iw, iq,
                        te[0], te[1], ti[0], ti[1], apart};
        comm.allreduce_sum(v, 19);
        const double dp = std::sqrt((v[7] - v[1]) * (v[7] - v[1]) + (v[8] - v[2]) * (v[8] - v[2]) + (v[9] - v[3]) * (v[9] - v[3])) /
                          std::sqrt(v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
        check("P7 return: no marker left; the new electrons = the electrons of the marker points of the file", v[0] == 0 &&
              std::abs(v[11] / want - 1) < 1e-12 && std::abs(v[11] / v[6] - 1) < 1e-13,
              fmt("markers left %g, electrons / file - 1 = %.2e", v[0], v[11] / want - 1) + fmt(", / markers' Z w - 1 = %.2e", v[11] / v[6] - 1));
        check("P7 return: ions = the markers' ions, sum Z w of the ions = the electrons, Z <= 13, pairs at one point",
              std::abs(v[12] / v[5] - 1) < 1e-13 && std::abs(v[13] / v[11] - 1) < 1e-13 && comm.allreduce_max(qmax) <= 13 && v[18] == 0,
              fmt("ions %.2e, charge %.2e", v[12] / v[5] - 1, v[13] / v[11] - 1) + fmt(", pairs apart %g", v[18]));
        check("P7 return: momentum of the particles = the markers'", dp < 1e-12, fmt("%.2e", dp));
        const double T_e = v[14] / v[15] * mc2, T_i = v[16] / v[17] * mc2;
        check("P7 return: T_e, T_i of the pairs = the file's 100 eV, 20 eV (non-relativistic estimate)",
              std::abs(T_e / TE - 1) < 1e-3 && std::abs(T_i / TI - 1) < 1e-3, fmt("T_e %.4f eV, T_i %.4f eV", T_e, T_i));
        check("P7 return: energy of the particles = the markers' + conv_error, conv_error small",
              std::abs((v[10] - v[4] - H.conv_error) / v[4]) < 1e-10 && std::abs(H.conv_error / v[4]) < 1e-3 &&
              std::abs(H.conv_energy / v[4] - 1) < 1e-12,
              fmt("(E_p - E_m - err) / E_m %.2e, err / E_m %.2e", (v[10] - v[4] - H.conv_error) / v[4], H.conv_error / v[4]));
    }
    {
        Config c = make(3);
        Simulation s(c, comm);
        s.init();
        Hybrid& H = *s.hybrid;
        const std::vector<double> ns = H.densities(s.dom, s.comm);
        const auto ZB = H.mk.get(H.szb);
        double below = 0;
        for (size_t p = 0; p < ns.size(); ++p) below += ZB[p] * ns[p] < 3 ? 1 : 0;
        const double n0 = gsum(comm, double(ns.size()));
        H.to_particles(s.dom, s.comm, s.species[1], s.species[0], ns, 3.0, 0);
        below = gsum(comm, below);
        const double left = gsum(comm, double(H.mk.size()));
        check("P7 return 3 n_c: exactly the markers with Z n < 3 n_c became particles", below > 0 && left > 0 &&
              H.conv_count == below && left == n0 - below, fmt("%.0f of %.0f markers converted", H.conv_count, n0));
    }
    double p7c_step2 = 0;
    // (c) Markers at rest, no force, no pressure, no collisions, gamma = 5/3, a marker step every field step: nothing moves the
    // markers, so the adiabatic factor (n / n_last)^(2/3) must stay 1. Step 1 turns the markers below 3 n_c into particles;
    // in step 2 the markers next to them must not cool because their neighbours are gone (before the fix their density fell
    // and they lost thermal energy with no work done). Check over step 2: markers' energy + the energy of the markers
    // converted in it - the heat given to them = constant.
    {
        Config c = make(3, "  every = 1\n  force = false\n  pressure = false\n  collisions = false\n  return_density_from = markers");
        Simulation s(c, comm);
        s.init();
        Hybrid& H = *s.hybrid;
        {
            std::vector<double> z(H.mk.size(), 0.0);
            H.mk.set(Species::UX, z); H.mk.set(Species::UY, z); H.mk.set(Species::UZ, z);
            H.deposit_medium(s.dom, s.comm, *s.medium);
        }
        auto emk = [&]() { double k, t, p[3]; H.sums(k, t, p); return gsum(comm, k + t); };
        s.step();
        const double e1 = emk(), c1 = H.conv_energy, h1 = H.heat, n1 = H.conv_count;
        s.step();
        const double e2 = emk(), c2 = H.conv_energy, h2 = H.heat;
        const double err = (e2 + (c2 - c1) - (h2 - h1)) / e1 - 1;
        check("P7c return: the markers left do not cool when their neighbours become particles (energy over the next step)",
              n1 > 0 && std::abs(err) < 1e-9,
              fmt("%.0f converted in step 1, %.0f in step 2", n1, H.conv_count - n1) + fmt(", rel. energy change %.1e", err));
        p7c_step2 = H.conv_count - n1;
    }
    // (d) as (c) with return_density_from = all: the threshold on the full n_e (markers + PIC electrons). A converted marker leaves
    // its electrons at its place, so the full density at its neighbours does not drop: step 2 converts (almost) nothing, while
    // with the markers alone (c) the surface erodes by another layer. Step 1 converts the markers below 3 n_c that have no PIC
    // electrons near them (at most as many as in (c)). The energy check of (c) holds as well.
    {
        Config c = make(3, "  every = 1\n  force = false\n  pressure = false\n  collisions = false\n  return_density_from = all");
        Simulation s(c, comm);
        s.init();
        Hybrid& H = *s.hybrid;
        {
            std::vector<double> z(H.mk.size(), 0.0);
            H.mk.set(Species::UX, z); H.mk.set(Species::UY, z); H.mk.set(Species::UZ, z);
            H.deposit_medium(s.dom, s.comm, *s.medium);
        }
        auto emk = [&]() { double k, t, p[3]; H.sums(k, t, p); return gsum(comm, k + t); };
        s.step();
        const double e1 = emk(), c1 = H.conv_energy, h1 = H.heat, n1 = H.conv_count;
        s.step();
        const double e2 = emk(), c2 = H.conv_energy, h2 = H.heat, n2 = H.conv_count - n1;
        const double err = (e2 + (c2 - c1) - (h2 - h1)) / e1 - 1;
        check("P7d return_density_from = all: no erosion after the first conversion (step 2 converts < 5 % of (c)), energy as (c)",
              n1 > 0 && n2 < 0.05 * p7c_step2 && std::abs(err) < 1e-9,
              fmt("%.0f converted in step 1, %.0f in step 2", n1, n2) + fmt(" ((c): %.0f), rel. energy change %.1e", p7c_step2, err));
    }
}

// P11 (decision 157): electrons between the medium and the particles (Hybrid::return_electrons), called directly. The markers of the
// analytic state (n_e >= 2 n_c, T_e = 100 eV; return_density = 3) and a polarization P_x = A between two columns of nodes: a charge at
// rest of -q at the left column (markers with 2 - 3 n_c, or none) and +q at the right one (more than 3 n_c on the axis). PIC
// electrons of 10 eV and 10 keV lie around the right column. References: the charge density of particles and medium is the same
// before and after (so the field may stay as it is), the sum of energy and momentum of particles and markers too; the electrons
// that leave have the markers' temperature; only cold electrons are taken up, not more than the charge there.
void p11(Comm& comm) {
    write_state(comm, "ps_er.h5", {{"z", -2, 0.1, 41}, {"x", -2, 0.1, 41}}, false);
    Config c = deck(R"(
grid { geometry = cartesian2d
  lambda0 = 0.8 um
  nx = 120
  ny = 60
  dx = 0.05 um
  dy = 0.1 um
  boundary_x = open
  t_end = 0.1 fs }
numerics { solver = irip
  shape = 2 }
plasma_state { file = ps_er.h5
  x_origin = 3 um
  y_origin = 3 um }
species Al { element = Al
  plasma_state = Al
  ppc_x = 2
  ppc_y = 2 }
species electrons { charge = -1
  mass = 1
  plasma_state = electrons
  ppc_x = 2
  ppc_y = 2 }
hybrid { plasma_state = Al
  element = Al
  switch_density = 2
  return_density = 3
  ppc_x = 4
  ppc_y = 4 }
output { dir = out_plasma_state_er
  every = 0 }
)");
    Simulation s(c, comm);
    s.init();
    Hybrid& H = *s.hybrid;
    Medium& M = *s.medium;
    const Domain& d = s.dom;
    Species& el = s.species[1];
    const double dV = d.cell_volume(), q = 1.4, mc2 = 510998.95;
    const int g0 = 78, g1 = 90;                        // P_x = q dx on the nodes g0 < i <= g1: charge -q at g0 + 1/2, +q at g1 + 1/2
    std::vector<double> pol(M.P[0].host().size(), 0.0);
    double tot[2] = {0, 0};                            // the charge at the two columns
    for (int k = 0; k < d.n[2]; ++k)
        for (int j = 0; j < d.n[1]; ++j)
            for (int i = 0; i < d.n[0]; ++i) {
                const long gi = d.off[0] + i;
                if (gi > g0 && gi <= g1) pol[M.P[0].idx(i, j, k)] = q * d.h[0];
                if (gi == g0) tot[0] += q * dV;
                if (gi == g1) tot[1] += q * dV;
            }
    M.P[0].upload(pol);
    {                                                  // electrons around the right column: every second one cold (10 eV), the others 10 keV
        std::vector<double> h[Species::NC];
        std::mt19937_64 g(77);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        std::normal_distribution<double> G(0.0, 1.0);
        for (int t = 0; t < 4000; ++t) {
            const double x = (g1 - 1 + 3 * U(g)) * d.h[0], y = 60 * U(g) * d.h[1], T = (t % 2 ? 1e4 : 10.0) / mc2, st = std::sqrt(T);
            const double u[3] = {st * G(g), st * G(g), st * G(g)};
            if (x < d.lo(0) || x >= d.lo(0) + d.n[0] * d.h[0] || y < d.lo(1) || y >= d.lo(1) + d.n[1] * d.h[1]) continue;
            const double v[Species::NC] = {x, y, d.lo(2) + 0.5 * d.h[2], u[0], u[1], u[2], 0.15 * dV};
            for (int r = 0; r < Species::NC; ++r) h[r].push_back(v[r]);
        }
        el.append(h);
    }
    auto totals = [&](double t[4]) {                   // energy and momentum of the electrons and the markers
        double kin, th, p[3];
        H.sums(kin, th, p);
        t[0] = kin + th + el.kinetic_energy();
        const auto W = el.get(Species::W);
        for (int a = 0; a < 3; ++a) {
            const auto u = el.get(Species::UX + a);
            for (size_t i = 0; i < u.size(); ++i) p[a] += W[i] * el.m * u[i];
            t[1 + a] = p[a];
        }
        comm.allreduce_sum(t, 4);
    };
    double a[4], b[4];
    totals(a);
    s.compute_rho();
    const std::vector<double> r0 = s.fields->rho.host();
    const double n0 = gsum(comm, double(el.size()));
    const auto w0 = el.get(Species::W);
    double sw0 = 0;
    for (double w : w0) sw0 += w;
    H.return_electrons(d, comm, M, el, 1, 0.1, true);
    totals(b);
    s.compute_rho();
    const std::vector<double> r1 = s.fields->rho.host();
    double dr = 0, rm = 0, qs = 0;
    const std::vector<double> qh = M.qs.host();
    for (int k = 0; k < d.n[2]; ++k)
        for (int j = 0; j < d.n[1]; ++j)
            for (int i = 0; i < d.n[0]; ++i) {
                const size_t ix = s.fields->rho.idx(i, j, k);
                dr = std::max(dr, std::abs(r1[ix] - r0[ix])); rm = std::max(rm, std::abs(r0[ix]));
                qs += qh[M.qs.idx(i, j, k)] * dV;
            }
    dr = comm.allreduce_max(dr); rm = comm.allreduce_max(rm); qs = gsum(comm, qs);
    comm.allreduce_sum(tot, 2);
    double sw1 = 0;
    for (double w : el.get(Species::W)) sw1 += w;
    const double dn = gsum(comm, sw1 - sw0);
    check("P11 electrons between medium and particles: the charge density of both together does not change", dr < 1e-11 * rm, fmt("%.1e", dr / rm));
    check("P11: energy and momentum of particles + markers", std::abs(b[0] / a[0] - 1) < 1e-12 && std::abs(b[1] - a[1]) + std::abs(b[2] - a[2]) + std::abs(b[3] - a[3]) < 1e-11 * std::abs(a[1]),
          fmt("%.1e, %.1e", b[0] / a[0] - 1, (std::abs(b[1] - a[1]) + std::abs(b[2] - a[2]) + std::abs(b[3] - a[3])) / std::abs(a[1])));
    check("P11: electrons gained by the species = out - in = the charge the medium keeps", std::abs(dn - (H.ret_out - H.ret_in)) < 1e-11 * H.ret_out && std::abs(qs - dn) < 1e-11 * H.ret_out,
          fmt("out %.6f, in %.6f", H.ret_out, H.ret_in) + fmt(", qs - (out - in) = %.1e", qs - dn));
    // the noise left at a node with markers: return_density / sqrt(ppc) = 0.75 n_c plus less than one pair (0.1875 n_c)
    check("P11: the charge at the front leaves the medium up to the noise threshold", H.ret_out > 0.4 * tot[0] && H.ret_left < 60 * 0.9375 * dV && std::abs(H.ret_out + H.ret_left - tot[0]) < 1e-11 * tot[0],
          fmt("out %.3f, left %.3f of the charge", H.ret_out / tot[0], H.ret_left / tot[0]));
    check("P11: taken up: cold electrons only, below the charge of the column", H.ret_in > 0 && H.ret_in < tot[1] && H.ret_ein / H.ret_in * mc2 < 20,
          fmt("%.3f of the charge, mean energy %.1f eV", H.ret_in / tot[1], H.ret_ein / H.ret_in * mc2));
    (void)n0;
    // the temperature: 20 more exchanges with a new charge each, the markers set back to 100 eV; pairs within 0.5 um of the axis
    double e2[2] = {0, 0};
    for (int t = 0; t < 20; ++t) {
        std::vector<double> pt = pol;
        for (double& v : pt) v *= 1 + 0.3 * (t + 1);   // 0.42 n_c each: below the limit of a quarter of the heat of the markers
        M.P[0].upload(pt);
        H.mk.set(H.ste, std::vector<double>(H.mk.size(), TE / mc2));
        el.resize(0);                                  // only the new electrons
        H.return_electrons(d, comm, M, el, 2 + t, 0.1, true);
        const auto Y = el.get(Species::Y), W = el.get(Species::W);
        std::vector<double> u[3] = {el.get(Species::UX), el.get(Species::UY), el.get(Species::UZ)};
        for (size_t p = 0; p < W.size(); ++p) {
            if (std::abs(Y[p] / (2 * M_PI) * 0.8 - 3) > 0.5) continue;
            const double u2 = u[0][p] * u[0][p] + u[1][p] * u[1][p] + u[2][p] * u[2][p];
            e2[0] += W[p] * u2 / (std::sqrt(1 + u2) + 1); e2[1] += W[p];
        }
    }
    comm.allreduce_sum(e2, 2);
    const double T = e2[1] > 0 ? e2[0] / e2[1] / 1.5 * mc2 : 0;
    check("P11: temperature of the electrons that leave = the markers' 100 eV (10 %)", std::abs(T / TE - 1) < 0.1, fmt("%.1f eV from %.0f electrons", T, e2[1] / (0.5 * 3 * dV / 16)));
}

// P3: Cart3D, mix (small box)
void p3(Comm& comm) {
    write_state(comm, "ps_3d.h5", {{"z", -1, 0.1, 21}, {"x", -1, 0.2, 11}, {"y", -1, 0.2, 11}}, false);
    Config c = deck(R"(
grid { lambda0 = 0.8 um
  nx = 64
  ny = 12
  nz = 12
  dx = 0.05 um
  dy = 0.2 um
  dz = 0.2 um
  boundary_x = open
  t_end = 0.1 fs }
plasma_state { file = ps_3d.h5
  x_origin = 1.6 um
  y_origin = 1.2 um
  z_origin = 1.2 um }
species Al { element = Al
  plasma_state = Al }
species C { element = C
  plasma_state = C }
species electrons { charge = -1
  mass = 1
  plasma_state = electrons }
output { dir = out_plasma_state_3d
  every = 0 }
)");
    Simulation s(c, comm);
    s.init();
    const double k0 = 2 * M_PI / 0.8, dv = s.dom.cell_volume();
    double wdev = 0, qall = 0, aall = 0;
    Species& e = s.species[2];
    const auto X = e.get(Species::X), Y = e.get(Species::Y), Z = e.get(Species::Z), W = e.get(Species::W);
    for (size_t p = 0; p < W.size(); ++p) {
        const double z = X[p] / k0 - 1.6, x = Y[p] / k0 - 1.2, y = Z[p] / k0 - 1.2;
        const double ne = nal(z, x, y) * zal(z) + N_C * Z_C;
        wdev = std::max(wdev, std::abs(W[p] / (ne * dv) - 1));
    }
    for (Species& sp : s.species) {
        const auto Ws = sp.get(Species::W);
        std::vector<int> Zs;
        if (sp.zslot >= 0) Zs = sp.get_as<int>(sp.zslot);
        for (size_t p = 0; p < Ws.size(); ++p) { const double q = Zs.empty() ? sp.q : Zs[p]; qall += q * Ws[p]; aall += std::abs(q) * Ws[p]; }
    }
    wdev = comm.allreduce_max(wdev); qall = gsum(comm, qall); aall = gsum(comm, aall);
    const double nmac = gsum(comm, double(W.size()));
    check("P3 3D mix: electron weight = sum Zbar n_i dV", wdev < 1e-12 && nmac == 4000,
          fmt("max rel dev %.2e, electrons %g", wdev, nmac));
    check("P3 3D: neutral", std::abs(qall) / aall < 1e-13, fmt("%.2e", std::abs(qall) / aall));
}

// P4: deck errors
void p4() {
    const std::string head = "grid { geometry = rz\n lambda0 = 0.8 um\n nz = 8\n nr = 4\n dz = 0.1 um\n dr = 0.1 um\n t_end = 0.1 fs }\n"
                             "plasma_state { file = ps_rz.h5 }\n";
    const std::string el = "species electrons { charge = -1\n mass = 1\n plasma_state = electrons }\n";
    auto refused = [&](const std::string& text, const char* what) {
        bool thrown = false;
        std::string msg;
        try { deck(head + text); } catch (const std::exception& ex) { thrown = true; msg = ex.what(); }
        check(std::string("P4 refused: ") + what, thrown && msg.find("missing key") == std::string::npos, msg);
    };
    refused("species Al { plasma_state = Al\n mass = 49000 }\n" + el, "ion without element");
    refused("species Al { element = Al\n plasma_state = Al\n density = 1 }\n" + el, "density with plasma_state");
    refused("species Al { element = Al\n plasma_state = Al\n ppc_z = 2 }\n" + el, "different ppc");
    refused("species Al { element = Al\n plasma_state = Al }\n", "no electron species");
    refused("species Al { element = C\n plasma_state = Al }\n" + el, "element differs from the file");
    refused("species Al { element = Al\n plasma_state = Fe }\n" + el, "species not in the file");
}

// P5: laser.envelope = plasma_state (the hydro pulse continued from the cut). References: the textbook a0 of a linearly
// polarized laser, a0 = 0.85493 lambda[um] sqrt(I / 1e18 W/cm^2); the history of the file; the built-in Gaussian laser of
// the same FWHM, delayed so that its peak reaches the focus at the time of the file (laser.hpp, tested against paraxial
// theory in test_laser).
void p5() {
    const std::string g = "grid { geometry = rz\n modes = 2\n lambda0 = 0.8 um\n nz = 8\n nr = 4\n dz = 0.02 um\n dr = 0.1 um\n"
                          " boundary_z = open\n t_end = 0.1 fs }\n";       // dz: rip_cc stability with modes = 2 in the dense file
    const std::string sp = "species Al { element = Al\n plasma_state = Al }\n"
                           "species electrons { charge = -1\n mass = 1\n plasma_state = electrons }\n";
    const std::string ps = "plasma_state { file = ps_rz.h5\n z_origin = 3 um }\n";
    Config c = deck(g + ps + sp + "laser { envelope = plasma_state }\n");
    const LaserConfig& L = c.laser;
    const double k0 = 2 * M_PI / LAM, om = k0 * C_SI;          // code units: lengths k0 x, times omega0 t
    const double a0r = 0.85493 * 0.8 * std::sqrt(H_IPK * 1e-4 / 1e18);
    check("P5 laser: a0 from the peak intensity", std::abs(L.a0 / a0r - 1) < 1e-4, fmt("%.6f vs %.6f", L.a0, a0r));
    check("P5 laser: waist, focus = file focus + z_origin, round",
          std::abs(L.w0 / (3e-6 * k0) - 1) < 1e-12 && L.w0z == L.w0 && std::abs(L.xf / (4.5e-6 * k0) - 1) < 1e-12 &&
              L.tc == -L.xf && L.nenv == 1501, fmt("w0 %.6g xf %.6g", L.w0, L.xf));
    double ee = 0, ef = 0;
    LaserConfig G = L;                                         // the built-in Gaussian of the same pulse
    G.nenv = 0;
    G.tau = H_FW * om;
    G.tc = H_TP * om - L.xf;
    G.phase = std::fmod(H_TP * om, 2 * M_PI);                 // the table's carrier counts from the cut, the Gaussian's from its peak
    unsigned long long s = 12345;
    auto rnd = [&]() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return double(s >> 11) * (1.0 / 9007199254740992.0); };
    for (int k = 0; k < 20000; ++k) {
        const double t = rnd() * 300e-15;
        const double ref = std::sqrt(1e-12 + std::exp(-4 * std::log(2.0) * std::pow((t - H_TP) / H_FW, 2)));
        ee = std::max(ee, std::abs(L.envelope(t * om) - ref) / std::max(ref, 1e-3));   // relative above 1e-3 of the peak
        const double x = k % 7 == 0 ? L.xf : rnd() * 10e-6 * k0, y = (rnd() - 0.5) * 12e-6 * k0, z = (rnd() - 0.5) * 12e-6 * k0;
        const double tt = t * om + x;                          // near the pulse at the plane x
        ef = std::max(ef, std::abs(L.field_at(tt, x, y, z) - G.field_at(tt, x, y, z)) / L.a0);
    }
    check("P5 laser: envelope = sqrt(I / I_peak) of the file (log-linear, 0.2 fs points; relative above 1e-3)", ee < 1e-4, fmt("%.1e", ee));
    check("P5 laser: field = built-in Gaussian laser of the same pulse (focus, paraxial planes)", ef < 1e-4, fmt("%.1e of a0", ef));
    // refused
    write_state("ps_nh.h5", {{"z", -2, 0.1, 41}, {"r", 0, 0.1, 21}}, true, false);
    auto refused = [&](const std::string& text, const char* what) {
        bool thrown = false;
        std::string msg;
        try { deck(text); } catch (const std::exception& ex) { thrown = true; msg = ex.what(); }
        check(std::string("P5 refused: ") + what, thrown && msg.find("missing key") == std::string::npos, msg);
    };
    refused(g + ps + sp + "laser { envelope = plasma_state\n duration = 10 fs }\n", "duration with envelope = plasma_state");
    refused(g + "plasma_state { file = ps_nh.h5 }\n" + sp + "laser { envelope = plasma_state }\n", "file without laserHistory");
    std::string g1 = g;
    g1.replace(g1.find("0.8 um"), 6, "1.0 um");
    refused(g1 + ps + sp + "laser { envelope = plasma_state }\n", "wavelength of the run differs from the file");
    refused(g + ps + sp + "laser { envelope = plasma_state\n tfsf_x = 0.3 um }\n", "TFSF plane");
    refused(g + ps + sp + "laser { envelope = table\n a0 = 1\n duration = 10 fs\n waist = 1 um }\n", "unknown envelope");
    refused(g + sp + "laser { envelope = plasma_state }\n", "no plasma_state block");
}

}  // namespace

// P8: hybrid.switch_atoms (cold or neutral dense matter as markers): the file of P6 with Z = 0 for z < 0 (Zbar interpolated
// linearly to zal(0) between z = -0.1 and 0). Markers wherever n_i >= 0.3 n_c or n_e >= 2 n_c, particles elsewhere (never
// both); the neutral markers carry Z = 0 and no medium; with return_atoms (default switch_atoms) they stay markers through a
// marker step although their n_e = 0 is below return_density.
void p8(Comm& comm) {
    write_state(comm, "ps_hy0.h5", {{"z", -2, 0.1, 41}, {"x", -2, 0.1, 41}}, false, true);
    Config c = deck(R"(
grid { geometry = cartesian2d
  lambda0 = 0.8 um
  nx = 120
  ny = 60
  dx = 0.05 um
  dy = 0.1 um
  boundary_x = open
  t_end = 5 fs }
numerics { solver = irip
  shape = 2 }
plasma_state { file = ps_hy0.h5
  x_origin = 3 um
  y_origin = 3 um }
species Al { element = Al
  plasma_state = Al
  ppc_x = 2
  ppc_y = 2 }
species electrons { charge = -1
  mass = 1
  plasma_state = electrons
  ppc_x = 2
  ppc_y = 2 }
hybrid { plasma_state = Al
  element = Al
  switch_density = 2
  switch_atoms = 0.3
  ionization = true
  ppc_x = 2
  ppc_y = 2 }
output { dir = out_plasma_state_hy0
  every = 0 }
)");
    Simulation s(c, comm);
    s.init();
    const double k0 = 2 * M_PI / 0.8;
    auto zin = [](double zf) { return zf >= 0 ? zal(zf) : zf <= -0.1 ? 0.0 : zal(0) * (zf + 0.1) / 0.1; };
    auto inside = [](double zf, double xf) { return !(zf < -2 || zf > 2 || xf < -2 || xf > 2); };
    auto marker_pt = [&](double zf, double xf) {
        if (!inside(zf, xf)) return false;
        const double n = nal(zf, xf);
        return n >= 0.3 || n * zin(zf) >= 2;
    };
    double wrong = 0, npart = 0;
    for (size_t is = 0; is < 2; ++is) {
        Species& sp = s.species[is];
        const auto X = sp.get(Species::X), Y = sp.get(Species::Y);
        for (size_t p = 0; p < X.size(); ++p) { npart += 1; if (marker_pt(X[p] / k0 - 3, Y[p] / k0 - 3)) wrong += 1; }
    }
    Hybrid& H = *s.hybrid;
    auto neutral_dense = [&]() {
        const auto X = H.mk.get(Species::X), Y = H.mk.get(Species::Y);
        double n = 0;
        for (size_t p = 0; p < X.size(); ++p) {
            const double zf = X[p] / k0 - 3, xf = Y[p] / k0 - 3;
            if (zf < -0.2 && inside(zf, xf) && nal(zf, xf) >= 0.33) n += 1;
        }
        return gsum(comm, n);
    };
    double z0n = 0, zdev = 0;
    {
        const auto X = H.mk.get(Species::X), Y = H.mk.get(Species::Y), ZB = H.mk.get(H.szb);
        for (size_t p = 0; p < X.size(); ++p) {
            const double zf = X[p] / k0 - 3, xf = Y[p] / k0 - 3;
            if (!marker_pt(zf, xf)) wrong += 1;
            if (ZB[p] == 0) z0n += 1;
            zdev = std::max(zdev, std::abs(ZB[p] - zin(zf)));
        }
    }
    wrong = gsum(comm, wrong); z0n = gsum(comm, z0n); npart = gsum(comm, npart);
    zdev = comm.allreduce_max(zdev);
    // the return step directly (as P7): with the threshold 2 n_c on n_e = Z n_i exactly the markers with Z n_i < 2 and n_i < 0.3
    // (return_atoms = switch_atoms) become particles; the dense neutral ones stay
    const double nd0 = neutral_dense();
    const std::vector<double> ns = H.densities(s.dom, s.comm);
    double want = 0, nd_keep = 0;
    {
        const auto ZB = H.mk.get(H.szb);
        for (size_t p = 0; p < ZB.size(); ++p) {
            if (ZB[p] * ns[p] < 2 && ns[p] < 0.3) want += 1;
            if (ZB[p] == 0 && ns[p] >= 0.3) nd_keep += 1;
        }
    }
    want = gsum(comm, want); nd_keep = gsum(comm, nd_keep);
    const double got = gsum(comm, double(H.to_particles(s.dom, s.comm, s.species[1], s.species[0], ns, 2.0, 0, &ns)));
    double nd_left = 0;
    {
        const auto ZB = H.mk.get(H.szb);
        for (size_t p = 0; p < ZB.size(); ++p) if (ZB[p] == 0) nd_left += 1;
    }
    nd_left = gsum(comm, nd_left);
    check("P8 hybrid switch_atoms: markers where n_i >= 0.3 or n_e >= 2, particles elsewhere; neutral markers with Z = 0",
          wrong == 0 && z0n > 0 && npart > 0 && zdev < 1e-9, fmt("on the wrong side %g, neutral markers %.0f", wrong, z0n) + fmt(", Z dev %.1e", zdev));
    check("P8 hybrid return_atoms: exactly the markers with Z n_i < 2 and n_i < 0.3 become particles; the dense neutral ones stay",
          nd0 > 0 && nd_keep > 0 && got == want && nd_left >= nd_keep, fmt("converted %.0f (expected %.0f)", got, want) + fmt(", dense neutral kept %.0f", nd_keep));
}

// P10: two ion species of the file, Al and C, each with its kind of markers (decision 140): block hybrid takes Al, hybrid_ions C
// takes C. The switch is on the total n_e = Z_Al n_Al + Z_C n_C. Every marker of a kind carries its species' n_i dV and Zbar at
// its point; particles + markers = the electrons of all points; sum wp^2 dV = sum Z w. Then all markers go back to particles:
// the Al markers' ions to species Al, the C markers' ions to species C, electrons = sum Z w, momentum kept.
void p10(Comm& comm) {
    write_state(comm, "ps_hy10.h5", {{"z", -2, 0.1, 41}, {"x", -2, 0.1, 41}}, false);
    const double sw = 2.0;
    Config c = deck(R"(
grid { geometry = cartesian2d
  lambda0 = 0.8 um
  nx = 120
  ny = 60
  dx = 0.05 um
  dy = 0.1 um
  boundary_x = open
  t_end = 0.1 fs }
numerics { solver = irip
  shape = 2 }
plasma_state { file = ps_hy10.h5
  x_origin = 3 um
  y_origin = 3 um }
species Al { element = Al
  plasma_state = Al
  ppc_x = 2
  ppc_y = 2 }
species C { element = C
  plasma_state = C
  ppc_x = 2
  ppc_y = 2 }
species electrons { charge = -1
  mass = 1
  plasma_state = electrons
  ppc_x = 2
  ppc_y = 2 }
hybrid { plasma_state = Al
  element = Al
  switch_density = 2
  ppc_x = 2
  ppc_y = 2 }
hybrid_ions C { plasma_state = C
  element = C }
output { dir = out_plasma_state_hy10
  every = 0 }
)");
    Simulation s(c, comm);
    s.init();
    const double k0 = 2 * M_PI / 0.8, dv = s.dom.cell_volume() / 4;
    auto in = [](double zf, double xf) { return !(zf < -2 || zf > 2 || xf < -2 || xf > 2); };
    auto ne_of = [&](double zf, double xf) { return in(zf, xf) ? nal(zf, xf) * zal(zf) + N_C * Z_C : 0.0; };
    Hybrid& H = *s.hybrid;
    const auto X = H.mk.get(Species::X), Y = H.mk.get(Species::Y), W = H.mk.get(Species::W), ZB = H.mk.get(H.szb);
    const std::vector<int> kd = H.marker_kinds();
    double hyb = 0, below = 0, dev = 0, nk[2] = {0, 0}, pic = 0, above = 0;
    for (size_t p = 0; p < W.size(); ++p) {
        const double zf = X[p] / k0 - 3, xf = Y[p] / k0 - 3;
        hyb += ZB[p] * W[p];
        nk[kd[p] ? 1 : 0] += 1;
        if (ne_of(zf, xf) < sw) below += 1;
        const double n = kd[p] ? N_C : nal(zf, xf), z = kd[p] ? Z_C : zal(zf);
        dev = std::max(dev, std::max(std::abs(W[p] / (n * dv) - 1), std::abs(ZB[p] - z)));
    }
    {
        Species& e = s.species[2];
        const auto EX = e.get(Species::X), EY = e.get(Species::Y), EW = e.get(Species::W);
        for (size_t p = 0; p < EW.size(); ++p) {
            pic += EW[p];
            if (ne_of(EX[p] / k0 - 3, EY[p] / k0 - 3) >= sw) above += 1;
        }
    }
    double want = 0;
    for (int i = 0; i < 120; ++i)
        for (int j = 0; j < 60; ++j)
            for (int b = 0; b < 2; ++b)
                for (int a = 0; a < 2; ++a) want += ne_of((i + (a + 0.5) / 2) * 0.05 - 3, (j + (b + 0.5) / 2) * 0.1 - 3) * dv;
    double wsum = 0;
    {
        const std::vector<double> w2 = s.medium->wp2[0].host();
        for (int j = 0; j < s.dom.n[1]; ++j)
            for (int i = 0; i < s.dom.n[0]; ++i) wsum += w2[s.medium->wp2[0].idx(i, j, 0)] * s.dom.cell_volume();
    }
    pic = gsum(comm, pic); hyb = gsum(comm, hyb); above = gsum(comm, above); below = gsum(comm, below); wsum = gsum(comm, wsum);
    nk[0] = gsum(comm, nk[0]); nk[1] = gsum(comm, nk[1]);
    dev = comm.allreduce_max(dev);
    check("P10 two ion kinds: switch on the total n_e; Al and C markers at the same points; each w = n_i dV, Zbar of its species",
          above == 0 && below == 0 && nk[0] > 0 && nk[0] == nk[1] && dev < 1e-9,
          fmt("Al markers %.0f, C markers %.0f", nk[0], nk[1]) + fmt(", wrong side %g", above + below) + fmt(", max dev %.2e", dev));
    check("P10 two ion kinds: particles + markers = the electrons of all points; sum wp^2 dV = sum Z w",
          std::abs((pic + hyb) / want - 1) < 1e-12 && std::abs(wsum / hyb - 1) < 1e-12,
          fmt("%.2e", (pic + hyb) / want - 1) + fmt(", %.2e", wsum / hyb - 1));
    // all back to particles
    double mw[2] = {0, 0}, mp = 0, mz = 0;
    {
        const auto VX = H.mk.get(Species::UX);
        for (size_t p = 0; p < W.size(); ++p) {
            mw[kd[p] ? 1 : 0] += W[p];
            mp += W[p] * (H.kinds[size_t(kd[p])].M + ZB[p]) * VX[p];
            mz += ZB[p] * W[p];
        }
    }
    Species &al = s.species[0], &cs = s.species[1], &el = s.species[2];
    const size_t a0 = al.size(), c0 = cs.size(), e0 = el.size();
    const std::vector<double> ns = H.densities(s.dom, s.comm);
    H.to_particles(s.dom, s.comm, el, std::vector<Species*>{&al, &cs}, ns, 1000.0, 0);
    double iw[2] = {0, 0}, ew = 0, pp = 0, iq = 0;
    for (int k = 0; k < 2; ++k) {
        Species& sp = k ? cs : al;
        const auto UX = sp.get(Species::UX), SW = sp.get(Species::W);
        const auto Z = sp.get_as<int>(sp.zslot);
        for (size_t p = k ? c0 : a0; p < SW.size(); ++p) { iw[k] += SW[p]; pp += SW[p] * sp.m * UX[p]; iq += Z[p] * SW[p]; }
    }
    {
        const auto UX = el.get(Species::UX), EW = el.get(Species::W);
        for (size_t p = e0; p < EW.size(); ++p) { ew += EW[p]; pp += EW[p] * el.m * UX[p]; }
    }
    double v[10] = {mw[0], mw[1], mp, mz, iw[0], iw[1], ew, pp, iq, double(H.mk.size())};
    comm.allreduce_sum(v, 10);
    const double dp = std::abs(v[7] - v[2]) / (std::abs(v[2]) + 1e-300);
    check("P10 two ion kinds -> particles: Al ions = Al markers, C ions = C markers, electrons = sum Z w = ion charge, p_x kept",
          v[9] == 0 && std::abs(v[4] / v[0] - 1) < 1e-11 && std::abs(v[5] / v[1] - 1) < 1e-11 && std::abs(v[6] / v[3] - 1) < 1e-11 &&
          std::abs(v[8] / v[6] - 1) < 1e-11 && dp < 1e-11,
          fmt("Al %.1e", v[4] / v[0] - 1) + fmt(", C %.1e", v[5] / v[1] - 1) + fmt(", e %.1e", v[6] / v[3] - 1) + fmt(", p_x %.1e", dp));
}

// P12: held start (plasma_state.hold). A planar Al layer: n_e rises exponentially from 0.02 n_c to 4 n_c over 2 um, then flat; the
// laser of constant intensity from the cut on (1e14 W/cm^2). (a) At the release the time-averaged E_z^2 and the heat rate of the
// held plasma = the solution of the wave equation E'' + (1 - n / (1 + i nu)) E = 0 on the same profile (RK4 here, independent of the code).
// (b) The current of the loaded electrons plus the markers' medium = the current of the medium before. (c) After the release the wave
// goes on: E_z over the next periods = the run that stays held (collisionless medium, electrons cold), and without the velocity of
// the electrons (their drift removed) it does not. (d) Refused decks.
const double P12_L = 2.0, P12_N0 = 0.02, P12_N1 = 4.0;        // um, n_c
double n12(double z) { return z < -2 || z > 1.5 ? 0.0 : P12_N0 * std::exp(std::log(P12_N1 / P12_N0) * std::min(1.0, (z + 2) / P12_L)); }
void write_p12(const std::string& path) {
    h5::Id f = h5::create_file(path);
    for (auto kv : {std::make_pair("openPMD", "1.1.0"), std::make_pair("basePath", "/data/%T/"), std::make_pair("meshesPath", "meshes/"),
                    std::make_pair("iterationEncoding", "fileBased"), std::make_pair("iterationFormat", "state_%T.h5")})
        h5::attr(f, kv.first, kv.second);
    h5::attr(f, "openPMDextension", 0u);
    h5::Id it = h5::group(f, "data/0");
    h5::attr(it, "time", 0.0); h5::attr(it, "dt", 0.0); h5::attr(it, "timeUnitSI", 1.0);
    {
        h5::Id g = h5::group(it, "laserHistory");
        const std::vector<double> t{0, 1e-12}, I{1e18, 1e18};
        h5::Id ts = h5::dataset<double>(g, "time", {2}), is = h5::dataset<double>(g, "intensity", {2});
        h5::write(ts.get(), t.data(), {0}, {2}); h5::attr(ts, "unitSI", 1.0);
        h5::write(is.get(), I.data(), {0}, {2}); h5::attr(is, "unitSI", 1.0);
        h5::attr(g, "peakIntensity", 1e18); h5::attr(g, "wavelength", LAM); h5::attr(g, "waist", 1e-3); h5::attr(g, "focus", -2e-6);
    }
    h5::Id me = h5::group(it, "meshes");
    const int n = 1401;                                // -2 .. 1.5 um, 2.5 nm
    auto put = [&](const std::string& name, std::function<double(double)> fn, std::vector<double> ud, double usi) {
        std::vector<double> v(n);
        for (int i = 0; i < n; ++i) v[size_t(i)] = fn(-2 + 0.0025 * i);
        h5::Id ds = h5::dataset<double>(me, name, {hsize_t(n)});
        h5::write(ds.get(), v.data(), {0}, {hsize_t(n)});
        h5::attr(ds, "geometry", "cartesian"); h5::attr(ds, "dataOrder", "C"); h5::attr(ds, "axisLabels", std::vector<std::string>{"z"});
        h5::attr(ds, "gridSpacing", std::vector<double>{0.0025}); h5::attr(ds, "gridGlobalOffset", std::vector<double>{-2.0});
        h5::attr(ds, "gridUnitSI", 1e-6); h5::attr(ds, "timeOffset", 0.0);
        ud.resize(7, 0.0); h5::attr(ds, "unitDimension", ud);
        h5::attr(ds, "unitSI", usi); h5::attr(ds, "position", std::vector<double>{0.0});
    };
    const double nc = nc_si();
    put("Al_density", [&](double z) { return n12(z) / 10 * nc; }, {-3}, 1.0);
    put("Al_charge_state", [](double) { return 10.0; }, {}, 1.0);
    put("T_e", [](double) { return 0.0; }, {0, 0, 0, 0, 1}, 11604.518);
    put("T_i", [](double) { return 0.0; }, {0, 0, 0, 0, 1}, 11604.518);
}
std::string deck12(double nu, const std::string& hold, const std::string& tend) {
    return R"(
grid { geometry = cartesian2d
  lambda0 = 0.8 um
  nx = 300
  ny = 8
  dx = 0.02 um
  dy = 0.05 um
  boundary_x = open
  t_end = )" + tend + R"( }
numerics { solver = irip
  mover = implicit
  shape = 3 }
plasma_state { file = ps_p12.h5
  x_origin = 4 um
  hold = )" + hold + R"( }
laser { envelope = plasma_state
  polarization = z }
species Al { element = Al
  plasma_state = Al
  ppc_x = 4
  ppc_y = 2 }
species electrons { charge = -1
  mass = 1
  plasma_state = electrons
  ppc_x = 4
  ppc_y = 2 }
hybrid { plasma_state = Al
  element = Al
  switch_density = 2
  return_density = 0
  collisions = false
  collision_frequency = )" + std::to_string(nu) + R"(
  every = 100000
  ppc_x = 4
  ppc_y = 2 }
output { dir = out_plasma_state_p12
  every = 0 }
)";
}
// E_z (or a medium / particle current) along x at y = 0 of the whole box
std::vector<double> line12(Comm& comm, const Domain& d, const Field& F) {
    std::vector<double> l(size_t(d.N[0]), 0.0);
    const std::vector<double> h = F.host();
    if (d.off[1] == 0) for (int i = 0; i < d.n[0]; ++i) l[size_t(d.off[0] + i)] = h[size_t(F.idx(i, 0, 0))];
    comm.allreduce_sum(l.data(), int(l.size()));
    return l;
}
void p12(Comm& comm) {
    if (comm.rank == 0) write_p12("ps_p12.h5");
    comm.barrier();
    const double k0 = 2 * M_PI / 0.8, nu = 0.1;
    {   // (a) the held wave
        Config c = deck(deck12(nu, "200 fs", "300 fs"));
        Simulation s(c, comm);
        s.init();
        const double D = s.dom.dt(), T = c.pstate.hold;
        const long per = std::lround(2 * M_PI / D), n1 = long(std::ceil(T / D - 0.5)), n0 = n1 - 4 * per;
        while (s.istep < n0) s.step();
        std::vector<double> e2(300, 0.0);
        const double q0 = s.medium->dissipated, t0 = s.t;
        while (s.istep < n1) { s.step(); const std::vector<double> e = line12(comm, s.dom, s.fields->ez); for (int i = 0; i < 300; ++i) e2[size_t(i)] += e[size_t(i)] * e[size_t(i)] / double(4 * per); }
        const double q = (s.medium->dissipated - q0) / (s.t - t0);
        // wave equation from the vacuum behind the layer (outgoing wave) to the entrance
        using C = std::complex<double>;
        const C I(0, 1);
        const double x1 = 5.5 * k0, x0 = 0, dx = 0.0005 * k0;
        const int m = int(std::lround((x1 - x0) / dx));
        C E = std::exp(I * x1), G = I * E;                 // exp(-i t): outgoing exp(i x)
        std::vector<C> sol(size_t(m) + 1);
        sol[size_t(m)] = E;
        auto k2 = [&](double x) { return 1.0 - n12(x / k0 - 4) / (1.0 + I * nu); };
        for (int i = m; i > 0; --i) {
            const double x = x0 + i * dx, h = -dx;
            const C a1 = G, b1 = -k2(x) * E, a2 = G + 0.5 * h * b1, b2 = -k2(x + 0.5 * h) * (E + 0.5 * h * a1);
            const C a3 = G + 0.5 * h * b2, b3 = -k2(x + 0.5 * h) * (E + 0.5 * h * a2), a4 = G + h * b3, b4 = -k2(x + h) * (E + h * a3);
            E += h / 6 * (a1 + 2.0 * a2 + 2.0 * a3 + a4); G += h / 6 * (b1 + 2.0 * b2 + 2.0 * b3 + b4);
            sol[size_t(i) - 1] = E;
        }
        const C in = 0.5 * (E + G / I), out = 0.5 * (E - G / I);   // at x = 0
        const double a0 = c.all_lasers()[0].a0, abs_ref = 1 - std::norm(out / in) - std::norm(sol[size_t(m)] / in);
        double num = 0, den = 0;
        for (int i = 20; i < 280; ++i) {               // E_z at x = i h
            const double r = 0.5 * a0 * a0 * std::norm(sol[size_t(std::lround(i * s.dom.h[0] / dx))] / in);
            num += std::pow(e2[size_t(i)] - r, 2); den += r * r;
        }
        const double A = s.dom.L(1) * s.dom.h[2], abs_code = q / (0.5 * a0 * a0 * A);
        check("P12 held start: time-averaged E_z^2 of the held plasma = wave equation (RK4)", std::sqrt(num / den) < 0.02, fmt("rms %.2e", std::sqrt(num / den)));
        check("P12 held start: absorbed fraction = wave equation", std::abs(abs_code / abs_ref - 1) < 0.02, fmt("%.4f vs %.4f", abs_code, abs_ref));
        check("P12 held start: no particle before the release", gsum(comm, double(s.species[0].size() + s.species[1].size())) == 0 && s.held, "");
    }
    {   // (b), (c) the release: collisionless; the reference stays held
        Config cr = deck(deck12(0.0, "290 fs", "300 fs")), c = deck(deck12(0.0, "200 fs", "300 fs"));
        // the same light in both: the envelope is constant after the ramp
        Simulation r(cr, comm), s(c, comm), z(c, comm);
        r.init(); s.init(); z.init();
        const double D = s.dom.dt();
        const long n1 = long(std::ceil(c.pstate.hold / D - 0.5)), per = std::lround(2 * M_PI / D);
        while (s.istep < n1) { r.step(); s.step(); z.step(); }
        const std::vector<double> J0 = line12(comm, s.dom, s.medium->J[2]);
        s.step(); r.step(); z.step();
        {   // z: the drift taken away again (cold electrons: u_z is the drift alone) one step after the release
            std::vector<double> u = z.species[1].get(Species::UZ);
            for (double& x : u) x = 0;
            z.species[1].set(Species::UZ, u);
        }
        double es = 0, ez = 0, den = 0;
        const std::vector<double> x = s.species[1].get(Species::X);
        const double np = gsum(comm, double(x.size()));
        for (long k = 0; k < 6 * per; ++k) {
            r.step(); s.step(); z.step();
            const std::vector<double> a = line12(comm, r.dom, r.fields->ez), b = line12(comm, s.dom, s.fields->ez), cc = line12(comm, z.dom, z.fields->ez);
            for (size_t i = 0; i < a.size(); ++i) { es += std::pow(b[i] - a[i], 2); ez += std::pow(cc[i] - a[i], 2); den += a[i] * a[i]; }
        }
        es = std::sqrt(es / den); ez = std::sqrt(ez / den);
        check("P12 release: the wave goes on as in the run that stays held (6 periods); without the electrons' velocity it does not",
              np > 0 && !s.held && r.held && es < 0.02 && ez > 5 * es, fmt("rms %.2e, without %.2e", es, ez));
        const double g = s.gauss_drift();
        check("P12 release: Gauss law", g < 1e-11, fmt("%.1e", g));
        (void)J0;
    }
    auto refused = [&](const char* what, const std::string& text) {
        std::string msg;
        bool thrown = false;
        try { deck(text); } catch (const std::exception& e) { thrown = true; msg = e.what(); }
        check(std::string("P12 refused: ") + what, thrown && msg.find("hold") != std::string::npos, msg);
    };
    auto rep = [](std::string t, const std::string& a, const std::string& b) { return t.replace(t.find(a), a.size(), b); };
    if (comm.size == 1) {
        refused("p polarization", rep(deck12(0, "200 fs", "300 fs"), "polarization = z", "polarization = y"));
        refused("explicit mover", rep(deck12(0, "200 fs", "300 fs"), "mover = implicit", "mover = explicit"));
        refused("shorter than the ramp", deck12(0, "20 fs", "300 fs"));
        refused("longer than the run", deck12(0, "200 fs", "150 fs"));
    }
}

void test_plasma_state(Comm& comm) {
    int z[2];
    double f[2];
    const int n = plasma_state_charges(3.25, 13, false, z, f);
    check("P0 mix 3.25: 3 (0.75) and 4 (0.25)", n == 2 && z[0] == 3 && z[1] == 4 && std::abs(f[0] - 0.75) < 1e-15 && std::abs(f[1] - 0.25) < 1e-15, "");
    const int m = plasma_state_charges(14.2, 13, false, z, f);
    check("P0 mix clamps to Z_nuc", m == 1 && z[0] == 13 && f[0] == 1, "");
    const int r = plasma_state_charges(3.5, 13, true, z, f);
    check("P0 round 3.5 -> 4", r == 1 && z[0] == 4, "");
    p1(comm);
    p2(comm);
    p3(comm);
    p6(comm);
    p7(comm);
    p8(comm);
    p10(comm);
    p11(comm);
    p12(comm);
    if (comm.size == 1) { p4(); p5(); }
}
#else
void test_plasma_state(Comm&) { std::printf("  (test_plasma_state skipped: no HDF5)\n"); }
#endif
