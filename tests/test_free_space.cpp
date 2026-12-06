// numerics.free_space (decision 127, docs/specs/luminosity.md): open transverse boundaries for the field each beam feels.
#include <cmath>
#include <complex>
#include <cstdio>
#include "common.hpp"
#include "free_space.hpp"
#include "sim.hpp"

// The free-space field of a 2D Gaussian charge (sigma_a along y, sigma_b along z) per unit line charge, the integral of
// Bassetti-Erskine: E_y = y / (2 pi) int_0^inf exp(-y^2/(a+q) - z^2/(b+q)) / ((a+q)^{3/2} (b+q)^{1/2}) dq, a = 2 sigma_a^2,
// b = 2 sigma_b^2 (E_z: a and b exchanged in the powers), by the trapezoidal rule in v = ln q.
static double gauss_field(double y, double z, double sa, double sb, int comp) {
    const double a = 2 * sa * sa, b = 2 * sb * sb;
    const double v0 = std::log(1e-8 * std::min(a, b)), v1 = std::log(1e8 * std::max(a, b));
    const int n = 40000;
    double s = 0;
    for (int l = 0; l <= n; ++l) {
        const double q = std::exp(v0 + (v1 - v0) * l / n), A = a + q, B = b + q;
        const double f = q * std::exp(-y * y / A - z * z / B) / (comp == 1 ? A * std::sqrt(A * B) : B * std::sqrt(A * B));
        s += (l == 0 || l == n ? 0.5 : 1.0) * f;
    }
    return (comp == 1 ? y : z) / (2 * M_PI) * s * (v1 - v0) / n;
}

// F1. The lattice Green function of the 5-point operator in free space (h_y / h_z = 40): far from the source its field is
//     that of a line charge, 1 / (2 pi r), along y, along z and on a diagonal (lattice corrections ~ (h / r)^2).
static void fs_green() {
    const int ny = 64, nz = 1600;
    const double hy = 1, hz = 0.025;
    const std::vector<double> G = FreeSpace::green_free(ny, nz, hy, hz);
    const int W = 2 * ny + 1;
    auto g = [&](int m, int n) { return G[size_t(n + nz) * W + size_t(m + ny)]; };
    const double ey = -(g(41, 0) - g(40, 0)) / hy, ry = 1 / (2 * M_PI * 40.5 * hy);
    const double ez = -(g(0, 1201) - g(0, 1200)) / hz, rz = 1 / (2 * M_PI * 1200.5 * hz);
    const double yd = 30.5 * hy, zd = 800 * hz, ed = -(g(31, 800) - g(30, 800)) / hy, rd = yd / (2 * M_PI * (yd * yd + zd * zd));
    const double e = std::max(std::abs(ey / ry - 1), std::max(std::abs(ez / rz - 1), std::abs(ed / rd - 1)));
    check("free_space F1: lattice Green function (h_y / h_z = 40) far field = 1 / (2 pi r) along y, z and a diagonal", e < 2e-3,
          fmt("max relative error %.1e (y %.1e)", e, ey / ry - 1));
}

// The periodic field of rho minus its mean (the iRIP field with slice_neutral), independently: a direct DFT, the 5-point
// eigenvalues, E = -grad phi on the staggered points (E_y at j + 1/2, E_z at k + 1/2).
static void periodic_field(const std::vector<double>& rho, int ny, int nz, double hy, double hz, std::vector<double>& ey,
                           std::vector<double>& ez) {
    using cd = std::complex<double>;
    std::vector<cd> a(rho.begin(), rho.end()), b(a.size());
    auto dft = [&](int sign) {
        for (int k = 0; k < nz; ++k)                         // along y
            for (int q = 0; q < ny; ++q) {
                cd s = 0;
                for (int j = 0; j < ny; ++j) s += a[size_t(k) * ny + j] * std::polar(1.0, sign * 2 * M_PI * double(q) * j / ny);
                b[size_t(k) * ny + q] = s;
            }
        for (int j = 0; j < ny; ++j)                         // along z
            for (int p = 0; p < nz; ++p) {
                cd s = 0;
                for (int k = 0; k < nz; ++k) s += b[size_t(k) * ny + j] * std::polar(1.0, sign * 2 * M_PI * double(p) * k / nz);
                a[size_t(p) * ny + j] = s;
            }
    };
    dft(-1);
    for (int p = 0; p < nz; ++p)
        for (int q = 0; q < ny; ++q) {
            const double sy = std::sin(M_PI * q / ny), sz = std::sin(M_PI * p / nz);
            const double lam = 4 * sy * sy / (hy * hy) + 4 * sz * sz / (hz * hz);
            a[size_t(p) * ny + q] = lam > 0 ? a[size_t(p) * ny + q] / lam : 0.0;
        }
    dft(+1);
    ey.assign(rho.size(), 0); ez.assign(rho.size(), 0);
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j) {
            const double phi = a[size_t(k) * ny + j].real() / (double(ny) * nz);
            const double py = a[size_t(k) * ny + (j + 1) % ny].real() / (double(ny) * nz);
            const double pz = a[size_t((k + 1) % nz) * ny + j].real() / (double(ny) * nz);
            ey[size_t(k) * ny + j] = -(py - phi) / hy;
            ez[size_t(k) * ny + j] = -(pz - phi) / hz;
        }
}

// The field of a flat Gaussian slice (sigma 1 x 0.025, cells sigma / 8) in a periodic box of +-9 x +-nh sigma: the periodic
// field (independent DFT) plus the correction of FreeSpace (set 0, rho from a uniform jx); E_y at y = 0.56, 1.06, 2.06 sigma_y
// and E_z at z = 5.06 sigma_z on the beam's axes, relative to the continuum field. per: the periodic field alone.
static void ribbon(Comm& comm, int nh, double out[4], double per[4]) {
    const double sa = 1, sb = 0.025, hy = sa / 8, hz = sb / 8;
    const int ny = 144, nz = int(std::lround(2 * nh * sb / hz)), jc = ny / 2, kc = nz / 2;
    Domain d;
    d.N[0] = d.n[0] = 3; d.N[1] = d.n[1] = ny; d.N[2] = d.n[2] = nz;
    d.h[0] = 1; d.h[1] = hy; d.h[2] = hz;
    d.solver = Solver::IRip;
    std::vector<double> rho(size_t(ny) * nz);
    double lam = 0;
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j) {
            const double y = (j - jc) * hy, z = (k - kc) * hz;
            rho[size_t(k) * ny + j] = std::exp(-0.5 * y * y / (sa * sa) - 0.5 * z * z / (sb * sb));
            lam += rho[size_t(k) * ny + j] * hy * hz;
        }
    Field jx(d);
    std::vector<double> v = jx.host();
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < 3; ++i) v[jx.idx(i, j, k)] = rho[size_t(k) * ny + j];
    jx.upload(v);
    FreeSpace fs(d);
    fs.from_current(0, jx, d, comm);
    fs.solve(0, d, comm);
    Fields f(d);
    fs.apply(f, 0, +1);
    H Cy(f.ey), Cz(f.ez);
    std::vector<double> ey, ez;
    periodic_field(rho, ny, nz, hy, hz, ey, ez);
    const int js[3] = {4, 8, 16};
    for (int q = 0; q < 3; ++q) {
        const int j = jc + js[q];
        const double r = lam * gauss_field((js[q] + 0.5) * hy, 0, sa, sb, 1), p = ey[size_t(kc) * ny + j];
        out[q] = (p + Cy(1, j, kc)) / r - 1;
        per[q] = p / r - 1;
    }
    const int k = kc + 40;
    const double r = lam * gauss_field(0, 40.5 * hz, sa, sb, 2), p = ez[size_t(k) * ny + jc];
    out[3] = (p + Cz(1, jc, k)) / r - 1;
    per[3] = p / r - 1;
}

// F2. A flat slice (sigma_y / sigma_z = 40) in the boxes +-30 and +-60 sigma_z: periodic field + correction = the continuum
//     free-space field (Bassetti-Erskine integral) to the discretization error, the same in both boxes; the periodic field
//     alone is far off in the +-30 sigma_z box (the vertical images strengthen E_y).
static void fs_ribbon(Comm& comm) {
    double a[4], pa[4], b[4], pb[4];
    ribbon(comm, 30, a, pa);
    ribbon(comm, 60, b, pb);
    double e = 0, dd = 0;
    for (int q = 0; q < 4; ++q) { e = std::max(e, std::max(std::abs(a[q]), std::abs(b[q]))); dd = std::max(dd, std::abs(a[q] - b[q])); }
    check("free_space F2: flat slice (40:1) in +-30 and +-60 sigma_z boxes: periodic field + correction = continuum free-space "
          "field (Bassetti-Erskine) at 0.5-2 sigma_y and 5 sigma_z, box-independent",
          e < 5e-3 && dd < 1e-3 && pa[1] > 0.5,
          fmt("max error %.1e, box difference %.1e", e, dd) + fmt(", periodic alone at sigma_y: %+.2f (+-30), %+.2f (+-60)", pa[1], pb[1]));
}

// F3. In a simulation: probe positrons (weight 1e-20, u = -1e4) cross a rigid flat electron beam (u = +1e4, sigma 0.3 x 0.25 x 0.025,
//     beam_split, slice_neutral, iRIP, filter 2 along x) at y = 0.5, 1, 2 sigma_y above its axis. Their kick
//     du_y = q_p Q y I(y) / (2 pi) (E + v x B = 2 E_y, relative speed 2: int Lambda dt = Q / 2) against the continuum, with
//     numerics.free_space in boxes of +-10 and +-20 sigma_z; without it the +-10 box is off.
static void probe_kicks(Comm& comm, bool fs, int nh, double rel[3]) {
    const double sx = 0.3, sa = 0.25, sb = 0.025, n0 = 0.01;
    Config c;
    c.N[0] = 64; c.N[1] = 80; c.N[2] = 2 * nh * 5;
    c.h[0] = 0.1; c.h[1] = sa / 5; c.h[2] = sb / 5;
    c.periodic[0] = false;
    c.solver = Solver::IRip;
    c.slice_neutral = true;
    c.beam_split = true;
    c.free_space = fs;
    c.reach_perp = 2;
    c.filter_passes = 2; c.filter_xonly = true;
    c.t_end = 34 * c.h[0];
    const double yc = 0.5 * c.N[1] * c.h[1], zc = 0.5 * c.N[2] * c.h[2];
    SpeciesConfig bm;
    bm.name = "beam"; bm.q = -1; bm.m = 1; bm.density = n0;
    bm.ppc[0] = 1; bm.ppc[1] = 1; bm.ppc[2] = 1;
    for (int a = 0; a < 3; ++a) { bm.rmin[a] = -1e300; bm.rmax[a] = 1e300; }
    bm.u0[0] = 1e4;
    bm.rigid_until = 1e300;
    char e[256];
    std::snprintf(e, sizeof e, "gauss(x - 2, %g) * gauss(y - %.12g, %g) * gauss(z - %.12g, %g)", sx, yc, sa, zc, sb);
    bm.density_fn = Expr(e, {"x", "y", "z"}, nullptr);
    bm.self_field = true;
    c.species.push_back(bm);
    SpeciesConfig pr;
    pr.name = "probe"; pr.q = 1; pr.m = 1; pr.density = 0;
    c.species.push_back(pr);
    c.check();
    Simulation sim(c, comm);
    sim.init();
    std::vector<double> h[Species::NC];
    const double off[3] = {0.5, 1, 2};
    for (int q = 0; q < 3; ++q) {
        h[Species::X].push_back(5.4); h[Species::Y].push_back(yc + off[q] * sa); h[Species::Z].push_back(zc);
        h[Species::UX].push_back(-1e4); h[Species::UY].push_back(0); h[Species::UZ].push_back(0);
        h[Species::W].push_back(1e-20);
    }
    if (comm.rank == 0) sim.species[1].append(h);
    while (!sim.finished()) sim.step();
    const std::vector<double> y = sim.species[1].get(Species::Y), uy = sim.species[1].get(Species::UY);
    // the beam's charge: n0 q (2 pi)^{3/2} sx sa sb (the macro-particles carry the density on the cell lattice)
    const double Q = -n0 * std::pow(2 * M_PI, 1.5) * sx * sa * sb;
    for (int q = 0; q < 3; ++q) rel[q] = q < int(uy.size()) ? uy[size_t(q)] / (Q * gauss_field(off[q] * sa, 0, sa, sb, 1)) - 1 : 1e9;
    (void)y;
}

static void fs_probe(Comm& comm) {
    double a[3], b[3], p[3];
    probe_kicks(comm, true, 10, a);
    probe_kicks(comm, true, 20, b);
    probe_kicks(comm, false, 10, p);
    double e = 0, dd = 0;
    for (int q = 0; q < 3; ++q) { e = std::max(e, std::max(std::abs(a[q]), std::abs(b[q]))); dd = std::max(dd, std::abs(a[q] - b[q])); }
    check("free_space F3: probes crossing a flat beam (10:1): kick = continuum (Bassetti-Erskine) with free_space in +-10 and "
          "+-20 sigma_z boxes; without it the +-10 box is off",
          e < 3e-2 && dd < 5e-3 && std::abs(p[1]) > 0.1,
          fmt("max error %.1e, box difference %.1e", e, dd) + fmt(", periodic +-10 at sigma_y: %+.2f (0.5 sigma: %+.2f)", p[1], p[0]));
}

void test_free_space(Comm& comm) {
    if (comm.size != 1) return;
    fs_green();
    fs_ribbon(comm);
    fs_probe(comm);
}
