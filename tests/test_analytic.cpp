// Analytic lasers (decision 129, docs/specs/analytic_laser.md, src/analytic_laser.hpp) and the bunching diagnostic:
// A1 the field against the paraxial beam of the grid laser (LaserConfig::field_at, independent code), div E with and without
//    the longitudinal components;
// A2 RZ: the analytic pulse against the same Gaussian launched on the grid in vacuum: E at points near the focus, and the
//    ionization yield of a dilute hydrogen gas (grid laser; analytic on the same grid; analytic on a grid 8 times coarser
//    along z, where only the sub-steps resolve the carrier);
// A3 the drift of electrons born in a side-injected UV pulse (266 nm, main step lambda0 / 8 = 3 carrier periods) against
//    -int_{t_b}^inf E dt at their birth point (u + q a conserved), sub-steps 32 and 128 per period;
// A4 the bunching factor of a density modulation n (1 + m cos(k x)): b = m / 2 at k, ~0 elsewhere;
// A5 deck checks.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include "common.hpp"
#include "deck.hpp"
#include "analytic_laser.hpp"
#include "sim.hpp"
#include "fsutil.hpp"

namespace {
Config deck_config(const std::string& text, const std::string& path) {
    make_dirs("an_tmp_out");
    if (FILE* f = std::fopen(path.c_str(), "w")) { std::fputs(text.c_str(), f); std::fclose(f); }
    Deck dk = Deck::read(path);
    dk.apply_standard_names();
    return Config::from_deck(dk);
}
int idx(Simulation& s, const char* name) {
    for (size_t i = 0; i < s.cfg.species.size(); ++i)
        if (s.cfg.species[i].name == name) return int(i);
    return -1;
}
unsigned long long lcg = 12345;
double urand() { lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL; return double(lcg >> 11) / 9007199254740992.0; }

// A1 -------------------------------------------------------------------------------------------------------------------------
void a1_formula(Comm& comm) {
    // a Cart3D deck with a grid laser along x (z polarization, focus at x_f, peak through x = 0 at t = delay) and the same pulse
    // as an analytic laser: t_peak = delay + x_f / c, cep = 90 deg (the grid laser is sin(t' + Gouy + phase), ours cos(... - cep))
    const std::string base =
        "grid {\n lambda0 = 0.8 um\n nx = 16\n ny = 16\n nz = 16\n dx = 0.1 um\n dy = 0.2 um\n dz = 0.2 um\n boundary_x = open\n t_end = 1 fs\n}\n"
        "laser {\n a0 = 0.7\n polarization = z\n duration = 6 fs\n waist = 1.6 um\n waist_z = 1.6 um\n focus = 5 um\n delay = 12 fs\n}\n"
        "analytic_laser {\n wavelength = 0.8 um\n a0 = 0.7\n waist = 1.6 um\n x_focus = 5 um\n y_focus = 1.6 um\n z_focus = 1.6 um\n"
        " direction = x\n polarization = z\n duration = 6 fs\n t_peak = 28.67820476 fs\n cep = 90 deg\n LONG\n}\n"
        "output {\n dir = an_tmp_out\n}\n";
    // t_peak = 12 fs + 5 um / c = 12 + 16.67820476 fs
    auto with = [&](const char* lon) { std::string t = base; t.replace(t.find("LONG"), 4, lon); return t; };
    Config c = deck_config(with("longitudinal = true"), tmp_deck("an_tmp.deck"));
    set_analytic_lasers(c.analytic, c.dt());
    const double k0 = 2 * M_PI / c.lambda0, tscale = 299792458.0 * k0;
    double emax = 0, peak = 0;
    lcg = 99;
    for (int q = 0; q < 2000; ++q) {
        const double x = (5e-6 + (urand() - 0.5) * 30e-6) * k0, y = (1.6e-6 + (urand() - 0.5) * 6e-6) * k0, z = (1.6e-6 + (urand() - 0.5) * 6e-6) * k0;
        const double t = (12e-15 + (urand() - 0.5) * 20e-15) * tscale + x;          // within the pulse at this x
        const double r[3] = {x, y, z};
        double E[3], B[3];
        analytic_field_point(r, t, E, B);
        const double ref = c.laser.field_at(t, x, y, z);
        emax = std::max(emax, std::fabs(E[2] - ref));
        peak = std::max(peak, std::fabs(ref));
    }
    check("A1 analytic E_pol = paraxial grid-laser formula (LaserConfig::field_at)", emax < 1e-9 * peak && peak > 0.3,
          fmt("max |diff| / peak = %.2e (peak %.3f)", emax / peak, peak));
    // div E by central differences at off-axis points near the focus, with and without the longitudinal components
    double dv[2] = {0, 0};
    for (int lon = 0; lon < 2; ++lon) {
        Config cl = deck_config(with(lon ? "longitudinal = true" : "longitudinal = false"), tmp_deck("an_tmp.deck"));
        set_analytic_lasers(cl.analytic, cl.dt());
        const double h = 1e-3;
        double m = 0, scale = 0;
        for (int q = 0; q < 200; ++q) {
            const double x0 = (5e-6 + (urand() - 0.5) * 4e-6) * k0, y0 = (1.6e-6 + (urand() - 0.5) * 2e-6) * k0, z0 = (1.6e-6 + (urand() - 0.5) * 2e-6) * k0;
            const double t = 12e-15 * tscale + x0;
            double d = 0;
            for (int a = 0; a < 3; ++a) {
                double rp[3] = {x0, y0, z0}, rm[3] = {x0, y0, z0}, Ep[3], Em[3], B[3];
                rp[a] += h; rm[a] -= h;
                analytic_field_point(rp, t, Ep, B);
                analytic_field_point(rm, t, Em, B);
                d += (Ep[a] - Em[a]) / (2 * h);
            }
            const double r[3] = {x0, y0, z0};
            double E[3], B[3];
            analytic_field_point(r, t, E, B);
            m = std::max(m, std::fabs(d));
            scale = std::max(scale, std::fabs(E[2]));
        }
        dv[lon] = m / scale;
    }
    check("A1 div E / (k |E|): longitudinal components remove the first order", dv[1] < 0.1 * dv[0],
          fmt("without %.2e, with %.2e", dv[0], dv[1]));
    (void)comm;
}

// A2 -------------------------------------------------------------------------------------------------------------------------
// RZ vacuum box 24 x 6 um, a pulse of a0 along z polarised along x, focused at z = 12 um, peak through z = 0 at 20 fs
std::string rz_deck(int nz, bool grid_laser, bool analytic, bool gas, double a0, const char* dir) {
    char b[4096];
    std::snprintf(b, sizeof b,
        "grid {\n geometry = rz\n modes = 2\n lambda0 = 0.8 um\n nz = %d\n nr = 120\n dz = %.10g um\n dr = 0.1 um\n boundary_z = open\n"
        " boundary_r = absorbing\n r_absorber_cells = 8\n t_end = 75 fs\n}\n"
        "numerics {\n solver = irip\n shape = 1\n seed = 3\n}\n"
        "%s%s%s"
        "output {\n dir = %s\n every = 100000\n}\n",
        nz, 24.0 / nz,
        grid_laser ? "laser {\n a0 = A0\n polarization = x\n duration = 10 fs\n waist = 3 um\n focus = 12 um\n delay = 20 fs\n}\n" : "",
        analytic ? "analytic_laser {\n wavelength = 0.8 um\n a0 = A0\n waist = 3 um\n z_focus = 12 um\n direction = z\n polarization = x\n"
                   " duration = 10 fs\n t_peak = 60.02769143 fs\n cep = 90 deg\n}\n" : "",
        gas ? "species hydrogen {\n element = H\n ionization = adk\n ionization_electrons = electrons\n ionization_current = false\n"
              " density = 1e-7\n zmin = 10 um\n zmax = 14 um\n rmax = 1 um\n ppc_z = 2\n ppc_r = 4\n ppc_theta = 8\n mobile = false\n}\n"
              "species electrons {\n charge = -1\n mass = 1\n density = 0\n mobile = false\n}\n" : "",
        dir);
    std::string t = b;
    char a[64];
    std::snprintf(a, sizeof a, "%.10g", a0);
    for (size_t p; (p = t.find("A0")) != std::string::npos;) t.replace(p, 2, a);
    return t;
}
void a2_grid_vs_analytic(Comm& comm) {
    // (a) fields: the grid laser at t = 60 fs (peak at the focus) against the analytic pulse at the same time
    {
        Config c = deck_config(rz_deck(960, true, false, false, 0.05, "an_tmp_out"), tmp_deck("an_tmp.deck"));
        c.t_end = 60e-15 * 299792458.0 * 2 * M_PI / c.lambda0;
        Simulation s(c, comm);
        s.init();
        while (!s.finished()) s.step();
        Config ca = deck_config(rz_deck(960, false, true, false, 0.05, "an_tmp_out"), tmp_deck("an_tmp.deck"));
        set_analytic_lasers(ca.analytic, ca.dt());
        const double k0 = 2 * M_PI / c.lambda0;
        // E of the grid against the analytic pulse at the time t + shift (diagnostic scan of the shift over [-dt, dt])
        auto diff = [&](double shift, double& peak) {
            double emax = 0;
            peak = 0;
            for (int iz = 0; iz < 41; ++iz)
                for (int ir = 0; ir < 6; ++ir) {
                    const double z = (11e-6 + iz * 0.05e-6) * k0, x = ir * 0.4e-6 * k0, y = 0.13e-6 * k0;
                    double E[3], B[3], Ea[3], Ba[3];
                    if (z < s.dom.lo(0) || z >= s.dom.hi(0)) continue;
                    rz_gather_point(*s.rz, z, x, y, E, B, s.cfg.order);
                    const double r[3] = {z, x, y};
                    analytic_field_point(r, s.t + shift, Ea, Ba);
                    emax = std::max(emax, std::fabs(E[1] - Ea[1]));
                    peak = std::max(peak, std::fabs(Ea[1]));
                }
            return comm.allreduce_max(emax);
        };
        double peak = 0, best = 1e300, bs = 0;
        for (int q = -8; q <= 8; ++q) {
            double pk;
            const double e = diff(q * s.dom.dt() / 8, pk);
            if (e < best) { best = e; bs = q / 8.0; }
        }
        const double v[2] = {diff(0.0, peak), comm.allreduce_max(peak)};
        std::printf("    A2 field: smallest difference %.2e of the peak at a shift of %.3f dt (at 0: %.2e)\n", best / v[1], bs, v[0] / v[1]);
        for (int ir = 0; ir < 6; ++ir) {            // per radius: max difference, max |E_grid|, max |E_an|
            double m[3] = {0, 0, 0};
            for (int iz = 0; iz < 41; ++iz) {
                const double z = (11e-6 + iz * 0.05e-6) * k0, x = ir * 0.4e-6 * k0, y = 0.13e-6 * k0;
                double E[3], B[3], Ea[3], Ba[3];
                if (z < s.dom.lo(0) || z >= s.dom.hi(0)) continue;
                rz_gather_point(*s.rz, z, x, y, E, B, s.cfg.order);
                const double r[3] = {z, x, y};
                analytic_field_point(r, s.t, Ea, Ba);
                m[0] = std::max(m[0], std::fabs(E[1] - Ea[1])); m[1] = std::max(m[1], std::fabs(E[1])); m[2] = std::max(m[2], std::fabs(Ea[1]));
            }
            for (double& q : m) q = comm.allreduce_max(q);
            std::printf("    A2 r = %.1f um: max diff %.3e, max |E_grid| %.4e, max |E_an| %.4e\n", ir * 0.4, m[0], m[1], m[2]);
        }
        check("A2 RZ grid laser vs analytic pulse at the focus: E_x", v[0] < 1.5e-2 * v[1] && v[1] > 0.04,
              fmt("max |E_grid - E_an| / peak = %.2e (dz = lambda/32, dr = lambda/8)", v[0] / v[1]));
    }
    // (b) ionization yield of dilute hydrogen at the focus
    auto yield = [&](int nz, bool grid, bool an) {
        Config c = deck_config(rz_deck(nz, grid, an, true, 0.010, "an_tmp_out"), tmp_deck("an_tmp.deck"));
        Simulation s(c, comm);
        s.init();
        while (!s.finished()) s.step();
        const int h = idx(s, "hydrogen");
        Species& H = s.species[size_t(h)];
        const std::vector<int> z = H.get_as<int>(H.zslot);
        double v[2] = {0, double(z.size())};
        for (int q : z) v[0] += q;
        comm.allreduce_sum(v, 2);
        return std::make_pair(v[0], v[1]);
    };
    const auto g = yield(960, true, false), a = yield(960, false, true), ac = yield(120, false, true);
    const double fg = g.first / g.second, fa = a.first / a.second, fc = ac.first / ac.second;
    const double sg = std::sqrt(fg * (1 - fg) / g.second);
    std::printf("    A2 yields: grid laser %.4f (N = %.0f), analytic %.4f, analytic on dz = lambda/4 %.4f (sigma %.4f)\n", fg, g.second, fa, fc, sg);
    check("A2 ionization yield: analytic = grid laser", std::fabs(fa - fg) < 4 * sg * std::sqrt(2.0) + 0.05 * fg && fg > 0.05 && fg < 0.95,
          fmt("rel. diff %.3f", (fa - fg) / fg));
    check("A2 ionization yield: analytic on a grid 8x coarser in z (carrier only in the sub-steps)",
          std::fabs(fc - fa) < 4 * sg * std::sqrt(2.0) + 0.02 * fa, fmt("rel. diff %.3f", (fc - fa) / fa));
}

// A3 -------------------------------------------------------------------------------------------------------------------------
// a periodic Cart3D box of 1 um^3 (dx = lambda0 / 8); hydrogen in the plane y = 0.5 um; a 266 nm pulse along +y polarised
// along z (side injection), w0 = 4 um, focus at the atoms; electrons born in it drift with u_z = -int_{t_b}^inf E_z dt
void a3_drift(Comm& comm) {
    double err[2] = {0, 0};
    long nb[2] = {0, 0};
    double a0 = 0.004;
    for (int pass = 0; pass < 2; ++pass) {
        const int sub = pass ? 128 : 32;
        char b[4096];
        std::snprintf(b, sizeof b,
            "grid {\n lambda0 = 0.8 um\n nx = 8\n ny = 4\n nz = 4\n dx = 0.1 um\n dy = 0.2 um\n dz = 0.2 um\n t_end = 60 fs\n}\n"
            "numerics {\n seed = 11\n}\n"
            "analytic_laser {\n wavelength = 266.6667 nm\n a0 = %.10g\n waist = 40 um\n x_focus = 0.4 um\n y_focus = 0.5 um\n z_focus = 0.4 um\n"
            " direction = y\n polarization = z\n duration = 10 fs\n t_peak = 30 fs\n substeps = %d\n spot = 3\n cutoff = 1e-8\n}\n"
            "species hydrogen {\n element = H\n ionization = adk\n ionization_electrons = electrons\n ionization_current = false\n"
            " density = 1e-8\n ymin = 0.4 um\n ymax = 0.6 um\n ppc_x = 4\n ppc_z = 4\n mobile = false\n}\n"
            "species electrons {\n charge = -1\n mass = 1\n density = 0\n}\n"
            "output {\n dir = an_tmp_out\n every = 100000\n}\n", a0, sub);
        Config c = deck_config(b, tmp_deck("an_tmp.deck"));
        Simulation s(c, comm);
        s.init();
        while (!s.finished()) s.step();
        Species& e = s.species[size_t(idx(s, "electrons"))];
        const std::vector<double> X = e.get(Species::X), Z = e.get(Species::Z), UZ = e.get(Species::UZ);
        const std::vector<double> TB = e.get(e.slot("t_birth"));
        const std::vector<int> SP = e.get_as<int>(e.slot("spot"));
        const std::vector<double> ZB = e.get(e.slot("z_birth"));     // the ions' x (the transport axis): in [0, 0.8 um)
        const double y0 = 0.5e-6 * 2 * M_PI / c.lambda0;     // the atoms' plane (ppc_y = 1: the centre of the cell)
        bool tags = true;
        for (size_t q = 0; q < X.size(); ++q) {
            tags = tags && SP[q] == 3 && ZB[q] >= 0 && ZB[q] < 0.8e-6 * 2 * M_PI / c.lambda0;
            // -int_{t_b}^{t_end + 40 fs} E_z dt at the birth point, Simpson with 400 points per carrier period
            const double kan = 3.0, T = 2 * M_PI / kan, t1 = s.t + 40 * T;
            const int n = 2 * int(std::ceil((t1 - TB[q]) / T * 200));
            const double h = (t1 - TB[q]) / n;
            double sum = 0;
            for (int i = 0; i <= n; ++i) {
                const double r[3] = {X[q], y0, Z[q]};
                double E[3], B[3];
                analytic_field_point(r, TB[q] + i * h, E, B);
                sum += (i == 0 || i == n ? 1 : (i % 2 ? 4 : 2)) * E[2];
            }
            const double ref = -sum * h / 3;       // q = -1: du = -E dt
            err[pass] = std::max(err[pass], std::fabs(UZ[q] - ref));
        }
        nb[pass] = long(X.size());
        err[pass] = comm.allreduce_max(err[pass]);
        check(std::string("A3 born electrons tagged with their spot and z_birth (substeps ") + std::to_string(sub) + ")", tags && nb[pass] > 0,
              fmt("%.0f electrons", double(nb[pass])));
    }
    std::printf("    A3 drift error max |u_z - (-int E dt)| / a0: %.3e (32 sub-steps per period), %.3e (128)\n", err[0] / a0, err[1] / a0);
    check("A3 drift of born electrons = -int_{t_b} E dt (32 sub-steps)", err[0] < 2e-2 * a0, fmt("%.2e a0", err[0] / a0));
    check("A3 drift converges with the sub-steps (second order)", err[1] < err[0] / 6 || err[1] < 1e-4 * a0,
          fmt("%.2e -> %.2e", err[0] / a0, err[1] / a0));
}

// A4 -------------------------------------------------------------------------------------------------------------------------
void a4_bunching(Comm& comm) {
    const std::string d =
        "grid {\n lambda0 = 0.8 um\n nx = 64\n ny = 4\n nz = 4\n dx = 0.05 um\n dy = 0.2 um\n dz = 0.2 um\n t_end = 0.01 fs\n}\n"
        "species e {\n charge = -1\n mass = 1\n density = 1e-3\n density_function = 1 + 0.4 * cos(2 * pi * x / (0.4 um))\n ppc_x = 16\n mobile = false\n}\n"
        "bunching {\n species = e\n wavelengths = 0.4 um, 0.8 um, 0.2 um\n every = 1\n}\n"
        "output {\n dir = an_tmp_out\n every = 1\n}\n";
    Config c = deck_config(d, tmp_deck("an_tmp.deck"));
    Simulation s(c, comm);
    s.init();
    s.step();
    double b[3] = {0, 0, 0};
    if (comm.rank == 0) {
        FILE* f = std::fopen("an_tmp_out/bunching.txt", "r");
        char line[4096];
        while (f && std::fgets(line, sizeof line, f)) {
            if (line[0] == '#') continue;
            long st; double t, n, w, g, zm, zr;
            if (std::sscanf(line, "%ld %lf %lf %lf %lf %lf %lf %lf %lf %lf", &st, &t, &n, &w, &g, &zm, &zr, &b[0], &b[1], &b[2]) == 10) {}
        }
        if (f) std::fclose(f);
    }
    comm.allreduce_sum(b, 3);
    check("A4 bunching of n (1 + 0.4 cos(k x)) = 0.2 at k, ~0 at 2 lambda, lambda / 2", std::fabs(b[0] - 0.2) < 2e-3 && b[1] < 1e-3 && b[2] < 1e-3,
          fmt("b(0.4 um) = %.5f, others %.1e", b[0], std::max(b[1], b[2])));
}

// A5 -------------------------------------------------------------------------------------------------------------------------
void a5_deck(Comm&) {
    auto fails = [](const std::string& extra) {
        const std::string d = "grid {\n lambda0 = 0.8 um\n nx = 8\n ny = 4\n nz = 4\n dx = 0.1 um\n dy = 0.2 um\n dz = 0.2 um\n t_end = 1 fs\n}\n"
                              "analytic_laser {\n wavelength = 0.4 um\n a0 = 0.1\n waist = 1 um\n x_focus = 0.4 um\n duration = 5 fs\n t_peak = 10 fs\n" + extra + "}\n";
        try { deck_config(d, tmp_deck("an_tmp.deck")); } catch (const std::exception& e) { std::printf("    A5: %s\n", e.what()); return true; }
        return false;
    };
    check("A5 polarization parallel to direction refused", fails(" direction = y\n polarization = -y\n"), "");
    check("A5 a0 and intensity together refused", fails(" direction = y\n polarization = z\n intensity = 1e16\n"), "");
    check("A5 a valid block accepted", !fails(" direction = 0, 1, 1\n polarization = x\n"), "");
}
}  // namespace

void test_analytic(Comm& comm) {
    a1_formula(comm);
    a5_deck(comm);
    a4_bunching(comm);
    a3_drift(comm);
    a2_grid_vs_analytic(comm);
    set_analytic_lasers({}, 1.0);
}
