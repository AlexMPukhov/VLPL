// The collisional Drude medium of iRIP in the stiff regime nu dt, omega_p dt >> 1 (the
// compressed core: 1e3 .. 1e5 n_c, nu up to a few hundred omega0, c dt = dx = lambda/20). docs/specs/stiff_medium.md.
#include "env.hpp"
#include <cmath>
#include <cstdio>
#include <vector>
#include "common.hpp"
#include "fields.hpp"
#include "medium.hpp"
#include "sim.hpp"

namespace {
Domain sdom(Comm& comm, int nx, int ny, double h) {
    Domain d;
    d.N[0] = nx; d.N[1] = ny; d.N[2] = 1;
    d.h[0] = h; d.h[1] = h; d.h[2] = 1.0;
    d.flat = true;
    d.periodic[0] = true;
    d.ng = 3;
    d.solver = Solver::IRip;
    const int want[3] = {0, 1, 1};
    comm.decompose(d, want);
    return d;
}

// projection of a field on cos and sin of k s along axis a (owned cells, summed over the ranks)
void project(Comm& comm, const Domain& d, const Field& f, int a, double k, double out[2]) {
    const std::vector<double> v = f.host();
    double s[2] = {0, 0};
    for (int j = 0; j < d.n[1]; ++j)
        for (int i = 0; i < d.n[0]; ++i) {
            const double x = (a == 0 ? d.off[0] + i : d.off[1] + j) * d.h[a];
            s[0] += v[f.idx(i, j, 0)] * std::cos(k * x);
            s[1] += v[f.idx(i, j, 0)] * std::sin(k * x);
        }
    comm.allreduce_sum(s, 2);
    out[0] = s[0]; out[1] = s[1];
}

// the slowest decay rate gamma of B ~ exp(i k s - gamma t) in a uniform Drude medium (continuous dispersion):
//   gamma^2 - wp2 gamma / (nu - gamma) + k^2 = 0, the root near k^2 nu / wp2 (magnetic diffusion with eta = nu / wp2)
double diffusion_rate(double wp2, double nu, double k2) {
    double g = k2 * nu / wp2;
    for (int it = 0; it < 100; ++it) {
        const double f = g * g - wp2 * g / (nu - g) + k2;
        const double df = 2 * g - wp2 * nu / ((nu - g) * (nu - g));
        const double dg = f / df;
        g -= dg;
        if (std::fabs(dg) < 1e-15 * g) break;
    }
    return g;
}
}  // namespace

// S1. Magnetic diffusion: B_z = B0 cos(k s) in a uniform collisional plasma, s = x (the implicit axis) or y; after the
//     fast transient B decays as exp(-gamma t), gamma = k^2 nu / wp2 (+ the exact continuous root). Measured: gamma from the
//     slope of ln|B_k| over the second half of the run, the alternating (period 2 dt) part of J_k against its smooth part,
//     and the GMRES iterations.
static void stiff_diffusion(Comm& comm) {
    const double h = 2 * M_PI / 20;                       // lambda / 20, c dt = dx
    struct Case { double wp2, nu, th; int nl = 32; };          // th: numerics.medium_theta (decision 145)
    // th < 0: auto with a0 = -th (theta = 1/2 + 1/2 r / (1 + r), r = (omega_p dt / a0)^2)
    const Case cases[] = {{1e3, 3, 0.5}, {1e4, 30, 0.5}, {1e5, 30, 0.5}, {1e5, 300, 0.5}, {1e5, 30, 1.0}, {1e5, 30, -1}, {1e5, 300, -1},
                          {1e4, 30, -1}, {1e3, 3, -1}, {1e5, 30, -10}, {1e3, 3, -10}, {1e5, 30, 1.0, 64}};   // the last: second order in h of the theta error
    for (int a = 0; a < 2; ++a)
        for (const Case& cs : cases) {
            const int nl = cs.nl;                            // cells per wavelength of the mode
            const Domain d = a == 0 ? sdom(comm, nl, 4, h) : sdom(comm, 8, nl, h);
            const double k = 2 * M_PI / (nl * h);
            Fields F(d);
            Medium M;
            M.resize(d);
            M.theta = cs.th > 0 ? cs.th : -1;
            M.theta_a0 = cs.th > 0 ? 1 : -cs.th;
            for (int c = 0; c < 3; ++c) {
                H w(M.wp2[c]), n(M.nu[c]);
                for (int j = 0; j < d.n[1]; ++j)
                    for (int i = 0; i < d.n[0]; ++i) { w(i, j, 0) = cs.wp2; n(i, j, 0) = cs.nu; }
                w.put(M.wp2[c]); n.put(M.nu[c]);
            }
            {
                H b(F.bz);
                for (int j = 0; j < d.n[1]; ++j)
                    for (int i = 0; i < d.n[0]; ++i) {
                        const double s = (a == 0 ? d.off[0] + i : d.off[1] + j) * h;
                        b(i, j, 0) = std::cos(k * s);
                    }
                b.put(F.bz);
            }
            comm.exchange(d, {&F.ex, &F.ey, &F.ez, &F.bx, &F.by, &F.bz});
            F.medium = &M;
            const double D = d.dt();
            const int nst = 2000;
            std::vector<double> lb(nst + 1), jk(nst + 1);
            double p[2];
            project(comm, d, F.bz, a, k, p);
            lb[0] = std::log(std::hypot(p[0], p[1]));
            const Field& Jt = M.J[a == 0 ? 1 : 0];            // the return current: J_y for s = x, J_x for s = y
            for (int n = 1; n <= nst; ++n) {
                F.step(comm);
                project(comm, d, F.bz, a, k, p);
                lb[size_t(n)] = std::log(std::hypot(p[0], p[1]));
                project(comm, d, Jt, a, k, p);
                jk[size_t(n)] = std::fabs(p[0]) > std::fabs(p[1]) ? p[0] : p[1];
            }
            // least-squares slope of ln|B_k| over n in [nst/2, nst]
            double sx = 0, sy = 0, sxx = 0, sxy = 0; int cnt = 0;
            for (int n = nst / 2; n <= nst; ++n) {
                const double t = n * D;
                sx += t; sy += lb[size_t(n)]; sxx += t * t; sxy += t * lb[size_t(n)]; ++cnt;
            }
            const double gam = -(cnt * sxy - sx * sy) / (cnt * sxx - sx * sx);
            const double kd = 2 * std::sin(k * h / 2) / h;
            const double g0 = diffusion_rate(cs.wp2, cs.nu, k * k), gd = diffusion_rate(cs.wp2, cs.nu, kd * kd);
            // alternating part of J_k: (J_{n+1} - 2 J_n + J_{n-1}) / 4 against J_n, at n = 10, 100, nst/2
            auto alt = [&](int n) { return std::fabs(jk[size_t(n + 1)] - 2 * jk[size_t(n)] + jk[size_t(n - 1)]) / 4 / std::fabs(jk[size_t(n)]); };
            char lab[200];
            std::snprintf(lab, sizeof lab, "stiff medium: magnetic diffusion along %c, %g n_c, nu = %g (wp dt %.0f, nu dt %.1f)%s%s", a == 0 ? 'x' : 'y',
                          cs.wp2, cs.nu, std::sqrt(cs.wp2) * D, cs.nu * D, cs.th == 0.5 ? "" : cs.th > 0 ? fmt(", theta = %g", cs.th).c_str() : fmt(", theta = auto (a0 = %g)", -cs.th).c_str(),
                          nl == 32 ? "" : fmt(", %g cells per wavelength", double(nl)).c_str());
            char msg[400];
            std::snprintf(msg, sizeof msg, "gamma %.5e, exact %.5e (k) / %.5e (k_d): rel %.1e / %.1e; J alternating part %.1e (n=10) %.1e (n=100) %.1e (n=%d); GMRES %.1f per step, max %ld",
                          gam, g0, gd, gam / g0 - 1, gam / gd - 1, alt(10), alt(100), alt(nst / 2), nst / 2,
                          double(M.stats.iterations) / double(M.stats.solves), M.stats.max_iterations);
            // Crank-Nicolson: the rate of the discrete k_d exact. theta > 1/2: the fast mode gone by step 100, the rate within 2e-4 along y
            // (J_x, exact closure) and second order in h along x (J_y: E^n at the current interpolated, Et the work field of RIP):
            // -4.8e-3 at 32, -1.2e-3 at 64 cells per wavelength, below (k h)^2 / 5
            const bool cn = cs.th == 0.5;
            const double tol = cn ? 1e-6 : a == 1 ? 2e-4 : 0.2 * k * k * h * h;
            const bool ok = std::fabs(gam / gd - 1) < tol && (cn || alt(100) < 1e-6);
            check(lab, M.stats.unconverged == 0 && ok && M.stats.max_iterations <= 30, msg);
        }
}

// S2. A laser pulse (normal incidence, 2 lambda long, Ey = Bz) onto a collisionless step: 1 lambda of 10 n_c (omega_p dt 1.0), then 2
//     lambda of 1e5 n_c (omega_p dt 99). Physically all of it comes back (R = 1, Crank-Nicolson to 1e-8, L2); with theta > 1/2 the
//     medium damps, here the cost in reflectivity, also at the seam of auto theta (0.75 -> 1 at a0 = 1). W + K + dissipated exact.
static void stiff_step_reflection(Comm& comm) {
    const double lam = 2 * M_PI, dx = lam / 20, w = 2 * lam;
    const double x0 = 3.5 * w, xs = 7 * w, L = xs + 3 * lam + 2 * w;
    const int nx = int(std::round(L / dx));
    const Domain d = sdom(comm, nx, 4, dx);
    const UnitFn nou = [](const std::string&, double&) { return false; };
    auto slab = [&](double a, double b, double wp2) {
        MediumConfig m;
        m.density = wp2;
        char t[128];
        std::snprintf(t, sizeof t, "x >= %.17g && x < %.17g", a, b);
        m.profile = Expr(t, {"x", "y", "z"}, nou);
        return m;
    };
    auto total = [&](const Fields& F, const Medium& M) {
        double v[2] = {F.energy(), M.energy(d)};
        comm.allreduce_sum(v, 2);
        return v[0] + v[1] + M.dissipated;
    };
    struct Case { double th, a0; };
    for (const Case cs : {Case{0.5, 1}, Case{-1, 1}, Case{-1, 3}, Case{-1, 10}, Case{1.0, 1}}) {
        Fields F(d);
        Medium M;
        medium_build(M, d, {slab(xs, xs + lam, 10), slab(xs + lam, xs + 3 * lam, 1e5)}, 1);
        M.tol = 1e-12;
        M.theta = cs.th; M.theta_a0 = cs.a0;
        {
            H ey(F.ey), bz(F.bz);
            for (int j = 0; j < d.n[1]; ++j)
                for (int i = 0; i < d.n[0]; ++i) {
                    const double x = (d.off[0] + i) * dx, g = std::exp(-std::pow((x - x0) / w, 2)) * std::cos(x - x0);
                    ey(i, j, 0) = g; bz(i, j, 0) = g;
                }
            ey.put(F.ey); bz.put(F.bz);
        }
        comm.exchange(d, {&F.ey, &F.bz});
        F.medium = &M;
        const double w0 = total(F, M);
        const int steps = int(std::round(2 * (xs - x0) / dx));
        for (int n = 0; n < steps; ++n) F.step(comm);
        // the reflected energy: the field in x < xs
        double s = 0;
        for (const Field* f : {&F.ex, &F.ey, &F.ez, &F.bx, &F.by, &F.bz}) {
            const std::vector<double> v = f->host();
            for (int j = 0; j < d.n[1]; ++j)
                for (int i = 0; i < d.n[0]; ++i)
                    if ((d.off[0] + i) * dx < xs) s += v[f->idx(i, j, 0)] * v[f->idx(i, j, 0)];
        }
        s *= 0.5 * d.cell_volume();
        comm.allreduce_sum(&s, 1);
        const double R = s / w0, e1 = total(F, M);
        char lab[200], msg[200];
        if (cs.th > 0) std::snprintf(lab, sizeof lab, "stiff medium: laser onto 10 n_c then 1e5 n_c, nu = 0, theta = %g", cs.th);
        else std::snprintf(lab, sizeof lab, "stiff medium: laser onto 10 n_c then 1e5 n_c, nu = 0, theta = auto (a0 = %g)", cs.a0);
        std::snprintf(msg, sizeof msg, "1 - R %.2e, dissipated %.2e W0, |dE|/E %.1e, GMRES %.1f per step", 1 - R, M.dissipated / w0,
                      std::abs(e1 / w0 - 1), double(M.stats.iterations) / double(M.stats.solves));
        const bool ok = std::abs(e1 / w0 - 1) < 1e-10 && M.stats.unconverged == 0 && (cs.th != 0.5 || std::abs(1 - R) < 1e-8);
        check(lab, ok, msg);
    }
}

void test_stiff_medium(Comm& comm) {
    stiff_diffusion(comm);
    stiff_step_reflection(comm);
}
