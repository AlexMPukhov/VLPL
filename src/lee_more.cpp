// Lee-More electron-ion collision frequency and conductivity of the hybrid markers (src/lee_more.hpp)
#include "lee_more.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
// int_0^inf x^q g(x) dx with x = s^2 (Simpson in s): 2 s^(2q+1) g(s^2) ds
template <class G>
double fd_integral(double q, G g, double smax) {
    const int N = 2000;
    const double h = smax / N;
    double a = 0;
    for (int i = 1; i <= N; ++i) {
        const double s = i * h;
        const double f = 2 * std::pow(s, 2 * q + 1) * g(s * s);
        a += (i == N ? 1.0 : (i % 2 ? 4.0 : 2.0)) * f;
    }
    return a * h / 3;
}
double smax_of(double eta) { return std::sqrt(std::max(eta, 0.0) + 60.0); }
// (1 + e^-eta) F_q(eta) without the overflow of e^-eta F for eta << 0: F + int x^q / (e^eta + e^x) dx
double one_plus_fq(double q, double eta) {
    const double f = fd_integral(q, [eta](double x) { return 1.0 / (1.0 + std::exp(x - eta)); }, smax_of(eta));
    const double g = fd_integral(q, [eta](double x) { return 1.0 / (std::exp(eta) + std::exp(x)); }, smax_of(eta));
    return f + g;
}
constexpr double LMIN = -6, LMAX = 8;    // ln(T / T_F) of the table (T / T_F = 0.0025 .. 3000)
constexpr int NT = 561;
struct Table {
    std::vector<double> lnD, lnA;
    Table() : lnD(NT), lnA(NT) {
        const double g32 = 0.5 * std::sqrt(M_PI);
        for (int i = 0; i < NT; ++i) {
            const double l = LMIN + (LMAX - LMIN) * i / (NT - 1), th = std::exp(l);
            const double target = (2.0 / 3.0) * std::pow(th, -1.5);   // F_1/2(eta) = (2/3) (T_F / T)^3/2
            double lo = -60, hi = std::max(10.0, 2 * std::pow(1.5 * target, 2.0 / 3.0) + 10);
            for (int it = 0; it < 64; ++it) {                         // bisection on eta (F_1/2 increasing)
                const double m = 0.5 * (lo + hi);
                if (fermi_half(m) < target) lo = m; else hi = m;
            }
            const double eta = 0.5 * (lo + hi), opf = one_plus_fq(0.5, eta), fh = fermi_half(eta);
            lnD[i] = std::log(opf / g32);
            // A^alpha = (4/3) F_2 / ((1 + e^-eta) F_1/2^2)
            const double f2 = fd_integral(2.0, [eta](double x) { return 1.0 / (1.0 + std::exp(x - eta)); }, smax_of(eta));
            lnA[i] = std::log(4.0 / 3.0 * f2 / (opf * fh));
        }
    }
};
const Table& table() {
    static const Table T;                              // built once (thread-safe static init)
    return T;
}
// cubic (Catmull-Rom) interpolation of a table on the uniform ln(T / T_F) grid; outside: the end values (A, D handled by callers)
double interp(const std::vector<double>& v, double l) {
    const double u = (l - LMIN) / (LMAX - LMIN) * (NT - 1);
    const int i = std::max(0, std::min(int(u), NT - 2));
    const double f = u - i;
    const int i0 = std::max(i - 1, 0), i3 = std::min(i + 2, NT - 1);
    const double p0 = v[i0], p1 = v[i], p2 = v[i + 1], p3 = v[i3];
    return p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)));
}
}  // namespace

double fermi_half(double eta) {
    return fd_integral(0.5, [eta](double x) { return 1.0 / (1.0 + std::exp(x - eta)); }, smax_of(eta));
}

double lee_more_degeneracy(double t) {
    if (!(t > 0)) return 1e300;
    const Table& T = table();
    const double l = std::log(t);
    if (l >= LMAX) return std::exp(T.lnD[NT - 1]);    // ~1 + O(T_F / T)^3/2
    if (l <= LMIN) return std::exp(T.lnD[0]) * std::pow(t / std::exp(LMIN), -1.5);   // degenerate: ~ (T / T_F)^-3/2
    return std::exp(interp(T.lnD, l));
}

double lee_more_a_alpha(double t) {
    if (!(t > 0)) return 1;
    const Table& T = table();
    const double l = std::log(t);
    if (l >= LMAX) return std::exp(T.lnA[NT - 1]);    // -> 32 / (3 pi)
    if (l <= LMIN) return 1 + (std::exp(T.lnA[0]) - 1) * std::pow(t / std::exp(LMIN), 2);   // Sommerfeld: 1 + O(T / T_F)^2
    return std::exp(interp(T.lnA, l));
}

double braginskii_alpha0(double z) {
    // Braginskii (1965), Table 2: alpha_0 at Z = 1, 2, 3, 4, infinity; linear in 1 / Z between them, Z < 1 as Z = 1
    static const double u[5] = {1.0, 0.5, 1.0 / 3.0, 0.25, 0.0}, a[5] = {0.5129, 0.4408, 0.3965, 0.3752, 0.2949};
    const double x = 1.0 / std::max(z, 1.0);
    for (int i = 0; i < 4; ++i)
        if (x >= u[i + 1]) return a[i + 1] + (a[i] - a[i + 1]) * (x - u[i + 1]) / (u[i] - u[i + 1]);
    return a[4];
}

double lee_more_sigma_factor(double t, double z) {
    const double a = lee_more_a_alpha(t), anond = 32.0 / (3.0 * M_PI);
    const double w = std::min(1.0, std::max(0.0, (a - 1) / (anond - 1)));   // 1 non-degenerate, 0 degenerate (Pauli blocking)
    const double gnd = 1.0 / (braginskii_alpha0(z) * anond);                 // e-e collisions, non-degenerate
    return a * (1 - (1 - gnd) * w);
}

double hybrid_lee_more_nu(double ne, double ni, double z, double te, double ti, double lambda0, double lnl_fixed) {
    constexpr double RE_SI = 2.8179403262e-15, LCBAR_SI = 3.8615926796e-13;
    if (!(ne > 0) || !(ni > 0) || !(z > 0)) return 0;
    const double k0 = 2 * M_PI / lambda0, kre = k0 * RE_SI, th = std::max(te, 1e-12);
    const double nek = ne / (4 * M_PI * kre), nik = ni / (4 * M_PI * kre);   // densities in k0^3
    const double vf = LCBAR_SI * k0 * std::cbrt(3 * M_PI * M_PI * nek);      // v_F / c
    const double thf = 0.5 * vf * vf;                                         // T_F / m c^2 (non-relativistic)
    const double ra = std::cbrt(3 / (4 * M_PI * nik));                        // ion-sphere radius [1 / k0]
    double lnl = lnl_fixed;
    if (!(lnl > 0)) {
        const double teff = std::sqrt(th * th + thf * thf);
        double ild2 = ne / teff;                                              // lambda_D^-2 [k0^2] (omega_p^2 = n)
        if (ti > 0) ild2 += z * z * ni / ti;
        const double bmax = std::max(1 / std::sqrt(ild2), ra);
        const double bmin = std::max(z * kre / (3 * teff), LCBAR_SI * k0 / (2 * std::sqrt(3 * teff)));
        lnl = std::max(2.0, 0.5 * std::log(1 + bmax * bmax / (bmin * bmin)));
    }
    const double nsp = std::sqrt(2 * M_PI) / (3 * M_PI) * z * ne * kre * lnl / std::pow(th, 1.5);
    const double ve = std::sqrt(3 * th + vf * vf);
    const double nut = std::min(nsp / lee_more_degeneracy(th / thf), ve / ra);   // 1 / tau, mean free path >= r_a
    return nut / lee_more_sigma_factor(th / thf, z);                             // sigma = n e^2 tau A^alpha g_ee / m
}
