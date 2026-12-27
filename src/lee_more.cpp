// Lee-More electron-ion collision frequency and conductivity of the hybrid markers (src/lee_more.hpp)
#include "lee_more.hpp"
#include "hybrid.hpp"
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
    std::vector<double> lnD, lnA, eta_;                // eta_: mu / T
    Table() : lnD(NT), lnA(NT), eta_(NT) {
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
            eta_[i] = eta;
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

double ei_cap_factor(double x4) {
    if (!(x4 > 0)) return 1;
    const double x2 = std::sqrt(x4), e = std::exp(-0.5 * x2);
    if (x2 < 0.01) return e + x2 * (1.0 / 6 - x2 / 16 + x4 / 80);   // series: the closed form loses digits
    return e + (8 - e * (x4 + 4 * x2 + 8)) / x4;
}

double ei_cap_factor_fermi(double x4, double t) {
    if (!(x4 > 0)) return 1;
    const double l = std::log(std::max(t, 1e-300));
    if (l >= LMAX) return ei_cap_factor(x4);
    const double eta = l <= LMIN ? 1 / t : interp(table().eta_, l);
    // energies in T: y = m v^2 / (2 T), the cap below y_c = x^2 / 2; -f'(y) = s (1 - s), s = 1 / (1 + e^(y - eta))
    const double yc = 0.5 * std::sqrt(x4);
    auto fe = [eta](double y) { const double q = y - eta; return q > 700 ? 0.0 : 1 / (1 + std::exp(q)); };
    const double lo = std::max(0.0, eta - 30), hi = std::min(yc, std::max(eta, 0.0) + 30);
    double in = 0;
    if (hi > lo) {
        const int N = 160;                             // Simpson, step <= 0.375; -f' is smooth on the scale 1
        const double h = (hi - lo) / N;
        for (int i = 0; i <= N; ++i) {
            const double y = lo + i * h, s = fe(y);
            in += (i == 0 || i == N ? 1.0 : (i % 2 ? 4.0 : 2.0)) * y * y * s * (1 - s);
        }
        in *= h / 3 / (yc * yc);
    }
    return (in + fe(yc)) / fe(0);
}

double hybrid_exchange_nu(bool lee, double ne, double ni, double nk, double z, double te, double ti, double lambda0, double lnl, double z2n) {
    constexpr double RE_SI = 2.8179403262e-15, LCBAR_SI = 3.8615926796e-13;
    if (!(ne > 0) || !(ni > 0) || !(nk > 0) || !(z > 0)) return 0;
    const double k0 = 2 * M_PI / lambda0, kre = k0 * RE_SI, th = std::max(te, 1e-12);
    const double ra = std::cbrt(3 * kre / nk), vt = std::sqrt(th);   // r_a^3 = 3 / (4 pi n_i), n_k / (4 pi k0 r_e) in k0^3
    // x4 = C r_a / v_t^4 with C = 3 sqrt(pi / 2) v_t^3 nu of the collisions with these ions alone: ~ Z^2 n_k, while nu here ~ Z n_e with
    // the electrons of all kinds of a mixture
    const double c4 = 3 * std::sqrt(0.5 * M_PI) * ra / vt * std::min(1.0, z * nk / ne);
    if (!lee) {
        const double nu = hybrid_spitzer_nu(ne, ni, z, te, ti, lambda0, lnl, false, z2n);
        return nu * ei_cap_factor(c4 * nu);
    }
    const double vf = LCBAR_SI * k0 * std::cbrt(3 * M_PI * M_PI * ne / (4 * M_PI * kre)), t = th / (0.5 * vf * vf);
    const double nu = hybrid_lee_more_nu(ne, ni, z, te, ti, lambda0, lnl, false) * lee_more_sigma_factor(t, z);
    return nu * ei_cap_factor_fermi(c4 * nu * lee_more_degeneracy(t), t);
}

double heat_conduction_factor(double z) {
    const double x = std::max(z, 0.1);
    return 128.0 / (3.0 * M_PI) * (x + 0.2293) / (x + 4.211);
}

double lee_more_kappa_factor(double t, double z) {
    const double w = std::min(1.0, std::max(0.0, (lee_more_a_alpha(t) - 1) / (32.0 / (3.0 * M_PI) - 1)));
    const double deg = M_PI * M_PI / 3.0;
    return deg + (heat_conduction_factor(z) - deg) * w;
}

double hybrid_lee_more_nu(double ne, double ni, double z, double te, double ti, double lambda0, double lnl_fixed, bool cap) {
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
    const double nun = nsp / lee_more_degeneracy(th / thf), nut = cap ? std::min(nun, ve / ra) : nun;   // 1 / tau, mean free path >= r_a
    return nut / lee_more_sigma_factor(th / thf, z);                             // sigma = n e^2 tau A^alpha g_ee / m
}
