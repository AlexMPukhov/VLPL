// Electron-ion collision frequency of a partly degenerate plasma for the hybrid Drude medium (hybrid.collision_frequency =
// lee_more; docs/specs/fi_transport.md, decision 143). The medium has sigma = n_e e^2 / (m nu); nu is chosen so that sigma is
// the Lee-More conductivity (Lee & More, Phys. Fluids 27, 1273 (1984)) with the electron-electron correction:
//
//   1 / tau = min(nu_Braginskii(lnL) / D(T / T_F), v_e / r_a),   D = (1 + e^-eta) F_1/2(eta) / Gamma(3/2),
//   F_1/2(eta) = (2/3) (T_F / T)^3/2,   sigma = n e^2 tau A^alpha(eta) g_ee / m,   nu = (1 / tau) / (A^alpha g_ee),
//   A^alpha = (4/3) F_2 / ((1 + e^-eta) F_1/2^2)  (32 / (3 pi) non-degenerate, 1 degenerate),
//   g_ee = 1 - (1 - g_nd(Z)) w,  g_nd = 1 / (alpha_0(Z) 32 / (3 pi)),  w = (A^alpha - 1) / (32 / (3 pi) - 1)
//
// so that the non-degenerate limit is Braginskii's sigma = n e^2 tau_e / (m alpha_0(Z)) and the degenerate one the
// Fermi-surface sigma = n e^2 tau / m with 1 / tau = 4 pi Z^2 n_i e^4 lnL / (m^2 v_F^3) (electron-electron collisions Pauli
// blocked; the interpolation weight w is my choice). Coulomb logarithm (unless fixed): lnL = max(2, 1/2 ln(1 + b_max^2 /
// b_min^2)), b_max = max(lambda_D, r_a), lambda_D^-2 = n_e / T_eff + Z^2 n_i / T_i, T_eff = sqrt(T^2 + T_F^2),
// b_min = max(Z e^2 / (3 T_eff), hbar / (2 sqrt(3 m T_eff))).
#pragma once

// D(T / T_F): 1 for T >> T_F, (4 / (3 sqrt(pi))) (T / T_F)^-3/2 for T << T_F (table in ln(T / T_F), built once)
double lee_more_degeneracy(double t_over_tf);
// A^alpha(T / T_F): 32 / (3 pi) for T >> T_F, 1 for T << T_F
double lee_more_a_alpha(double t_over_tf);
// Braginskii's alpha_0(Z) (0.5129 at Z = 1 .. 0.2949 for Z -> infinity)
double braginskii_alpha0(double z);
// sigma / (n e^2 tau / m) = A^alpha g_ee
double lee_more_sigma_factor(double t_over_tf, double z);
// kappa m / (n T tau) of the electron heat conduction (no current): non-degenerate Braginskii's gamma_0(Z) in the values of Epperlein &
// Haines (1986), 3.20 at Z = 1 .. 128 / (3 pi) for Z -> infinity (fit 13.58 (Z + 0.2293) / (Z + 4.211), within 2 %)
double heat_conduction_factor(double z);
// the same with degeneracy: pi^2 / 3 (Wiedemann-Franz) for T << T_F, interpolated with the weight of A^alpha
double lee_more_kappa_factor(double t_over_tf, double z);
// F_1/2(eta) = int_0^inf sqrt(x) / (1 + exp(x - eta)) dx (quadrature; exposed for the tests)
double fermi_half(double eta);
// Electron-ion heat exchange with the cap of the binary collisions on every electron: the rate of an electron of speed v is
// min(C / v^3, v / r_a) (mean free path >= r_a), not the thermal average min(<C / v^3>, v_e / r_a). The heat the electrons give is
// ~ int min(C, v^4 / r_a) (-df/dv) dv; returned: this over the integral without the cap, for x4 = (v_c / v_t)^4 = C r_a / v_t^4.
// Maxwellian (closed form): e^(-x^2/2) + (8 - e^(-x^2/2) (x^4 + 4 x^2 + 8)) / x^4
double ei_cap_factor(double x4);
// the same for a Fermi distribution of the given T / T_F (quadrature; -> ei_cap_factor for T >> T_F, min(1, v_F^4 / v_c^4) for T << T_F)
double ei_cap_factor_fermi(double x4, double t_over_tf);
// nu / omega0 of the electron-ion heat exchange of a marker, d T_i / dt = 2 (m_e / M) Z (T_e - T_i) nu: Braginskii's 1 / tau_e (lee_more: / D)
// with this cap; n_e, n_i of all kinds, n_k the ions of this kind (as in the binary collisions, r_a and C are those of the species)
double hybrid_exchange_nu(bool lee_more, double ne, double ni, double nk, double z, double te, double ti, double lambda0, double coulomb_log, double z2n = 0);
// nu / omega0 of a marker (the medium's sigma = wp^2 / nu): densities n_e, n_i in n_c, T_e, T_i in m_e c^2 (T_i <= 0: no ion
// screening), lambda0 in m, coulomb_log > 0 fixed, else the Lee-More logarithm; cap = false: without the limit v_e / r_a
double hybrid_lee_more_nu(double ne, double ni, double z, double te, double ti, double lambda0, double coulomb_log, bool cap = true);
