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
// F_1/2(eta) = int_0^inf sqrt(x) / (1 + exp(x - eta)) dx (quadrature; exposed for the tests)
double fermi_half(double eta);
// nu / omega0 of a marker (the medium's sigma = wp^2 / nu): densities n_e, n_i in n_c, T_e, T_i in m_e c^2 (T_i <= 0: no ion
// screening), lambda0 in m, coulomb_log > 0 fixed, else the Lee-More logarithm
double hybrid_lee_more_nu(double ne, double ni, double z, double te, double ti, double lambda0, double coulomb_log);
