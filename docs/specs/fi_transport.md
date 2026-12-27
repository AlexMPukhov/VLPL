# Fast-electron transport in dense hybrid plasma (decision 143)

**Status:** benchmarks of the pieces a dense-plasma transport run needs, the degenerate conductivity
`collision_frequency = lee_more` (Lee-More with electron-electron collisions) and validity diagnostics instead of an anomalous
resistivity. Tests: tests/test_fi_transport.cpp (FT1-FT5).

## Why

In fast ignition a ~kJ, ps laser makes 1-3 MeV electrons at a cone tip; they cross ~100 um of compressed DT, from ~100 n_c to
~1e5 n_c (300 g/cc), and deposit their energy in the hot spot. At 1e5 n_c the skin depth is ~0.5 nm and omega_p dt >> 1:
explicit PIC cannot resolve the core. The hybrid markers (decision 132) describe the core as a Drude medium without particles:
the return current flows in it, its Ohmic heat goes into T_e, the resistive field E = eta j collimates and slows the beam, and the
markers' collisions slow and scatter the beam electrons. The tests check these pieces against independent references.

## Model (as in the code)

- Medium: dJ/dt = wp^2 E - nu J (code units, wp^2 = n_e / n_c), so sigma = wp^2 / nu, in steady state E = eta J with
  eta = nu / wp^2 and the heat per volume eta J^2 (decision 84), given to the markers' T_e (hybrid.md, step 1 of the marker step).
- nu per marker, `spitzer`: Braginskii 1 / tau_e with the logarithm of the binary collisions (decision 156; before: NRL) and the cap v_e / r_a,
  i.e. sigma = n e^2 tau_e / m (no alpha_0).
- nu per marker, `lee_more` (new, src/lee_more.hpp): nu is chosen so that sigma is the Lee-More conductivity with the
  electron-electron correction,

      1 / tau = min(nu_Braginskii(lnL) / D, v_e / r_a),   D = (1 + e^-eta) F_1/2(eta) / Gamma(3/2),   F_1/2(eta) = (2/3) (T_F / T)^3/2
      sigma = n e^2 tau A^alpha g_ee / m,   A^alpha = (4/3) F_2 / ((1 + e^-eta) F_1/2^2),
      g_ee = 1 - (1 - g_nd(Z)) w,   g_nd = 1 / (alpha_0(Z) 32 / (3 pi)),   w = (A^alpha - 1) / (32 / (3 pi) - 1)

  (Lee & More, Phys. Fluids 27, 1273 (1984); alpha_0(Z) of Braginskii, Table 2: 0.5129, 0.4408, 0.3965, 0.3752, 0.2949 at Z = 1, 2,
  3, 4, infinity, linear in 1 / Z between). Limits: T >> T_F gives Braginskii's sigma = n e^2 tau_e / (m alpha_0(Z)), so nu =
  alpha_0 nu_spitzer (1.95 times the conductivity of `spitzer` at Z = 1, 3.4 times for Z -> infinity); T << T_F the Fermi-surface
  sigma = n e^2 tau / m with 1 / tau = 4 pi Z^2 n_i e^4 lnL / (m^2 v_F^3), independent of T (electron-electron collisions Pauli
  blocked). The weight w (between the two limits, through A^alpha) is my choice (Alexander, accepted on 2026-12-21, decision 143). lnL (unless `coulomb_log` is set) =
  max(2, 1/2 ln(1 + b_max^2 / b_min^2)), b_max = max(lambda_D, r_a), lambda_D^-2 = n_e / T_eff + Z^2 n_i / T_i, T_eff =
  sqrt(T^2 + T_F^2), b_min = max(Z e^2 / (3 T_eff), hbar / (2 sqrt(3 m T_eff))). D and A^alpha are tabulated once in ln(T / T_F)
  from 0.0025 to 3000 (561 points, cubic), with the asymptotes outside.
- Not modelled (decision 143): cold solids (Lee-More-Desjarlais or Eidmann-Chimier for a metal cone below a few eV), anomalous
  resistivity (ion-acoustic, Buneman), the Hall term. Instead hybrid.txt reports where the medium leaves its validity
  (src/hybrid_regime.cpp), per marker at its nearest cell: the drift of the return-current electrons v_d = |J| / n_e against the
  ion sound speed c_s = sqrt((Z T_e + 3 T_i) / M) (ion-acoustic micro-turbulence possible above it) and against v_te = sqrt(T_e)
  (Buneman), and the electron Hall parameter omega_ce / nu = |B| / nu. Columns max_vd_cs, max_vd_vte, max_hall, frac_vd_cs,
  frac_vd_vte, frac_hall (fractions of the marker ions above 1); a warning on stderr the first time each fraction is nonzero.
  Estimate for fast ignition: v_d / c ~ n_b / n_e ~ 1e-4 .. 1e-5 in the core (below c_s), but ~1e-2 at 10-100 n_c near the cone
  tip, where the plasma should be PIC particles (switch_density) so that the particles make the micro-turbulence themselves.
- Collisions of PIC particles with the markers: hybrid.md (Perez et al. 2012 against a drifting Maxwellian background per cell).

## Tests (tests/test_fi_transport.cpp)

- FT1 Ohmic heating: a uniform 2 MeV beam (with a neutralizing immobile ion background) in a periodic DT marker slab, Spitzer
  nu with lnL = 5, collisions off: the mean T_e and the beam gamma against the coupled ODEs (3/2) n_e dT/dt = (nu(T) / wp^2) j^2,
  n_b d gamma / dt = -(3/2) n_e dT/dt, j = n_b beta(gamma) (RK4, nu from the same function). n_e = 1e3 and 1e4 n_c (omega_p dt
  9.9 and 31). Third case: lee_more at 1e5 n_c (degenerate, T_F ~ 0.84 keV; omega_p dt 99). These with `ei_exchange = false`; two cases with the
  exchange (1e4 and 1e5 n_c) against the same ODEs with T_i: T_e rise 69.54 vs 69.51 eV and 81.15 vs 81.12 eV. The box is 20 um tall:
  in a 0.2 um box the cold uniform beam filaments (B_z, one wavelength over L_y, growth ~0.06 omega0 at 1e5 n_c, onset at t ~
  120 seeded by noise) and the field took 13 % (1e5 n_c) and 3 % (1e4 n_c) of the beam loss; run to run the onset moved. The beam also gives the field energy (the inductive start, E = eta j) and the medium's kinetic energy: its gamma
  drop minus (W_field + K_medium) / W_beam per unit gamma is compared with the ODE (W_field alone was 1.3 % of the drop).
- FT2 collisional slowing of a thin 2 MeV beam (n_b = 1e-4 n_c, the medium collisionless) on DT markers (1e3 n_c, 100 eV,
  lnL = 5): d gamma / dt = -n_e k0 r_e lnL / beta. The first run found the beam slowing 3.8 % too slowly: the particles the push
  took across the periodic edge (or a rank boundary) were in no owned cell at the marker step and skipped their collisions (a
  fraction c dt / L_x = 1 / 32; 2.3 % at nx = 64). The hybrid operator now migrates the PIC particles before the marker step when
  hybrid.collisions is on (decision 143).
- FT3 resistive magnetic field of a Gaussian beam (sigma = 1 um) at fixed nu = 10, n_e = 100 n_c (eta = 0.1):
  B_z = -eta t n_b beta (y / sigma^2) f(y) at t = 20 / omega0 (magnetic diffusion and beam deflection below 2 %), on the node
  y_j + dy / 2 (sign and node checked once: offset 0 L2 7.0e-2, offset 1/2 3.7e-2, the opposite sign 2.0).
- FT4 lee_more: (a) = alpha_0(1) x spitzer at T = 300 T_F; (b) the Fermi-surface rate in SI at T = 0.01 and 0.004 T_F; (c) D and
  A^alpha at T = T_F against an independent quadrature, A^alpha's limits; (d) DT at 300 g/cc, 300 eV finite; (e) the medium's nu
  in a uniform slab = the marker value; (f) the non-degenerate sigma factor against Spitzer-Haerm 32 / (3 pi) gamma_E(Z) at Z = 1,
  2, 4, 16 (independent of Braginskii's table; 2.5 %) and the degenerate factor 1.
- FT5 the validity diagnostics: a uniform beam, v_d / c_s and v_d / v_te at the markers against the mean |J| of the medium / n_e
  (1 %), the medium carrying > 95 % of n_b beta at 10 fs (it is still building the return current then: 98.5 %), Hall
  parameter 0.

## References

Y. T. Lee, R. M. More, Phys. Fluids 27, 1273 (1984); S. I. Braginskii, Rev. Plasma Phys. 1, 205 (1965); L. Spitzer, R. Haerm,
Phys. Rev. 89, 977 (1953); A. R. Bell, R. J. Kingham, Phys. Rev. Lett. 91, 035003 (2003); A. A. Solodov, R. Betti, Phys. Plasmas
15, 042707 (2008); J. R. Davies, Phys. Rev. E 65, 026407 (2002); Y. Sentoku et al., Phys. Rev. Lett. 90, 155001 (2003);
A. P. L. Robinson et al., Nucl. Fusion 54, 054003 (2014); F. Perez et al., Phys. Plasmas 19, 083104 (2012).
