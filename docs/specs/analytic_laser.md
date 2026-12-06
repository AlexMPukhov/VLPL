# Analytic lasers and the bunching diagnostic

Status: implemented 2026-11-30 (branch analytic-lasers, decision 129); physics choices provisional, for Alexander's review.

## Why
Localized ionization injection (plasma photocathode / Trojan horse) with short ionizing pulses from any direction, e.g. UV
pulses injected from the side into an electron-beam-driven bubble (Alexander, 2026-11-30). Such pulses (266 nm, w0 ~ 1 um,
~10 fs) cross a dilute plasma or an empty bubble over a few um and are not changed by it; on the grid they would need
lambda_UV / 16 transversely and along z. Alexander's choice (2026-11-30): VLPL-RZ, the ionizing pulses not on the grid but
analytic paraxial fields acting on the particles; several azimuthal modes describe the non-round ionized regions (crossed
x / y pair: m = 0, 4, 8; single beam: m = 0, 2, 4). The spot tag and the bunching diagnostic follow the electrons of
several such pulses separately.

## Physics and equations
The pulses are general: any propagation direction (a unit vector: along or against the transport axis, oblique, across it
from the side), any polarization perpendicular to it, any focus, timing, duration and CEP; side injection is one use.
Pulse j (particle axes: Cart3D (x, y, z), RZ (z, x, y)): focus f, propagation n, polarization e (perpendicular to n),
b = n x e. With d = x - f, zeta = d . n, rho_e = d . e, rho_b = d . b, z_R = k w0^2 / 2, Q = 1 / (1 + i zeta / z_R):

    A  = Q exp(-Q rho^2 / w0^2)                         |A| = (w0 / w) exp(-rho^2 / w^2), arg A = -Gouy + k rho^2 / (2 R)
    t' = t - t_c - zeta - Im(-Q rho^2 / w0^2) / k       retarded time on the curved front (t_c: the peak at the focus)
    Ec = E0 g(t') A exp(-i k (t - t_c - zeta) + i cep)  E0 = a0 k (fields in m c omega0 / e, k = lambda0 / lambda)
    E  = Re(Ec) e + Re((i/k) dA_e Ec) n,  B = Re(Ec) b + Re((i/k) dA_b Ec) n,  dA_e = -2 Q rho_e / w0^2, dA_b = -2 Q rho_b / w0^2

The paraxial Gaussian beam with Gouy phase and curvature; the longitudinal components are the first order of div E = 0,
div B = 0 (`longitudinal = false` drops them). cep = 0: the carrier crest at the envelope peak at the focus (cosine pulse).
Envelope g: gaussian exp(-2 ln 2 t'^2 / tau^2) (tau the intensity FWHM, as laser.duration) or cos2: cos^2(pi t' / L) for
|t'| < L / 2, L = pi tau / (2 acos(2^-1/4)) = 2.747 tau (the same intensity FWHM, compact support). Several blocks add up.
The field is never put on the grid, deposited or evolved: no depletion, no refraction, no plasma dispersion of the side
pulses (valid while the plasma they cross is dilute and short: n_e / n_c,UV x path << 1 rad of phase).

## Discretisation
- A particle is near pulse j when |A| g > `cutoff` (default 1e-5) somewhere in the step's interval (the bound over the
  interval of t'). Only near particles see the analytic field; the per-step list of pulses that can reach a rank's box
  (from the corners of the box, the envelope extent and the largest curvature delay rho^2 / (4 z_R)) keeps the test cheap.
- Sub-steps: h = dt / M, M odd, M = max_j ceil(dt k_j substeps_j / 2 pi) (default 32 per carrier period).
- Push (an_push, any pusher): the kicks of the step's interval [t_n - dt/2, t_n + dt/2] at T_i = t_n + i h,
  i = -(M-1)/2 .. (M-1)/2, with the grid field of the step (gathered at x^n, quadrupoles included) held and the analytic field
  at T_i at the sub-trajectory (before t_n extrapolated with v^{n-1/2}); the drift x^{n+1} - x^n is the sum over the
  sub-steps [T_i, T_i+1], i = 0 .. M - 1, of v(T_i + h/2) h: the kicks beyond t_n + dt/2 are a look-ahead for the drift only,
  u^{n+1/2} is the momentum after kick (M-1)/2. M = 1 is the leapfrog. The deposit is the Esirkepov / per-mode current of the
  straight segment x^n -> x^{n+1}: charge conserving as before (the quiver inside the step is not deposited; the side pulse
  is not on the grid either).
- A particle born at t_b inside the step (attribute t_birth) gets only the kicks after t_b, the first in part.
- Ionization (an_ion_sample): an ion near a pulse samples its levels over [t_n - dt/2, t_n + dt/2] in the M sub-steps with
  |E_grid^n + E_an(x^n, T_i)|, the same random numbers as the step-wise sampling (field_ionization.md): the optical depth
  -ln u_k is used up sub-step by sub-step, the level goes at the time where it is reached. The electron is born at the tunnel
  exit of the total field at that sub-step (the ionization current, as before), with the ion's velocity, t_birth, z_birth (the
  ion's position along the transport axis) and the
  `spot` of the strongest pulse there. Electrons born by the grid field alone get t_birth = t_n - dt/2, spot 0; loaded
  electrons t_birth = -1e300, spot 0. Both attributes are written with the particles (openPMD) and kept by checkpoints.
- Energy: the analytic pulses are not part of W_field. The ionization current takes the work q w d . E of the tunnel-exit
  displacement from the grid field only (E = total field at the birth): the energy I_k paid by the side pulse is not booked.

## Bunching diagnostic
Block `bunching [<name>]`: b(lambda) = |sum w exp(i k zeta)| / sum w of the particles of `species` with gamma >= gamma_min,
zeta = the particle coordinate along the transport axis (x in Cart3D, z in RZ) at the step, for `wavelengths` (a list) or a
linear scan `lambda_min`, `lambda_max`, `n_lambda`; per spot tag 1 .. max(spot) too (`spots = true`). Each rank sums its own
particles on the host, the sums are reduced (no gather). Output dir/bunching[_name].txt: step, t, then per group (all, spot 1,
...) count, sum w, <gamma>, b(lambda_1) .. b(lambda_K).

## Deck interface
```
analytic_laser <name> {
  wavelength   = 266 nm
  a0           = 0.01           # or intensity = 1e16 (W/cm^2, linear polarization: a0 = 0.855 lambda[um] sqrt(I / 1e18))
  waist        = 1 um           # w0 (1/e of the field)
  z_focus      = 100 um         # RZ: z_focus (required), x_focus, y_focus (default the axis); Cart3D: x_focus (required),
                                # y_focus, z_focus (default the box centre)
  direction    = x              # x, -y, ... or three numbers vx, vy, vz in the axes of the geometry
  polarization = z              # the same; projected perpendicular to direction
  duration     = 10 fs          # intensity FWHM
  envelope     = gaussian       # or cos2
  t_peak       = 330 fs         # the envelope peak passes the focus then
  cep          = 0              # carrier-envelope phase (0: crest at the peak)
  spot         = 1              # tag of the electrons it ionizes (default: the order of the block names)
  longitudinal = true           # the first-order E_n, B_n
  cutoff       = 1e-5           # relative field below which a particle ignores the pulse (the cut tail leaves ~cutoff a0 of drift)
  substeps     = 32             # sub-steps per carrier period (at least)
}
bunching <name> {
  species = electrons
  wavelengths = 1.3 nm, 2.6 nm  # or lambda_min, lambda_max, n_lambda (default 101)
  gamma_min = 1
  every = 10                    # steps (default output.every)
  spots = true
}
```
Not with the flat 2D geometry, the boosted frame, the implicit mover, spin or QED (refused).

## Tests
- `build/tests test_analytic` (tests/test_analytic.cpp): A1 the field against LaserConfig::field_at (the grid laser's
  paraxial formula, independent code) at 2000 random points, div E with and without the longitudinal components; A2 RZ: the
  analytic pulse against the same Gaussian launched on the grid (laser block) in vacuum, E at the focus, and the ionization
  yield of dilute hydrogen with the grid laser, the analytic pulse on the same grid and on a grid 8 times coarser in z; A3
  electrons born in a 266 nm pulse (main step = 3 carrier periods) drift with -int_{t_b} E dt (u + q a conserved), sub-steps
  32 and 128 per period, spot tags; A4 the bunching of n (1 + 0.4 cos k x) = 0.2; A5 deck checks.
- tests/mpi.sh: examples/rz_side_injection.deck (two spots of crossed UV pulses in helium) on 1 and NP ranks: diag.txt,
  ionization.txt, bunching.txt.

## Results (2026-11-30, the CPU cluster CPU, Slurm; binaries of the object build of the branch)
- A1: E along the polarization = LaserConfig::field_at (the grid laser's paraxial formula, sin(t' + Gouy + phase), with
  t_peak = delay + x_f / c, cep = 90 deg) to 1.7e-10 of the peak at 2000 random points over +-15 um and +-10 fs (the decimals
  of t_peak); div E / (k |E|) at off-axis points near the focus (k w0 = 12.6): 0.11 without, 3.7e-3 with the longitudinal
  components.
- A2 (RZ, iRIP, 2 modes, w0 = 3 um, 10 fs, focus 12 um, dz = lambda/32, dr = lambda/8, radius 12 um): grid laser vs analytic
  at the focus 1.2e-2 of the peak (the best time shift is 0; peak amplitudes within 1e-3 at r = 0 .. 2 um; with a radius of
  6 um the radial absorber clipped the beam: 6 %). Ionization yield of hydrogen (a0 = 0.01, 102400 atoms): grid laser 0.3325,
  analytic 0.3445 (3.6 %, the ADK exponent ~11 makes that 0.3 % in field), analytic on dz = lambda/4 (3.1 sub-steps per
  carrier only in the sub-steps, M = 9) 0.3476 (0.9 % from the fine grid; sigma 0.0015).
- A3 (Cart3D, 266 nm along y polarised along z, w0 = 40 um, a0 = 0.004, hydrogen, main step lambda0/8 = 3 carrier periods,
  cutoff 1e-8): 465 electrons, all tagged spot 3; max |u_z + int_{t_b} E_z dt| = 2.0e-3 a0 with 32 sub-steps per period (M = 13),
  1.35e-4 a0 with 128 (M = 49): second order. With the old default cutoff 1e-3 the error stopped at ~2e-3 a0 (the cut tail),
  hence the default 1e-5; with w0 = 4 um the reference (field at the final position) was off by the 36 nm drift across the
  waist (~2e-3).
- A4: b(0.4 um) = 0.20000 for n (1 + 0.4 cos(2 pi x / 0.4 um)), b(0.8 um), b(0.2 um) 1.7e-16.
- examples/rz_side_injection.deck (256 x 64, 3 modes, 300 steps, 24 threads): 13.7 s, 7813 electrons from 2 x 10^5 He atoms;
  ionization 81 % of the time (the near test of every ion against the 4 pulses; a transverse reject before the exponential
  added afterwards).

## References
A. E. Siegman, Lasers (1986), ch. 16-17 (Gaussian beams); M. Lax, W. H. Louisell, W. B. McKnight, Phys. Rev. A 11, 1365
(1975) (the longitudinal field of a paraxial beam); field_ionization.md (ADK, the Monte-Carlo step, ionization current);
plasma photocathode (Trojan horse) injection: A. Deng et al., Nat. Phys. 15, 1156 (2019).
