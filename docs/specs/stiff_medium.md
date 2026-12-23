# Stiff collisional Drude medium in iRIP

A strongly compressed plasma is a Drude medium with
omega_p dt and nu dt far above 1 (1e5 n_c at c dt = dx = lambda/20: omega_p dt = 99; nu up to a few hundred omega0). The
medium step is Crank-Nicolson (docs/specs/linear_medium.md, decision 84): unconditionally stable with an exact energy identity.
Open were the accuracy of the slow physics and the fate of the unresolved fast mode.

## Test S1 (tests/test_stiff_medium.cpp)
B_z = cos(k s) in a uniform medium, s = x (the implicit axis) or y, 32 cells per wavelength, E = J = 0 at t = 0 (the fast
transient is excited on purpose), 2000 steps. Reference: the slowest root of gamma^2 - wp2 gamma / (nu - gamma) + k^2 = 0
(magnetic diffusion, gamma ~ k^2 nu / wp2), with k_d = 2 sin(k h / 2) / h of the grid.

| n / n_c, nu / omega0 | omega_p dt | nu dt | gamma vs k_d root (x / y) | GMRES per step (y), max | alternating part of J at n = 1000 |
|---|---|---|---|---|---|
| 1e3, 3 | 10 | 0.9 | -2.2e-8 / 1.1e-8 | 2.9, 7 | 4e-8 |
| 1e4, 30 | 31 | 9.4 | -2.2e-8 / 1.1e-8 | 3.3, 4 | 4e-8 |
| 1e5, 30 | 99 | 9.4 | -3.9e-8 / -4.6e-8 | 4.9, 10 | **0.10** |
| 1e5, 300 | 99 | 94 | -2.2e-8 / 1.1e-8 | 3.4, 8 | 3e-8 |

(against k instead of k_d: -3.2e-3 in all cases, the spatial error (k h)^2 / 24 of 32 cells per wavelength.)

## Findings
1. The slow physics is exact: the diffusion rate agrees with the continuous root to 5e-8 at any omega_p dt and nu dt, along
   both axes. The linear solve stays cheap (at most 10 GMRES iterations; along x the uniform case needs none).
2. The unresolved plasma oscillation is not damped at the physical rate. Crank-Nicolson maps it to a period-2 dt mode with
   |z| per step ~ 1 - 2 nu / (omega_p^2 dt) instead of exp(-nu dt / 2): at 1e5 n_c, nu = 30, about 2e-3 per step instead of 4.7.
   A transient or the shot noise of the beam therefore leaves a slowly decaying Nyquist oscillation of J and E in the core
   (10 % of J after 1000 steps in S1; the energy of the ringing in FT1 was negligible). Where nu >> omega_p^2 dt (1e5 n_c,
   nu = 300) it dies at once.

## The fix: `numerics.medium_theta` (decision 145, accepted on 2026-12-20)
Alexander: "Yes, implement theta"; on theta on both sides with a per-cell blend (relayed): "yes, sounds reasonable. go".

Equations per medium component (u the current the field sees, J^{n+1} = J^n + (u - J^n) / theta):

    (u - J^n) / theta = dt (wp2 E^{n+theta} - w02 P^{n+1/2} - nu u),   E^{n+theta} = 2 theta Et - (2 theta - 1) E^n

Et is the work field of the box closure (the time-centred field the current sees; it contains -dt/2 u for y, z), so theta = 1/2
is Crank-Nicolson, and CN keeps its own arithmetic (bit for bit). E^n at the current: Ex^n along the RIP axis x (RZ: Ez^n),
exact; for y, z (RZ r, phi), whose currents sit at i + 1/2, the fourth-order interpolation (9 (E_i + E_{i+1}) - E_{i-1} -
E_{i+2}) / 16. u is local and linear in Et, so the closure's GMRES solve and its preconditioner change only in the diagonal.

theta: a number in [0.5, 1], or `auto`: per cell theta = 1/2 + 1/2 r / (1 + r), r = (omega_p dt / a0)^2,
`numerics.medium_theta_a0` (default 10, Alexander, accepted on 2026-12-21: "set 10"; it was 1 when proposed). Not with model = bound, hybrid.motional or the filtered medium (refused).

Energy: the medium dissipates dt nu u^2 / wp2 + (2 theta - 1) dt u (E^n - Et0) + (theta - 1/2) (J^{n+1} - J^n)^2 / wp2
(Et0 = Et without the own current), booked per cell into `dissipated` and into the Ohmic heat of hybrid markers: W + K +
dissipated stays exact.

## Results (tests S1, S2, L1, RZ, FT1; the CPU cluster, 2026-12-20/21)
S1, theta > 1/2 (the alternating part of J at n = 10, 100, 1000; rate against the k_d root):

| case | theta | along y | along x (RIP axis) | alternating part of J |
|---|---|---|---|---|
| 1e5 n_c, nu 30 (omega_p dt 99) | 1 | 1.8e-5 | -4.8e-3 | 3e-10 from step 10 on |
| 1e5 n_c, nu 30 | auto, a0 = 1 | 1.8e-5 | -4.8e-3 | 3e-10 |
| 1e5 n_c, nu 300 | auto, a0 = 1 | 1.8e-4 | -4.6e-3 | 3e-8 |
| 1e4 n_c, nu 30 | auto, a0 = 1 | 1.8e-4 | -4.6e-3 | 3e-8 |
| 1e3 n_c, nu 3 | auto, a0 = 1 | 1.8e-4 | -4.6e-3 | 3e-8 |
| 1e5 n_c, nu 30 | auto, a0 = 10 | 1.8e-5 | -4.8e-3 | 3e-10 |
| 1e3 n_c, nu 3 | auto, a0 = 10 | 9.1e-5 | -2.3e-3 | 9e-6 at n = 10, 3e-8 from n = 100 |
| 1e5 n_c, nu 30, 64 cells per wavelength | 1 | 4.6e-6 | -1.2e-3 | 2e-11 |

The ringing (CN: 0.10 of J after 1000 steps) is gone. The rate along x has a second-order spatial error (ratio 4.0 between 32
and 64 cells per wavelength), comparable to the -3.2e-3 of the grid's k_d against k; with the two-point mean of E^n it was
-9.5e-3. Checks: along y 2e-4, along x 0.2 (k h)^2.

S2, a laser pulse (lambda/20, 1 lambda of 10 n_c then 2 lambda of 1e5 n_c, nu = 0): absorbed 1 - R

| theta | CN | auto a0 = 1 | a0 = 3 | a0 = 10 | 1 |
|---|---|---|---|---|---|
| 1 - R | 4e-12 | 9.6e-2 | 2.0e-2 | 2.0e-3 | 0.18 |

The resolved 10 n_c layer (omega_p dt 0.99) is damped by a0 = 1 (theta 0.75 there); a0 = 10 keeps it nearly CN (theta
0.505). The energy balance holds to 4e-15 in all S2 runs. The default is a0 = 10: Alexander, accepted on 2026-12-21, "set 10" (decision 145).

L1 / RZ (random fields and media, theta 0.6, 0.75, 1, auto): W + K + dissipated to 2e-15 .. 4e-14 (2D, 3D, RZ stretched).
GMRES per step in these strongly mixed media: theta 15 - 109, CN 14 - 92 (wp dt <= 30: 81 vs 69 in 2D, 109 vs 92
in 3D; RZ 81 vs 60). FT1 at 1e5 n_c with auto:
T_e rise -1.6e-4, beam loss -5.9e-4 against the Lee-More ODE (CN: 1.4e-4, -5.5e-4).

## Ranks along y (iRIP x-y split, decision 144; branch theta-xy, 2026-12-22)

A density that varies along y across every rank cut, nu > 0, theta = auto (a0 = 10) and theta = 1. theta > 1/2 at every cut is
checked, and that the dissipated energy is not that of theta = 1/2, so the tests cannot pass with Crank-Nicolson.

- `tests/test_irip_ysplit.cpp` (4 and 8 ranks, omega_p dt 9 .. 18, nu dt 1.5; 3D periodic, and 2D with CPML in y and the edges of the
  medium on the cuts): P/q x q against P x 1 on the same ranks, theta at the cuts read from the medium of the run (auto: 0.658 .. 0.880):
  energies 2.0e-15, K and W_dissipated 1.4e-15, Gauss 2.1e-14, div B 5.1e-16.
- `tests/mpi.sh`, x-y section (omega_p dt 6.3 .. 16.7, theta 0.67 .. 0.86 at the cuts; 2 x 2, 4 x 2, 2 x 4 against 1 rank): explicit mover, theta =
  1/2, auto, 1: the same printed digits; implicit mover, auto: energies 2.7e-11, K 2.0e-11, W_dissipated 1.3e-11, each relative to
  itself (limit 1e-8). The dissipated energy is 37 % (auto) and 28 % (1) above that of theta = 1/2.
  `mcompare` alone divides by the total energy (4e7, the streaming plasma; K ~ 0.5) and does not see an error of 1e-3 in K; its
  optional fourth argument is the limit of K and W_dissipated relative to themselves.

Refused by the code: theta != 1/2 with model = bound, hybrid.motional, the filtered medium; any medium with closure o5, a TFSF laser,
the side tube, or inside the CPML layers.
