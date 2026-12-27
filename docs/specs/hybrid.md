# Hybrid fluid markers (decision 132)

**Status: stage 1** (plus markers from a plasma state file, collisions with PIC particles, Spitzer nu and markers back to particles, 2026-12-05; impact ionization of the markers, 2026-12-17). Asked for by Alexander (2026-12-04) to model the dense, non-expanding part of a solid foil without
kinetic particles: "one can consider [the Drude medium] as consisting of movable hybrid neutral particles carrying current and
pressure. They can be moving according to j x B force and grad P. We can use them to bridge the hydro to PIC."

## Why

A PIC foil at hundreds of n_c with unresolved Debye length cools numerically: the thermal noise of macro-particles with weight
W ~ 1e7 radiates through the grid.
The Drude medium of iRIP (decision 84) describes the dense plasma's optics without particles and without that noise, but it is
fixed in space and its dissipated energy leaves the system. Fluid markers move the medium with the plasma and keep that energy.

## Model (stage 1)

A marker is a group of w ions (charge state Z, mass M) with their Z w electrons: position x, velocity v (non-relativistic),
temperatures T_e, T_i. The markers are a neutral `Species` (hybrid.hpp) not seen by the movers; they migrate between the ranks.

Every field step the grid accumulates the force density on the medium, rho_m E + u x B (rho_m = -div P the medium charge,
u the medium current of the step, fields centred in time, (F^n + F^{n+1}) / 2), and the heat density q += dt nu u^2 / wp^2
(exactly what the medium dissipates, decision 84). Every impulse is kept at the position of the current that carries it, where
wp^2 > 0 and so the markers have deposited mass (Jx (0, 0, 0), Jy (1/2, 1/2, 0), Jz (1/2, 0, 1/2) in cells): f[3 b + a] holds
component a at the position of current b,

    u x B:     each product u_b B at the position of u_b (B interpolated there, linear);
    rho_m E:   summed by parts as (P . grad) E, P_b d_b E at the position of P_b (E interpolated to the charge positions and
               differenced across the P node: the stencil of the medium charge, so the sums agree exactly).

(First version: the force at the Jx nodes from rho_m at the charge positions; the impulse at nodes without marker mass, at the
edges of the medium, was lost: -28 % of the radiation pressure in H2.) Hybrid::impulse sums the grid impulse given, Hybrid::lost
the part at nodes without mass (0 by construction except where P outlives wp^2).

Every `every` field steps (dt_h = every dt) a marker step:

1. shares f (each component at its node type) among the markers by mass, m_p S_p(node) / sum_q m_q S_q(node), and q by electrons, Z w_p S_p / sum Z w S
   (linear weights S): the totals are kept exactly; T_e += dQ / (3/2 Z w);
2. adds the pressure impulse in the material-point (MPM) form with quadratic B-spline weights S_i on the Jx nodes: the nodal
   force f_i = dt_h sum_p w_p (Z T_e + T_i)_p grad S_i(x_p) (w th = V p of the marker), the nodal mass m_i = sum_p m_p S_i(x_p),
   and dv_p = sum_i S_i(x_p) f_i / m_i. sum_i grad S_i = 0: momentum exact; every force sits on a node where the marker has
   mass; a lone marker feels no force of its own; the gradient of S is continuous (no cell-crossing noise). Continuum:
   f_i / dV = -dt_h grad p;
3. moves x += dt_h v, migrates the markers, and updates T_e, T_i adiabatically, T ~ n^(gamma - 1) with n the ion density at
   the marker (quadratic deposit and gather; gamma = 1: isothermal);
4. deposits wp^2 = sum Z w S / dV and nu on the three current positions: the medium moves with the fluid.

The medium state J, P stays on the grid. -div P is not touched, so the Gauss law stays exact. Where wp^2 changes, the medium
energy J^2 / (2 wp^2) changes; the change is booked as `rebuild`, and J is set to 0 where wp^2 becomes 0.

## Energy

dir/hybrid.txt: markers, kinetic sum m v^2 / 2, thermal sum 3/2 w (Z T_e + T_i), heat given, rebuild, momentum, and

    W_field + W_kin + K_medium + kinetic + thermal + (dissipated - heat) + rebuild,

which is constant to the medium and mover tolerances except for the work of the medium force on the fluid (the fluid's motion
does not yet enter the medium equation: no motional term v x B in the Drude electrons' field) and the pressure work, which is
not exactly the adiabatic change (a PIC-type fluid scheme). Both are measured in the tests. hybrid.txt writes them since the
start (2026-12-12, decision 137): force_work and pressure_work, the kinetic energy the markers gained from the medium force and
from the pressure (per marker step, per marker 1/2 m (|v + dv_f|^2 - |v|^2) and 1/2 m (|v + dv|^2 - |v + dv_f|^2), dv_f the
force part), then lost_px/py/pz and impulse_px/py/pz (Hybrid::lost, Hybrid::impulse). Test H5c.
With the current filter (`numerics.filter_passes > 0`, implicit mover only) the medium force uses T^t E, the field the PIC
particles feel (decision 137), and the medium is filtered like the particles: the field step sees T u, the medium equation
T^t Et, the Gauss law T(-div P); the medium current joins the unknowns of the medium GMRES because the filter makes its self
term nonlocal (docs/specs/implicit_mover.md, tests H5d, M12).

### The motional term (hybrid.motional, decision 138; on by default since decision 148)

Off, with a warning, where it is not implemented: the implicit mover with filter_passes > 0, numerics.medium_theta. Without it
the total energy grows by the force work (hybrid.txt).

With `motional = true` the medium moves with the markers, so the field pays the work of the medium force. V is the markers'
mass-weighted velocity at the current positions (Hybrid::deposit_medium). Per field step (medium_motional, from B^n, P^n):
(1) the Drude electrons feel E + V x B (medium.me), which pays the u x B part of the force; (2) the medium charge
rho_m = -div P rides with the fluid: a convective current mj joins the field current and moves P (P += dt mj), so the Gauss
law stays exact. `motional_form = charge` (default): R = rho V at the charge positions, V the mass-weighted mean of the
current nodes around the charge, mj = the transpose of the interpolation of E to the charges; the medium force then uses rho E at
the charges, shared to the same nodes by mass (instead of (P . grad) E), so the field pays exactly the force work
(momentum is kept as well: lost_px = 0). Since 2026-12-22 (decision 150) the nodes are all current nodes around the
charge (two Jx, two Jy, in 3D two Jz): with the two Jx nodes alone the force on edge charges of a tilted surface, which have no
markers at these nodes, was lost without a trace in lost_px (test H4, p-polarized: error of the momentum 7.6 % / 25 % in x / y; now
1.0 % / 4.7 %, the same as without motional). `motional_form = dipole`: mj = -d_b(V_a P_b), the adjoint of
the (P . grad) E force; it transports P as a density, dP/dt = -V dP/dx - P dV/dx in 1D, and in an expanding plasma the
second term damps the ambipolar field. Exact up to the time levels (B^n, P^n in the motional terms, (F^n + F^{n+1}) / 2
and P^{n+1} in the force). Refused with `filter_passes > 0`.
`motional_current = markers` (default): the markers carry the Drude electron velocity u = J / wp^2, so the current moves
with the fluid. Before each marker step every marker fits its u afresh, from u = 0 (stable, H7d), by `motional_sweeps` (10)
Jacobi sweeps u += S^T (J - D(u)) / wp^2, D(u) = sum Z w S u / dV the current the markers carry (S the linear weights of
wp^2); the rest, J - D(u), stays on the grid, and after the move J = (J - D(u)) + D(u) at the new positions (unchanged when
the markers do not move). The remapping error shows in the rebuild term. With `motional_current = grid` J stays on the grid
while wp^2 moves: a moving mirror (H7b) then reflects ~R0 W0 instead of R0 W0 (1 - beta) / (1 + beta), because the
re-deposit of wp^2 (rebuild) returns about the force work to the medium.
Tests (test_hybrid): H7a, a slab moving with V through B_z polarizes to E_y = V B_z (E + V x B = 0): E_y / (V B) - 1 = -1.8e-4,
total energy -1.4e-5 of the energy moved, Gauss 3e-14; without motional E_y = 0. H7b, the H2 mirror moving at beta = +-0.02:
the total is conserved to 3.0e-4 / 5.6e-4 W0 against a force work of +-3.9e-2 W0 (the time levels: 7e-5 / 2.9e-4 at dx / 2;
without motional it changes by the force work), and the reflection has the Doppler factor, R / Doppler - 1 = -1.4e-3 /
-3.1e-3, rebuild 1.3e-3 / 5.4e-4 W0 (motional_current = grid: +3.6e-2 / -5.1e-2, rebuild 3.5e-2 / 5.0e-2 W0). H7d, stability:
a uniform periodic medium in B_z = 0.1 with ballistic thermal markers (v_th = 0.02) and E noise; u is fitted from 0 in every
step (a u kept from the last step grew x3 per 1200 steps: the parts of u the grid does not see accumulated). 10 ps (60000
steps): the electric + medium energy stays flat (last / first quarter 1.04 at 30 n_c, 1.12 at 0.5 n_c), total 5e-6 / 1.6e-5 of
the kinetic energy; the markers lose 0.5 % / 1.8 % of it to the remapping (rebuild). The current on the grid grows linearly
(x12 in 2 ps), without motional x14 / x4 at a far lower level. H7c, an expanding dilute polarized layer
(v_x linear in x, P_x = E0 inside, D = E0 uniform): the charge form gives d int P_x dx / (E0 dL) = 0.926 at L / L0 - 1 = 0.34
(exact would be 1; the central transport of the sharp edge charge is dispersive and some charge reaches the first cell
beyond the markers, where V = 0, and stays), the dipole form 1e-4 (int P conserved); energy to 2 % of the force work (the
time levels), Gauss 1.5e-18.

## Deck

    hybrid { density (n_e / n_c = Z n_i / n_c) | ion_density (n_i / n_c), profile = f(x, y, z), element | mass (m_e;
             one is required, decision 148), charge_state = 1 (0 only with ion_density), T_e = 0, T_i = 0 (eV, keV),
             collision_frequency = 0 (nu / omega0; spitzer with plasma_state) | spitzer | lee_more, gamma = 5/3, ppc_x = ppc_y = ppc_z = 2,
             every = 10, force = true, pressure = true, collisions = true, coulomb_log = 0, coulomb_log_form = perez | multifs,
             profile_every = 0,
             motional = true, motional_form = charge | dipole, motional_current = markers | grid, motional_sweeps = 10,
             ionization = false, recombination = false,
             plasma_state = <ion species>, switch_density, return_density = switch_density,
             return_density_from = all | markers, switch_atoms = 0, return_atoms = switch_atoms,
             electron_return (true with return_density > 0, motional and motional_form = charge) }

Needs `numerics.solver = irip` (the medium); works with particles and either mover. The run summary prints the sound speed
c_s = sqrt(gamma (Z T_e + T_i) / (M + Z)) and the fluid Courant number c_s dt_h / dx.

## Tests (tests/test_hybrid.cpp)

- H1: centred rarefaction of a gamma = 5/3 slab into vacuum against the analytic simple wave
  (n / n0 = (3/4 + xi / (4 c0))^3, v = (3/4)(xi - c0), xi = (x - x0) / t): the mass and momentum through x0, the profile
  (bins of 2 cells with linear weights against the analytic profile under the same kernel; point counts are quantized in
  steps of one marker). dx = lambda/20: mass +3e-4, momentum -0.49 %, L1 2.3 %; lambda/40: +4e-4, -0.21 %, 2.0 %. v and T
  follow the simple wave to ~1 % down to xi = -0.8 c0; the outermost markers reach -1.8 c0: below n0 / (2 ppc_x) the
  analytic tail holds less than one marker per cell.
- H2: a pulse reflected by a lossless 30 n_c slab of markers: the markers' momentum = (1 + R) W0 / c. Second order in dx (the
  skin depth is 0.6 cells): -2.5 % at dx = lambda/20, -0.6 % at lambda/40 (HYB_RES = 2 runs H1 - H4 at dx/2).
- H3: nu = 0.3 (gamma = 1): the markers' thermal energy = the dissipated energy (5e-15), the energy balance (8e-8), the momentum
  (1 + R) W0 (absorption lowers R): -2.5 %, -0.6 %.
- H4: tilted facets: the pulse on a blazed sawtooth grating of markers (facets at 15.9 deg, period 3.8 lambda, orders up to
  |m| = 3), both momentum components of the markers against the field momentum lost, sum E x B dV (collocated; Fourier shift
  along the periodic y for the half-cell offsets). For every geometry exactly: markers' momentum = grid impulse (4e-14), lost
  impulse 0.

  | case | dx = lambda/20 (x, y) | lambda/40 (x, y) |
  |---|---|---|
  | s-polarized, nu = 0 | -2.2 %, +0.4 % | -0.5 %, +0.1 % |
  | p-polarized, nu = 0.3 (absorbed 0.31 / 0.26) | +1.0 %, +4.7 % | -1.3 %, +2.3 % |

  p-polarized: the resonance layer (the deposit edge passes through n_c) is the 1-2 cell edge of the markers, so the
  absorption itself depends on dx. p-polarized with nu = 0 is excluded: the undamped resonance shrinks to the grid scale and
  its discrete force does not cancel (+0.3 W0 of spurious impulse over 6 periods while the field momentum is constant). Runs
  with oblique p-polarized light on sharp hybrid edges need nu > 0.

Pressure-force history: the first form (the central difference of the linear deposit of p, shared by the mass at each node)
pinned lone markers to the cell centres (a self-force ~ (f - 1/2) th / dx) and dropped the impulse at nodes without mass; the
front of H1 stalled at -1.8 c0 at every resolution, momentum -4 %. A symmetric SPH-type pair form and MPM with linear weights
fixed the front but were noisy where the markers thin out (pairing, cell crossing).


## From a plasma state file (the hydro bridge)

    plasma_state { file = ... }            # as for the particles (docs/specs/plasma_state.md)
    species Al { element = Al, plasma_state = Al, ... }
    species electrons { plasma_state = electrons, ... }
    hybrid { plasma_state = Al, element = Al, switch_density = 10, ... }

Every sampling point of the box with n_e = sum clamp(Zbar, 0, Z_nuc) n_i >= switch_density goes to a marker that carries the
file's n_i dV, Zbar (per marker: attribute zb), T_e, T_i and v at its point; every point below is loaded as particles (the
same n_e at the same point, so never both). One ion species yet. The run summary gives the largest wp^2, Z, T_e and sound
speed of the markers; plasma_state.txt the particles left to the markers. Test P6 (test_plasma_state): the split, the
marker state, particles + markers = all electrons, sum wp^2 dV = sum Z w (round-off).

## Collisions of PIC particles with the markers (hybrid.collisions = true, coulomb_log = 0: automatic)

Particles and markers meet only through the fields unless they collide: corona ions would fly through the foil and hot
electrons cross it without heating it. Every marker step, per cell (nearest cell), the markers form a drifting Maxwellian
background (ions: n_i, mean Z, M, T_i; their electrons: Z n_i, T_e; the mass-weighted v). Every particle in the cell collides
once with a partner drawn from each population: the binary collision of Perez et al. 2012 (collision_kernels.hpp) with the
partner's density times dt_h, only the particle updated; the Debye length of the background (not below the interatomic
distance) or the fixed log. The markers of the cell take minus the particles' momentum and energy change: the same velocity
change dP / M_cell for all, the rest of the energy as heat (equal temperature change) into T_e (collisions with the
electrons) or T_i (with the ions). Exact conservation, except where a temperature would turn negative (clamped,
collision_deficit). hybrid.txt: collision_px, py, pz, collision_energy, collision_deficit (given to the markers).

(The pressure of the PIC particles in the marker region added to the marker pressure was tried and dropped: a neutral gas
pushed the markers with -p A while it lost no momentum. The electron pressure reaches the markers through the field.)

Tests: H5a, an electron beam (beta = 0.05) in cold markers (30 n_c, lnL = 10) against the NRL slowing-down rate,
nu_s = k0 r_e lnL / beta^3 [2 n_e + Z^2 n_i (1 + m / M)] with |v| falling at nu_0^ee: momentum loss 0.0634 vs 0.0638;
H5b, a full run: the markers' momentum and energy change = the collision totals (4e-15, 4e-13).
H5c (decision 137), a PIC electron beam (u_x = 0.1) through a marker slab, 3 marker steps: the markers' kinetic energy change
= force_work + pressure_work to 4.6e-16 (both nonzero, 1.1e-5 and 1.5e-5); with pressure = false = force_work to 0, pressure_work 0.
H5d (decision 137): E_x = g y + a (-1)^j, uniform P_y, u = 0, one accumulation with filter_passes = 2: the impulse at the J_y nodes
= dt P_y g to 2.4e-15 (the Nyquist mode removed, the gradient kept); without the filter it is 2.7 off (the Nyquist mode).


## Collision frequency of the medium (collision_frequency = number | spitzer)

A constant nu of the Drude electrons is not usable for a hot, expanding foil: at the marker edge the medium over-absorbs the
laser, and the heat on the few edge markers drives them to runaway temperatures. collision_frequency = spitzer gives every marker
the electron-ion rate of Braginskii, nu = 1 / tau_e = (4 sqrt(2 pi) / 3) Z n_e e^4 lnL / (m^1/2 T_e^3/2) (code units:
nu / omega0 = sqrt(2 pi) / (3 pi) Z (n_e / n_c) k0 r_e lnL / (T_e / m c^2)^3/2), lnL = coulomb_log or, without it, that
of the binary collisions (below), not above v_e / r_a (v_e^2 = 3 T_e / m + v_F^2, r_a the ion sphere radius: cold dense matter), with n_i from
the quadratic marker density; the nodes take the electron-weighted mean, sum Z w nu S / sum Z w S. A hot edge thus absorbs
less (nu ~ T_e^-3/2). Test H6: against the NRL number 2.91e-6 Z n_e lnL T_e^-3/2 s^-1, the cap of cold Al in SI, the deposit.

`coulomb_log_form = multifs` (decision 158, for comparisons): the electron-ion logarithm of the hydro code MULTI-fs instead (formula:
collisions.md), from n_e, T_e and Z of the marker, in nu, the heat conduction, the electron-ion exchange and the collisions of PIC electrons with the
marker ions. Set it in the electron-ion `collisions` block too, otherwise particles and markers differ. Test H6e.

Automatic lnL (decision 156): the formula of the particles' binary collisions (collisions.md, Pérez et al. 2012) for an electron with v^2 =
3 T_e / m on an ion at rest: lnL = max(2, 1/2 ln(1 + lambda_D^2 / b_min^2)), 1 / lambda_D^2 = n_e / T_e + sum Z^2 n_i / T_i (units with 4 pi e^2 = 1; all
kinds of ions), lambda_D not below (3 / (4 pi max(n_e, n_i)))^(1/3), b_min = max(Z e^2 / (3 T_e), hbar / (2 sqrt(3 m T_e))). It enters nu, the heat
conduction and the electron-ion exchange. Before, the markers had the NRL logarithm, screened by the electrons only: larger by 30 - 40 % in hot
plasma, so the collision rate changed when a marker became particles. Test H6d: against the collision routine of the
particles, 5.9e-4 for lnL 2 .. 8. For Al:

| n_e / n_c, T_e / T_i [eV], Z | 104, 40 / 8, 3 | 72, 110 / 25, 9 | 55, 300 / 30, 11 | 10, 500 / 100, 11 | 1, 1000 / 200, 11 |
|---|---|---|---|---|---|
| NRL (before) | 2 (minimum) | 2 (minimum) | 2.70 | 4.32 | 6.51 |
| as the particles | 2 (minimum) | 2 (minimum) | 2.05 | 3.12 | 4.96 |

`lee_more` keeps its own logarithm (fi_transport.md): the same form with ion screening, T_eff = sqrt(T_e^2 + T_F^2) and the ion sphere radius as the
lower limit of lambda_D.

## Markers back to particles (return_density; plasma_state only)

With plasma_state the markers that expand below `return_density` (n_e / n_c, default switch_density; 0: never) become PIC
particles at every marker step: after the move and the adiabatic update, every marker with Z ns < return_density (ns its
ion density from the quadratic deposit) is replaced at its position by two electrons of weight Z w / 2 with u = v +- s n
and, for each charge state of the mix of Z (floor and ceil, weights such that the mean is Z, as the loader), two ions of
weight f w / 2 with u = v +- s' n' (n, n' random directions; s, s' such that the pair has the marker's kinetic energy plus
3/2 Z w T_e resp. 3/2 f w T_i, relativistic energy solved by bisection). Charge (all at one point: no field change),
momentum (m u = m v) and energy are those of the marker; the relativistic remainder is booked as conversion_error in
dir/hybrid.txt (with converted, converted_ions, converted_energy). The particles go to the plasma_state electron and ion
species. The medium of the marker disappears with it (wp^2 rebuilt; its J energy booked as rebuild); the polarization P stays
on the grid (frozen where wp^2 = 0, the Gauss law exact). Why: single markers can leave an expanding foil and drift
through the corona, and nothing turned the expanding foil surface back into kinetic plasma.
After a conversion the remaining markers take their density without the converted ones as the reference of the next adiabatic
update (2026-12-15): before, a marker next to converted ones saw its density fall at the next step and cooled as if it had
expanded, with no pressure work to pay for it. Test P7c (markers at rest, no force, no pressure: the energy of the markers
plus that converted over the next step is constant to 1e-16; -5.6 % before).
`return_density_from = all` (the default since 2026-12-15; markers: the old way) puts the threshold on the full n_e at the marker, Z ns + the PIC electrons
(the same quadratic weights). With the markers alone a marker at the foil surface sees about half the density (nothing on
the vacuum side) and converts too early; each conversion uncovers the next layer. Test P7d (markers at rest: step 2 converts
0 markers, with the markers alone 196).
Test P7 (test_plasma_state): all markers converted against the analytic state of the file (electrons -1.7e-15, ions, charge
2e-16, momentum 1.3e-15, T_e 100.015 / 100 eV, T_i 20.002 / 20 eV, energy error 1.3e-11), and a threshold between that
converts exactly the markers below it.

## Electrons between the markers and the particles (electron_return; decision 157)

Kinetic electrons that enter the dense plasma are neutralized by a return current of the medium. The electrons of that current come
from the front of the marker region, and the medium keeps them there as its charge -div P < 0: electrons without temperature,
pressure or collisions, which stay when the markers around them become particles. The total charge is right, but kinetic electrons are
missing in front of the dense plasma, and as many too many are inside.

With `electron_return` the medium charge is -div P + qs, and electrons go over between the two at every marker step, after the
conversion of the markers. The charge deposit of every electron emitted is subtracted from qs, that of every electron taken up is
added. So the total charge density and E do not change, and the Gauss law stays exact. What is exchanged is decided at each charge node
by the time mean over one laser period of -div P plus the electrons already exchanged there.

- Out: nodes with too many medium electrons where the markers have n_e < return_density, or at the edge of the medium. Pairs of
  electrons +-p from a Maxwellian with the local T_e of the markers, no net momentum; a pair weighs return_density dV / (markers per
  cell). The markers around pay the energy, at most half of their heat. Where markers exist one standard deviation of the particle noise
  stays in the medium.
- In: cells with a marker density n_e >= return_density and too few medium electrons. PIC electrons with less than 3/2 T_e in the
  frame of the markers are taken out up to the charge missing; their momentum and energy go to the markers of the cell.
- hybrid.txt, last columns: `electrons_out`, `electrons_in`, `electrons_out_energy`, `electrons_in_energy`, `electrons_left`.

Not contained: the heat that the return current carries from the interior to the front. The front pays 3/2 T_e of its own
temperature for each electron, the interior keeps the heat of those it gave.

Test P11 (test_plasma_state): a charge set by hand between two columns; charge density of both together 1.2e-16, energy 7e-16,
momentum 6e-16, emitted electrons 95.7 eV from markers of 100 eV, only cold electrons taken up; 1 and 4 ranks.

## Heat exchange and heat conduction (ei_exchange, heat_conduction; decisions 154, 155)

Both are on by default with `collision_frequency = spitzer | lee_more` (so with every plasma state file), off with a number.

- Electron-ion exchange in every marker, after the ionization and before the kinds of a cell share their temperatures:
  dT_i/dt = 2 (m_e / M) Z (T_e - T_i) nu_x, Z T_e + T_i kept. Exact for a fixed nu_x, nu_x taken at the middle of the step. nu_x is
  Braginskii's 1 / tau_e with the logarithm of the medium and a cap on every electron: an electron of speed v collides at min(C / v^3, v / r_a),
  as in the binary collisions, not at C / v^3 with a cap on the average (decision 155). The exchange is proportional to the integral of
  min(C, v^4 / r_a) (-df/dv) dv; for a Maxwellian nu_x = R / tau_e with

      R = e^(-x^2/2) + (8 - e^(-x^2/2) (x^4 + 4 x^2 + 8)) / x^4,   x^4 = C r_a / v_t^4 = 3 sqrt(pi/2) r_a / (v_t tau_e),   v_t^2 = T_e / m.

  In a mixture C and r_a are those of the marker's own ions, as in the particle collisions. With lee_more the integral is taken over the
  Fermi distribution (my choice; for T_e >> T_F the same R), without the conductivity factor A^alpha g_ee that the medium's nu
  contains; with a number, nu_x = nu. The medium's nu and the heat conduction keep the cap v_e / r_a on the average.
- Electron heat conduction: 3/2 n_e dT_e/dt = div(kappa grad T_e), kappa = g(Z) n_e T_e tau_e / m_e, g = 3.20 (Z = 1) .. 128 / (3 pi)
  (Epperlein & Haines 1986; fit within 2 %); with lee_more g goes to pi^2 / 3 in a degenerate plasma (interpolation, my
  choice). No magnetic field in kappa. The flux through a face is limited harmonically to f n_e T_e sqrt(T_e / m_e), f =
  `heat_flux_limit`. Implicit Euler on the Jx nodes with the quadratic weights of the pressure, conjugate gradients on the grid of all
  ranks. The heat of a node is the sum of its face fluxes, so the total is exact to round-off; nodes that lose share
  the loss by the markers' heat, so no T_e becomes negative.
- Closed at the marker edge: no heat goes by this term into vacuum or into the kinetic plasma. Kinetic electrons bring heat into the
  markers by collisions only.
- The heat capacity is that of a classical gas (3/2 T), also with lee_more.
- hybrid.txt: `ei_heat` (net heat from electrons to ions), `conducted_heat` (heat moved between nodes).

Tests (test_hybrid_heat): H11a uniform markers against the rate equation in SI units (Runge-Kutta): Al 6.2e-7,
dense Al (104 n_c, 40 eV, the cap at work) 8.7e-8, a mixture of H and C 2.5e-5. H11e the factor R against the integral over the
distribution: Maxwell 1.2e-12, Fermi 3.7e-7. H11b a 1 % wave of T_e along the diagonal, constant nu: decay rate -4.5 % / -1.3 % with 24 / 48 cells per wavelength. H11c
kappa ~ T^5/2: the self-similar heat wave (Zel'dovich & Raizer): L1 2.0e-3 while the front moves from 1 to 1.4 um. H11d
flux at the limit: 3e-5. Energy 1e-14 in all. Rank grids: tests/mpi_grid.sh hheat.

With the rates of decision 154 the ions of the markers heat faster than the PIC ions: the slow electrons, which carry most of the exchange, reach the cap v / r_a
first, and a cap on the average does not see that. Uniform Al boxes, rise of T_i in 30 fs [eV]:

| n_e / n_c, Z, T_e / T_i [eV] | cap on the average, NRL lnL (154) | cap per electron (155) | and lnL of the particles (156) | particles |
|---|---|---|---|---|
| 104, 3, 40 / 8 | 1.42 | 0.84 | 0.84 | 0.75 |
| 72, 9, 110 / 25 | 5.1 | 3.60 | 3.60 | 2.9 |
| 55, 11, 300 / 30 | 5.7 | 4.84 | 3.76 | 3.5 |

The rest of the difference is mostly numerical, on the PIC side: electrons and ions of unequal weight scatter by a large angle per step; with equal
weights the first box gives 0.81. Whether the cap v / r_a is right in warm dense matter is not decided by this comparison.

## Impact ionization of the markers (hybrid.ionization = true; decision 139)

Z of a marker is no longer fixed: with `ionization = true` (needs `element`) the markers are ionized by electron impact,
with the RBEB cross-sections sigma_k of the PIC impact ionization (impact.hpp, the same levels I_k of atomic.hpp), in two
channels:

- Thermal, by the marker's own electrons: dZ/dt = n_e [(1 - f) <sigma_k v> + f <sigma_k+1 v>] with Z = k + f (the mix of
  floor and ceil, as the loader and the conversion), n_e = Z n_i (n_i of the last marker step). <sigma_k v> is the average
  over a Maxwell-Juettner distribution at T_e, tabulated once per element (`hybrid_rate_table`: 160 points, 0.05 eV ..
  4 MeV; stored as <sigma v> exp(I_k / T), which is smooth, and multiplied by the exact exp(-I_k / T) at the lookup).
  The electrons pay: 3/2 Z T_e + C(Z) is constant per marker, C(Z) = sum of I_k up to Z (linear in f between). Midpoint
  sub-steps with dZ <= 0.02 and |dT_e| <= 2 % per sub-step.
- By the PIC electrons, in the collision cells (`hybrid_collide`): per electron and marker cell the probability
  1 - exp(-n_i sigma_k v dt) with the level k drawn from the floor/ceil mix (`impact_pair`, as for PIC ions, several levels
  in one step possible); the electron is slowed by the mean energy lost per event (no secondary PIC electron is made: it
  joins the marker electrons), the energy and momentum it loses go to the markers of the cell, I_k into the ionization
  energy and the rest into T_e. Every marker of the cell gets the same dZ (sum of the events / sum w), capped at Z_nuc.
  Neutral markers (Z = 0) have no Coulomb collisions, only these.

When Z changes the marker mass w (M + Z) changes with it: v is scaled by (M + Z) / (M + Z') (momentum kept), the kinetic
energy change goes into T_e, and the Drude velocity the marker carries (motional) by Z / Z'. The medium follows at the next
deposit (wp^2 = sum Z w S / dV). No field ionization of markers (Alexander, accepted on 2026-12-21, decision 139): in a strong field a marker becomes PIC particles and ADK takes over.
dir/hybrid.txt: `ionizations` (sum w dZ, all channels, net of recombination), `ionizations_pic` (by PIC electrons), `ionization_energy` (sum of
the ionization energies, part of the total column), `ionization_deficit` (heat T_e could not pay), `recombinations` (sum w (-dZ) of the markers whose Z fell in a
step).

Dense neutral matter: with plasma_state `switch_atoms` (n_i / n_c, 0: off) every point with n_i >= switch_atoms becomes a
marker too, whatever its charge state (Z = 0 included); `return_atoms` (default switch_atoms) keeps such markers from going
back to particles while their n_i stays above it. Without a hydro file, `ion_density` (n_i / n_c, instead of density)
allows `charge_state = 0`.

Tests (test_hybrid H8, test_plasma_state P8):

- H8a: the table against the direct momentum integral (H, He, Al levels 0, 4, 8, 12; 3 eV .. 20 keV): 4.1e-4; against the
  measured rates (Voronov 1997 fits, 10 .. 300 eV): H -8 % .. +7 %, He +5 % .. +24 % (RBEB itself).
- H8b: hydrogen markers (Z0 0.1, 20 eV, 100 n_c) against an RK4 solution of the rate equation for (Z, T_e): 6.2e-4,
  energy 5.8e-16; carbon (Z0 2, 300 eV, 10 n_c): the average-ion mix against the full populations of all charge states:
  mean Z to 0.4 % (Z 4.125 vs 4.142 at t = 1000).
- H8c: full run, uniform hydrogen markers (300 steps): each marker follows hybrid_thermal_ionize to 1.1e-15, thermal +
  ionization energy constant to 2.9e-14, wp^2 = Z n_i to 4e-15.
- H8d: 1e5 electrons of 1 keV through neutral H markers: events / (1 - exp(-n sigma v dt)) - 1 = +0.0039 (4877 events),
  32.9 eV lost per event; no Coulomb collision at Z = 0.
- H8e: full run, neutral H markers and hot PIC electrons: sum w dZ = the counted ionizations (3e-15), momentum 7e-16, energy
  (incl. the ionization energy) 1.4e-14.
- P8: a state file with neutral Al (Z = 0) on one side: markers exactly where n_i >= switch_atoms or n_e >= switch_density
  (0 points on the wrong side, 714 neutral markers, Z as in the file to 1e-14); the return step converts exactly the markers
  below both thresholds (514 of 514) and keeps the dense neutral ones (562).

Without recombination Z only rises; fine while the markers are heated, not for a cooling dense plasma: see the next section.

### Three-body recombination (hybrid.recombination = true; needs ionization)

The inverse of the thermal channel, by detailed balance with the same RBEB rates: an ion k + 1 recombines to k at
n_e^2 <sigma_k v> exp(I_k / T_e) Lambda^3 / 2 (Lambda = h / sqrt(2 pi m T_e); statistical weights g_k = g_k+1, my choice),
so the thermal channel alone relaxes to Saha. In the mix of floor / ceil: dZ/dt = n_e [(1 - f) S_fl + f S_fl+1] -
n_e^2 Lambda^3 / 2 [f S~_fl + (1 - f) S~_fl-1] (S~ = S exp(I / T), the table hybrid_rate_tilde: the exponential cancels, no
overflow at low T). The recombination energy heats the electrons through the same energy curve 3/2 Z T_e + C(Z) = const. Where
the net rate changes sign within a sub-step the marker goes to that equilibrium (bisection on the energy curve) and stays
for the rest of the marker step (the relaxation is fast in dense matter: stiff).
The floor (Alexander, accepted on 2026-12-18, "Floor = file's Z"): Z never falls below the Z the marker had at load (marker
attribute zf; with plasma_state the Z of the hydro equation of state, which contains pressure ionization), nor below 0.05.
Why: Saha has no pressure ionization; for Al at solid density it gives Z = 0.11 at 2 eV, 1.0 at 10 eV (0.64, 2.0 with
ion-sphere lowering), where cold Al has Z ~ 3: without a floor the cold foil would lose its conduction electrons. So
recombination only takes back what ionization added.
Tests: H9a, hydrogen (one level: the mix is exact) at 100 n_c from Z 0.9, 3 eV: the rate equation with detailed balance
(sv from the RBEB integral, RK4) to 2.7e-4 at t = 0.03 .. 30 omega0^-1, the end state Z 0.534, 11.3 eV = Saha in SI units
(h, m_e, e) to 7e-16, energy 3e-16; H9b, solid Al from Z 3.5 at 2 eV: down to the floor 3 exactly, T_e = 15.6658 eV =
(3/2 3.5 2 eV + I_3 / 2) / (3/2 3), from Z 3 nothing; H9c, run (Al, 30 n_c, 30 eV, charge_state 1): kdeg of the setup = SI
to 1.6e-11, Z 1.24 with recombination vs 2.45 without, floor kept, energy 1.3e-14.

## Several ion species (decision 140)

One fluid, several kinds of markers: block `hybrid` is kind 0, every block `hybrid_ions <name>` adds one kind with its own ion
mass, element (ionization tables), charge state, density, temperatures and, from a plasma state file, its own file species.

    hybrid_ions <name> { element | mass (m_e), charge_state = 1, density | ion_density, profile = that of hybrid,
                         T_e, T_i = those of hybrid, enabled = true }       # without a plasma state file
    hybrid_ions <name> { plasma_state = <ion species>, element }           # with one (n_i, Z, T, v from the file)
    hybrid { ..., equilibrate = true }

- Loading: every kind at the same points (the ppc lattice of `hybrid`), each with its own n_i dV and Z. With a plasma state
  the switch is on the total n_e of the file at the point; every ion species of the file needs its kind (otherwise its
  dense part would be lost), and every kind its ion species.
- One fluid: the pressure step and the medium force give every marker at a place the same acceleration (force and mass
  summed over all markers, mass w (M_k + Z) per marker), so the kinds do not separate. Missed: diffusion of one species
  through the other (barodiffusion, thermodiffusion), small in the dense bulk the markers stand for.
- Medium: wp^2 = sum Z w over all kinds. Spitzer: nu_p = nu(n_e,total, Z_p, T_e,p), n_e,total from the deposit of Z w;
  the electron-weighted mean at a node is then C n_e sum Z^2 n / sum Z n, the mixture rate with Z_eff (test H10c).
- Collisions with PIC particles: per cell one background population per kind (n_i, n_e, Z, T of that kind, all with the
  mass-weighted v of the cell); the particles collide with each in turn; dP, dE go to all markers of the cell as before.
  Kind 0 keeps the random numbers of one kind (bit-identical runs with one kind).
- Ionization: per kind its element's tables. PIC impact: the ionizations of kind k go to the markers of kind k. Thermal:
  n_e at the marker = the electrons of all kinds.
- Equilibration (`equilibrate = true`, more than one kind): each step the kinds of a cell reach one mean T_e (Z w-weighted)
  and one mean T_i (w-weighted): every marker of kind k is scaled by Tbar / T_k, so the spread within a kind stays (setting
  every marker to the cell mean smoothed T inside one species: H10a then differed by 1e-3 from one kind). Energy kept
  exactly, the moved energy in hybrid.txt, column `equilibration`.
  Instant exchange: electron-electron at once, ion-ion fast in the dense plasma (a choice; Alexander, accepted on 2026-12-21, decision 140).
- Back to particles: the threshold on the total n_e at the marker (all kinds convert together); the ions of kind k go to
  the PIC species of the file species of kind k.
- Tests (tests/test_hybrid_kinds.cpp, test_plasma_state P10): H10a a D-T slab expanding into vacuum: D and T co-move to
  round-off, and the run equals one kind of the mean mass (the one-kind code is the reference); H10b equilibration against
  the analytic means, energy to round-off, off keeps every kind; H10c Spitzer of an H-C mixture against NRL with Z_eff;
  P10 a file with Al and C: each kind's w and Z equal its species at the point, switch on the total n_e, electrons of all
  points, return of both kinds to their species (counts, charge, momentum).

## Profile output

hybrid.profile_every = N: dir/hybrid_profile.txt every N steps, per global cell along x: n_e, n_i, T_e, T_i, v_x of the
markers (sums over the cells across, reduced over the ranks).
## Known limitation: the ions are heated where markers and particles meet

At the edge of the markers the kinetic ions are pulled inwards by the field of the kinetic electrons, while the markers are pushed outwards
by their own pressure. The two groups of ions drive into each other, and the relative motion becomes heat. Uniform Al plasma at rest, half
markers, half particles, T_i = 100 eV at the start, after 0.45 ps: ions of the last 60 nm on the particle side 550 - 850 eV, against 90 - 130 eV in a
fully kinetic run. The layer is 0.1 - 0.2 um thick and follows `switch_density`; more particles or a finer grid do not remove it. Do not use the ion temperature
near the switch density.

## Not yet

RZ (the medium in RZ exists; the markers need the radial weights); Z and T from an equation of state (Z now changes by
impact ionization and recombination, not by field ionization); heat flow from the markers into the kinetic plasma; artificial viscosity (shocks);
conversion of PIC particles into markers (only markers -> particles exists); restarts, moving window, GPU kernels
for the marker loops (host loops now, the grid parts on the device).
