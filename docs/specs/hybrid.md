# Hybrid fluid markers (decision 132)

**Status: stage 1** (plus markers from a plasma state file, collisions with PIC particles, Spitzer nu and markers back to particles, 2026-12-05). Asked for by Alexander (2026-12-04) to model the dense, non-expanding part of a solid foil without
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
not exactly the adiabatic change (a PIC-type fluid scheme). Both are measured in the tests.

## Deck

    hybrid { density (n_e / n_c = Z n_i / n_c), profile = f(x, y, z), element | mass (m_e; default proton), charge_state = 1,
             T_e = 0, T_i = 0 (eV, keV), collision_frequency = 0 (nu / omega0), gamma = 5/3, ppc_x = ppc_y = ppc_z = 2,
             every = 10, force = true, pressure = true, collisions = true, coulomb_log = 0, profile_every = 0,
             collision_frequency = <nu / omega0> | spitzer,
             plasma_state = <ion species>, switch_density, return_density = switch_density }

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


## Collision frequency of the medium (collision_frequency = number | spitzer)

A constant nu of the Drude electrons is not usable for a hot, expanding foil: at the marker edge the medium over-absorbs the
laser, and the heat on the few edge markers drives them to runaway temperatures. collision_frequency = spitzer gives every marker
the electron-ion rate of Braginskii, nu = 1 / tau_e = (4 sqrt(2 pi) / 3) Z n_e e^4 lnL / (m^1/2 T_e^3/2) (code units:
nu / omega0 = sqrt(2 pi) / (3 pi) Z (n_e / n_c) k0 r_e lnL / (T_e / m c^2)^3/2), lnL = coulomb_log or the NRL electron-ion
form (>= 2), not above v_e / r_a (v_e^2 = 3 T_e / m + v_F^2, r_a the ion sphere radius: cold dense matter), with n_i from
the quadratic marker density; the nodes take the electron-weighted mean, sum Z w nu S / sum Z w S. A hot edge thus absorbs
less (nu ~ T_e^-3/2). Test H6: against the NRL number 2.91e-6 Z n_e lnL T_e^-3/2 s^-1, the cap of cold Al in SI, the deposit.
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
Test P7 (test_plasma_state): all markers converted against the analytic state of the file (electrons -1.7e-15, ions, charge
2e-16, momentum 1.3e-15, T_e 100.015 / 100 eV, T_i 20.002 / 20 eV, energy error 1.3e-11), and a threshold between that
converts exactly the markers below it.

## Profile output

hybrid.profile_every = N: dir/hybrid_profile.txt every N steps, per global cell along x: n_e, n_i, T_e, T_i, v_x of the
markers (sums over the cells across, reduced over the ranks).
## Not yet

RZ (the medium in RZ exists; the markers need the radial weights); Z and T from an equation of state; electron heat
conduction; artificial viscosity (shocks); the motional field v x B in the Drude response; advecting P with the fluid;
conversion of PIC particles into markers (only markers -> particles exists); restarts, moving window, GPU kernels
for the marker loops (host loops now, the grid parts on the device).
