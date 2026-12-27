# Plasma state from a file (hydro -> PIC hand-over)

Status: implemented (merged, PR #186; decision 130); deck keys accepted by Alexander on 2026-12-04.

## Physics and equations
The pre-pulse of a laser heats and expands a target long before the main pulse; a radiation-hydrodynamics code models
this stage until the fluid model fails (hot electrons, I lambda^2 ~ 1e15 W um^2/cm^2), and the PIC code continues from
its state. The hand-over is a *plasma state file*: per ion species the number density n_s and the mean charge state
Zbar_s, the electron and ion temperatures T_e, T_i and one fluid velocity v common to all species, at the time of the cut.
VLPL loads from it:

- ions of species s: density n_s(r); charge state per macro-ion from Zbar_s(r):
  - `mix` (default, accepted by Alexander on 2026-12-03): with f = Zbar - floor(Zbar) the fraction f of the ions is
    floor(Zbar) + 1 and 1 - f is floor(Zbar). Done exactly, without random numbers: each sampling point gets two
    macro-ions of weights (1 - f) w and f w (one if Zbar is an integer). The mean charge state and sum Z n_i are those of
    the file at every point; it is the narrowest distribution with that mean.
  - `round`: one macro-ion with round(Zbar) (n_e then deviates by up to 0.5 n_i; reported by the check script).
  - Zbar is clamped to [0, Z_nuc]; a charge state 0 is a neutral atom (it can be ionized later with `ionization = adk`).
- electrons: n_e = sum_s Z n_s with the loaded charge states, at the same points: every point is neutral, the loaded
  state has rho = 0 to round-off and no initial field.
- momenta: u = gamma_f v + u_th g per component (g standard normal), u_th = sqrt(T / m c^2), T_e for the electrons,
  T_i for the ions; the same fluid velocity for all species (no current from the drift, decision of the contract).
  The thermal spread is the non-relativistic Maxwellian (T <~ 10 keV, as in the hot loads of `uth`).
- outside the file grid nothing is loaded; inside the first radius of an RZ file the values at that radius.
- a low-density cut `min_density`: points with n_e < min_density are not loaded for any species (neutral cut). The
  removed particles per species and the removed areal electron density on the axis are reported (stdout and
  `plasma_state.txt`).

Known limits (state them in every plan): only the mean charge state is known (no populations); the hydro electrons may
be degenerate in the cold solid while PIC loads a classical Maxwellian; the Debye length of the solid is not resolved.

## The file (the hydro -> PIC contract of the family; an extension of GEM-PIC-RZ docs/density_file.md)
openPMD 1.1, HDF5, one iteration (`plasma_state.iteration`, default the first), meshes on one common grid, uniform
(`gridSpacing`, `gridGlobalOffset`, `position`) or rectilinear (`gridCoordinates`: absolute paths of the coordinates of
the points, relative to `gridGlobalOffset`), `gridUnitSI`, C or F `dataOrder`. Axes by `axisLabels`, z the laser axis:

| run | axes of the file | file -> run |
|---|---|---|
| RZ | `z`, `r` (or `z` alone: uniform across) | z_run = z + z_origin, r = r |
| cartesian2d | `z`, `x` (or `z`) | x_run = z + x_origin, y_run = x + y_origin |
| Cart3D | `z`, `x`, `y` (or `z`) | x_run = z + x_origin, y_run = x + y_origin, z_run = y + z_origin |

| record | unitDimension | meaning |
|---|---|---|
| `<sp>_density` | L^-3 (unitSI to m^-3) | ion (atom) number density of species sp, all charge states; attribute `element` (checked against the deck) |
| `<sp>_charge_state` | none | mean charge state |
| `T_e`, `T_i` | Theta (unitSI to K; stored in eV with unitSI = 11604.518) or none (eV) | temperatures |
| `velocity/{z, r}`, `{z, x}`, `{z, x, y}` | L T^-1 | fluid velocity (optional: zero) |
| `e_density` | L^-3 | the hydro code's n_e: not loaded, for the check only |

Interpolation: multilinear (bilinear, trilinear) between the points of the file. The hand-over files of the group's hydro code are mapped
to this format by a converter (not part of this repository) until the hydro code writes it itself.

## Discretisation
- Sampling points: those of the uniform loaders (Cart3D / 2D: ppc midpoints per cell; RZ: ppc_z midpoints, ppc_r
  Gauss-Legendre radii, ppc_theta angles). All plasma-state species must have the same ppc and bounds (checked): they
  are loaded at the same points. A macro-particle has the weight n(point) dV(point) (Cart3D: cell volume / ppc; RZ:
  2 pi r dr g_b dz / (ppc_z ppc_theta)); the quadrature is exact for densities linear in z and r (RZ, ppc_r >= 2).
- Block-wise reading (no rank holds the global array): every rank reads the hyperslab of every record that covers its
  box plus one point (`h5::read` with start / count), at the first load of a plasma-state species; the block is freed
  after the initial load (`plasma_state_finish`). RZ: the ranks split z, each reads all radii of its z range.
- Momenta from a generator per cell, seeded with (seed, species, absolute cell) as the hot loaders: the state does not
  depend on the number of ranks.
- Host loop (one-off at the start); the charge states go into the I32 attribute `charge_state` with one kernel. Ion
  species without `ionization = adk` get `charge_state` as with impact ionization (`IonizationConfig::states`, q = 1).
- The omega_p dt check at the start uses the loaded peak n / n_c of each species (n_e for the electrons, Z_nuc^2 n_i / m
  for the ions); the free electrons of a plasma-state ion species are not counted again.
- Not with: a moving window (the entering cells are not in the block), the boosted frame, `t_start`, `self_field`,
  `density_function`, slab keys, `u*` / `uth_*` (the file sets them), a restart (the checkpoint holds the particles).

## Deck interface (accepted by Alexander on 2026-12-04; in the style of GEM-PIC-RZ's `density_file`)
```
plasma_state {
  file          = state.h5      # openPMD plasma state file (required)
  iteration     = 0             # default: the first iteration of the file
  charge_states = mix           # mix (default) | round
  min_density   = 0.01          # n_c (or cm^-3, m^-3): points with n_e = sum Z n_i below are not loaded; default 0
  z_origin      = 10 um         # RZ: run z of the file's z = 0; Cartesian: x_origin, y_origin, z_origin (run axes)
  hold          = 180 fs        # optional, 2D with polarization = z: the start with the laser wave in the plasma ("Held start")
}
species Al {
  element      = Al             # required; mass from the element unless `mass` is given
  plasma_state = Al             # the species name in the file (<name>_density, <name>_charge_state)
  ionization   = adk            # optional: continues from the loaded charge states
  ionization_electrons = electrons
  ppc_z = 2  ppc_r = 2  ppc_theta = 8
}
species electrons {
  charge = -1  mass = 1
  plasma_state = electrons      # n_e = sum Z n_i of the ion species above, T_e
  ppc_z = 2  ppc_r = 2  ppc_theta = 8
}
```

## Laser from the cut (decision 131)
The hydro code is valid only while the plasma at n_c stays collisional and the laser weak; at its validity cut the PIC run
starts. To keep the PIC run short (a few hundred fs, not the ps of the rising edge), the hydro code is run on past its
validity limit by its input (the hand-over then lies shortly before the main pulse); the PIC run continues from that state
with the rest of the laser pulse.

The file carries the laser history after the cut, written by the converter from the hydro code's pulse model:

| item | meaning |
|---|---|
| group `laserHistory` (in the iteration) | datasets `time` (s since the cut, unitSI) and `intensity` (W/m^2, unitSI): I(t) at the focus, cycle-averaged |
| attributes | `peakIntensity` (W/m^2), `wavelength` (m), `timeToPeak` (s, the main peak after the cut), `focus` (m, file z), `waist` (m, 1/e^2 radius of the intensity), `pulseModel`, `beamType`, `polarization` |

Deck: `laser { envelope = plasma_state }` (with the block `plasma_state`). a0 = e E0 / (m c omega) with E0 = sqrt(2 I_peak /
(eps0 c)) (linear polarization), the waist and the focus (file z + z_origin, or + x_origin in Cartesian runs) come from the
file unless given in the block; `duration` and `delay` are refused (the time profile is the table). The envelope at the focus
is sqrt(I(t)/I_peak), interpolated log-linearly in I between the points (exact for exponential edges, the hydro code's model
between its break points), zero outside the table; the table time is counted from the start of the run, so the main peak
reaches the focus at t = timeToPeak. The carrier is sin(omega t') with t' counted from the run start (a Gaussian laser of the
same pulse needs phase = omega timeToPeak mod 2 pi). The paraxial beam (waist, focus, Gouy phase) is that of the built-in
laser; through the open left edge (no TFSF plane, antenna or boosted frame). The wavelength of the file must equal
grid.lambda0 (1e-6 relative). Host and device keep the table (uploaded once in the inflow hook).

Bridge check: a planar case continued (a) by VLPL from the validity cut and (b) by
the hydro code through the same interval, compared at the end: the n_c position, the scale length, the areal densities,
T_e at n_c, the absorbed fraction. In a dense foil the explicit mover heats (omega_p dt > 1,
Debye length unresolved): the check runs with `numerics.mover = implicit` (the O6 mover, energy conserving), which now carries
the per-particle charge states of the plasma-state ions.

## Held start: the laser wave is in the plasma when the particles start (`plasma_state.hold`, decision 159)
A run from a hydro state starts without light in the plasma. Until the laser has reached n_c the plasma there loses heat to the
dense target and gets none. With `plasma_state { hold = T }` the run starts with a prelude of the length T:

1. The whole plasma of the file above `min_density` is hybrid markers at rest: a Drude medium with the density and the collision
   frequency of the file. No particles, no motion, no heating of the plasma.
2. The laser enters with the intensity of the cut (the first value of the table), switched on over 10 laser periods, and
   builds up the standing wave of this plasma. The table time starts at t = T.
3. At t = T the markers are set up again, above `hybrid.switch_density` only, and the particles are loaded from the file. The
   electrons get the drift of the medium at their place, u_z = -J_z / omega_p^2, and the medium keeps the rest of the current. The
   heat of the prelude is given to nobody: the plasma starts with the temperatures of the file.

All output times contain T: the time since the hand-over is t - T; `grid.t_end` includes it. Choose T as the way of the light from the left edge to
n_c and back, plus 10 periods, plus some periods to settle; at the release the code prints how much the heating rate changed over the
last period and warns above 2 %.

Limits: `cartesian2d` with `polarization = z` (the light then moves electrons only along the ignorable axis, div J = 0, no charge stays
behind; with p polarization or in RZ the light leaves charge at the critical surface), the implicit mover, the block `hybrid` with
`plasma_state`, all species from the file, lasers with `envelope = plasma_state`. During the prelude the thin plasma is a
linear medium too: the warnings of the markers about omega_ce / nu and the drift then concern this plasma and have no
meaning for the run. Not removed by the held start: the heat flux of the kinetic electrons still has to build up from a Maxwellian.

## Tests
- Fast (tests/test_plasma_state.cpp, `make test`): P0 the charge states of mix / round; P1 RZ mix: ion numbers = the
  analytic integral to 1e-12 (exact quadrature), sum Z w to 1e-5 (midpoint error of the z^2 term), mean Z of the
  two-state mix exact, neutrality 1e-13, drift and thermal spreads within 4 sigma, radial flow; P2 cartesian2d round:
  every electron weight = n_e(point) dV to 1e-12, Z = round(Zbar) exactly, min_density removes exactly the points below;
  P3 Cart3D mix: electron weights, neutrality; P4 the refused decks. P5 the laser from the cut: a0 from the peak intensity, the waist
  and the focus of the file, the envelope against the analytic Gaussian of the file (3.5e-5), the field against the built-in
  Gaussian laser of the same pulse (3.2e-5 of a0), the refused decks.
- Held start (P12, 1 and 4 ranks): Al layer rising from 0.02 to 4 n_c over 2 um. With collisions: the time-averaged E_z^2 of the held plasma against
  the wave equation (RK4) rms 0.9 %, absorbed fraction 0.6862 against 0.6869. Without collisions: over 6 periods after the release the wave is that of
  a run that stays held, rms 0.7 %; with the quiver velocity of the electrons taken away 31 %. Gauss law 3e-16. The refused decks.
- End to end (tests/plasma_state.sh, `make plasma_state`; in tests/mpi.sh with NP ranks): a pre-expanded Al foil with a
  partly ionized H contaminant (tests/plasma_state_file.py) in RZ (mix with min_density, round) and 2D; the contract
  checks of `tools/plasma_state_check.py` on the first openPMD output against the file; 1 vs NP ranks: plasma_state.txt
  identical, diag.txt to round-off.
- End to end, laser (tests/plasma_state.sh): RZ and 2D vacuum runs with `envelope = plasma_state` against the built-in
  Gaussian laser (a0, duration 20 fs, delay, phase as above): W_field(t) agrees to 4.6e-5 of its peak in both; RZ on 2 and 4
  ranks = 1 rank (2.9e-14 / 2.9e-13 of the peak). The implicit mover with charge states per particle (RZ and 2D mix): max|dGauss| 1.5e-13 / 5.4e-14 over 30 steps, also on 2 and 4 ranks
  (the mover with the species charge alone: 6.5e-2 after 30 steps).
- Results (2026-12-03, the CPU cluster): RZ mix: ions in the box and on the axis 3e-7 / 1e-6, electrons 5.6e-4 / 4.6e-4, n_c at
  the same cell, L 1e-6, neutrality 3e-17, energies within 1.8 sigma, Zbar per cell 6e-14; round and 2D alike; 2, 3, 4
  ranks: plasma_state.txt identical, diag.txt equal to all printed digits.

## References
- GEM-PIC-RZ docs/density_file.md (the density-file format of the family), docs/openpmd_rectilinear.md.
