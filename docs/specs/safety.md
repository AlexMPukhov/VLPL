# Safe defaults, warnings, energy balance (decision 148)

Some settings give wrong physics without any error. A run must not depend on the user knowing them: the defaults are the
safe choice, missing input that decides the physics is an error, and what remains is warned about at the start or found by
the energy balance at the end. Code: `src/safety.cpp`; tests: `tests/test_safety.cpp`.

## Defaults and required input

| option | before | now | reason |
|---|---|---|---|
| `numerics.shape` | 1 | 2 | grid heating, table below |
| `numerics.filter_passes` with `boost` | 0 | 1 | numerical Cherenkov instability of the streaming plasma (decision 104); not with yee or the implicit mover |
| `numerics.closure` with `boost`, RZ, irip | box | o5 | the oblique dispersion of the box closure: boosted wake 19 % too strong at lambda/16, with o5 within 1 % (decisions 151, 152); box with media, metal, the implicit mover |
| `ppc_theta` (RZ) | 4 | 2 (2 modes - 1), at least 4 | the noise heating grows with the modes at fixed ppc_theta (decision 79) |
| `laser.polarization`, cartesian2d | z (out of the plane) | required | y (p) or z (s) decides the absorption of a tilted target |
| `hybrid`, `hybrid_ions`: ion | proton | `element` or `mass` required | a silent proton target |
| `hybrid.collision_frequency` with `plasma_state` | 0 | spitzer | a plasma from a hydro code is collisional |
| `hybrid.motional` | false | true where implemented, else a warning | without it the field does not pay the force work on the markers: the energy grows |

Benchmark decks in `bench/` that relied on shape 1 now say `shape = 1`: their published numbers stay reproducible.

## Grid heating of the explicit mover

10 n_c, 1 keV, periodic 2D, dx = 25 nm, dy = 50 nm (Debye length 1.8 nm), 100 fs, no collisions. Total energy at the end
over the start (1 = exact):

| particles per cell | shape 1 | shape 2 | shape 3 | shape 1, 1 / 2 filter passes | shape 2, 1 / 2 filter passes |
|---|---|---|---|---|---|
| 1 | 637 | 5.0 | 1.69 | 24 / 7.2 | 1.29 / 1.06 |
| 4 | 55 | 1.95 | 1.21 | 4.2 / 1.94 | 1.09 / 1.03 |
| 16 | 7.3 | 1.23 | 1.06 | - | - |

Shape 2 is much better than shape 1 and still not enough for a dense plasma: add a filter pass and particles.

## Warnings at the start (stderr, `warning: ...`)

- `hybrid` without `collision_frequency`: no resistivity (writing 0 confirms it).
- A plasma of 10 n_c or more, or from a hydro file, without a `collisions` block.
- Explicit mover: the largest cell above 5 (shape 1), 10 (shape 2), 20 (shape 3) Debye lengths and above 0.5 / omega_p; with
  shape 2, 3 and a filter pass no warning. The limits are a choice between the rows of the table, not a stability limit.
- A laser whose field radius grows above 2/3 of the radius of a reflecting RZ wall (`boundary_r = wall`), or above a third of a
  periodic y, z width; with the RZ wall also every laser on a dense target (scattered light).
- No checkpoints: one line in the summary.

## Energy balance at the end

`energy balance: +0.3 % of the initial energy`: the total energy (fields, particles, media, hybrid markers) minus the laser
energy that came in plus the energy that left. Above 5 % a warning. It is made where the code counts every source: Cartesian
boxes with periodic y, z and either periodic x or open x with `output.xflux = true`; without moving window, boost, CPML,
ionization, QED, decays, TFSF, metal or dielectrics. Otherwise one line says why it is not made. It costs nothing: it uses
the numbers of `diag.txt`, `hybrid.txt`, `medium.txt` and `xflux.txt`.
The reference is the larger of the initial energy and the injected laser energy; after a restart the balance starts there.
