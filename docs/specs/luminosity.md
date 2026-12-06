# Colliding beams: luminosity and the slice-neutral box

Status: implemented (`src/lumi.*`, `numerics.slice_neutral` in `src/beam_field.*`, decision 126). Benchmark against
GUINEA-PIG: `bench/beam_beam/`.

## Physics and equations
Luminosity per bunch crossing of two beams with densities n1, n2 and velocities v1, v2:

    L = int dt int dV n1 n2 c F,   F = sqrt(|b1 - b2|^2 - |b1 x b2|^2)   (b = v / c; F = 2 head-on at c)

For two rigid Gaussian bunches colliding head-on, L = N1 N2 / (4 pi sigma_y sigma_z) (sigma the transverse rms sizes,
no hourglass). E_cm of a pair (equal masses): E_cm^2 / (m c^2)^2 = 2 (1 + gamma1 gamma2 - u1 . u2), u = gamma v / c;
no cancellation for counter-moving beams (u1 . u2 ~ -gamma1 gamma2).

Disruption, beamstrahlung and pairs are not special here: the beams are self_field species (the steady field of each
beam at the start), the QED block emits photons and creates the coherent (Breit-Wheeler) pairs in the beams' fields.

## Discretisation
- Luminosity (operator `luminosity`, stage Diagnostics, every step): the macro-particles of the two species are binned
  NGP on the grid (`cells_x`, `cells_y`, `cells_z` grid cells per bin; bins at multiples of the cell size, so a bin never
  straddles two ranks), and every pair (i, j) of one bin adds
      dL = N_i N_j F_ij c dt / V_bin
  at its E_cm. As GUINEA-PIG (pairs of macro-particles in its grid cells). Sampled every step at x^{n+1}: the overlap
  integral of densities that vary on sigma_z >> c dt. Cumulative L, L(E_cm > 0.99 E0) (GUINEA-PIG's lumi_ee_high with
  ecm_min = 0.99 E0) and L(E_cm > 0.8 E0) (L_20 of He et al.), and dL per E_cm / E0 bin on [0, 1.05].
  E0: `e0_gev`, default 2 sqrt(gamma1 gamma2) m c^2 of the mean gammas at the first step.
  Host code: the particles are copied to the host every step and sorted by bin (fine for 1e6 - 1e7 macro-particles on
  CPUs; on the GPU a device sort would be needed).
- Slice-neutral box (`numerics.slice_neutral = true`; open x, periodic y and z): a beam alone in a periodic transverse box
  has a net charge per slice. Its k_perp = 0 part has no transverse field but a longitudinal one: Ex0(x) = int rho_bar dx,
  the field of a charged sheet as wide as the box (3e15 V/m for 5e9 electrons in a (166 nm)^2 box: 1.3 % of 5 TeV over
  20 um). It is absent in open space. So every step, after the deposit, the y-z mean of Jx, Jy, Jz is removed in every
  x slice: a neutralizing background per slice that co-moves with the slice-mean current. Slice means of rho and Jx obey
  the continuity equation by themselves (the transverse divergence has zero mean in a periodic box), so the background
  conserves its charge and the Gauss law including it stays exact; the Gauss residual of the beam charge alone is its
  slice mean. The self_field init leaves Ex0 out. The background field at the beam is that of a uniform charge
  -Q / (L_y L_z) per slice: relative to the beam's own focusing field ~ 2 pi sigma_y sigma_z / (L_y L_z).
- Beams along -x: the self_field init sets Ex0 = 0 ahead of the beam (the left edge) (before: the right edge, as for
  +x beams); E_perp and B = beta x E are unchanged (beta < 0).
- Split fields (`numerics.beam_split = true`), by species (Alexander, 2026-11-27: pairs must feel both beams): set 0 holds the
  field of the beams moving along +x (the self_field species with u0_x >= 0; a beam from a file: the mean u_x of the file, so
  the set is fixed when the species is loaded), set 1 of those moving along -x, set 2 (only if
  there are such species) of the other charged species (pairs). A beam particle gathers the other beam set plus set 2 and
  deposits into its own; a particle of set 2 gathers the sum of all sets and deposits into set 2; photons (neutral) gather
  by direction (u_x >= 0: set 1 + set 2, else set 0 + set 2), never the field of the beam they fly with. During the push the
  gather fields are made by adding set 2 to sets 0 and 1 (and E, B of `fields` = the sum), removed after the deposit. All
  sets are stepped by the solver (linear: their sum is the field of the plain run); `fields` holds the sum for the
  diagnostics. Each set keeps its Gauss law (a particle never changes its set; pairs are made in set 2 as neutral pairs).
  Neglected: the force of a beam on its own particles, ~ (1/gamma^2 + theta^2) of its field (theta the angle to the beam
  axis; 1e-6 for theta = 1 mrad). The reason: at gamma = 1e7 and h_x / h_perp = 3700 the iRIP self-field of a beam is not its
  discrete steady state; the parts that do not co-move with the beam enter chi ~ gamma |E + v x B| amplified by gamma (a
  lone 5 TeV beam: <chi> 3 -> 10, 6 % of its energy radiated in 40 um). With the split a beam never sees its own set. Pairs
  co-moving with a beam do see its numerical field errors, weighted by their smaller gamma. (A first version split by
  direction, so a pair moving with eb was blind to eb's field.) Restrictions: Cart3D lab frame, explicit
  mover, global deposit; no pml, side tube, media, window, metal, lasers, ionization, checkpoints; current filter
  binomial only (below).
- The near-Nyquist wake of iRIP and the binomial x filter (`numerics.filter_passes = 2`, `filter_axes = x`). iRIP's
  dispersion is tan^2(omega dt/2) = tan^2(k_x h_x/2) + kappa^2 with kappa^2 = D^2 lambda/4 (D = c dt, lambda the
  transverse eigenvalue); here c dt / h_perp ~ 3700, kappa ~ 185. A luminal source at k_x h_x = pi - eps is out of
  resonance with the free mode only by ~ kappa^2 eps^3 / 16: the Nyquist content of the macro-particle charge (shape 2
  passes ~ 0.26 of it) drives a zigzag wake along x that moves with the beam and reaches far outside it, as large as
  the beam's own field. The counter-moving beam covers two cells per step and sees it with an almost constant phase: a
  coherent force, amplified by gamma in chi. The binomial filter along x has zero response at k_x h_x = pi; with two
  passes the driven response near Nyquist ~ eps^4 / (kappa^2 eps^3) stays bounded. With beam_split the filter acts on
  each set's current, and the self-field init solves the filtered charge. Effect at 10 TeV (half resolution): <chi>
  of a beam before the collision 12.6 -> 0.0027, dE per particle 2192 GeV instead of 2445 GeV; 4 passes give the same.
- Transverse box: the boundaries are periodic, GUINEA-PIG's are open. For flat beams the images of the sheet field
  along the narrow axis matter until the box is several sigma of the wide axis tall (10 TeV with the filter: dE 2192 /
  1844 / 1706 GeV for +-30 / 60 / 120 sigma_y); the horizontal box +-9 sigma_x is enough (x2: 1881 vs 1844).
- Open transverse boundaries (`numerics.free_space`, decision 127, src/free_space.*): per field set and x slice the field
  of the set's charge in free space minus its field in the periodic box,
  E_c = -grad (G_free - G_per) * rho, B_c = beta x E_c, with the lattice Green functions of the 5-point operator
  -L = -(delta_y^2 / h_y^2 + delta_z^2 / h_z^2) for a unit line charge (source 1 / (h_y h_z) at one node):
  G_free(m, n) = (1/2pi) int dtheta e^{i m theta} C r^|n|, r + 1/r = 2 + 4 sin^2(theta/2) h_z^2 / h_y^2,
  C = (h_z / h_y) r / (1 - r^2) (the exact solution along z per Fourier mode along y; midpoint rule on M >= 32 n_y points with
  the divergent constant subtracted), G_per = the DFT of 1 / lambda without the mode 0 (slice_neutral). The near field
  cancels exactly, E_c is harmonic in the box. The convolution: zero padding to 2 n_y x 2 n_z, the DFT lines of xlines.hpp.
  The charge of a set: beta jx^{n+1/2} (filtered, with its slice mean) half a cell behind (beta = 1) or ahead (beta = -1),
  i.e. rho^{n+1}; at the start the deposited charge. Added to the set's E, B before the push (gathered by the other
  direction only) and removed before the field step: the grid fields stay those of the periodic box. The set of the pairs
  (set 2) gets no correction (its charges are not luminal): its field keeps the periodic images.
  The box must still hold the beams: the particles stay periodic. With a strong hourglass the beam widens away from the
  focus, so the box is sized by the widest beam, not by sigma* (a flat-beam case with beta_y = 1 mm over c t = +-4.4 mm, sigma_y up to
  4.5 sigma_y*: +-10 / +-20 sigma_y* boxes give dE/E 2.81 / 2.93 % against 2.99 %, beam particles wrapping across the
  narrow plane). 10 TeV (no hourglass to speak of): +-30 and +-120 sigma_y give dE 1671 / 1679 GeV.

## Deck interface
```
numerics   { solver = irip, slice_neutral = true, beam_split = true, filter_passes = 2, filter_axes = x, free_space = true }
luminosity { species1 = eb, species2 = pb, cells_x = 1, cells_y = 1, cells_z = 1, e0_gev = 0, bins = 210 }
```
Output: `lumi_<name>.txt` (name `lumi` for a block without a name): `step t[fs] dL L L(>0.99E0) L(>0.8E0) pairs_step`,
L in m^-2 per bunch crossing; `lumi_spectrum_<name>.txt` at the end: E_cm/E0, dL [m^-2] per bin.
Not continued across a restart (the sums start again).

## Tests (tests/test_lumi.cpp)
- L1: two particles of one beam against three of the other in one bin and one in another: the pair sum, flux factor,
  E_cm > 0.99 E0 and the histogram against a direct computation to 1e-12.
- L2: two rigid Gaussian bunches (2e5 macro-particles each) moved ballistically: L = N1 N2 / (4 pi sigma_y sigma_z) to 2 %.
- L3: a beam along -x (u = -50, iRIP) with self_field: no Ex ahead of it at the init; with slice_neutral the near field
  is steady, the slice-mean Ex stays at round-off and the Gauss residual minus its slice mean is at round-off; without
  slice_neutral the slice-mean Ex (the sheet field) is there.
- L6: beam_split: two rigid crossing beams, the sum of the two sets = the field of the plain run to round-off
  (linearity); a lone beam with the split keeps its momenta exactly, without it its own field changes them; slow probes
  (gamma 10, 0.1 rad, set 2) next to a lone beam get the same kick as in the plain run (L6c). L6d: the crossing beams written to
  openPMD files and read back (no u0 in the deck) end with the momenta of the deck run (HDF5 builds).
- L7: the near-Nyquist wake: a lone ballistic beam (u = 1e4, beam_split, slice_neutral) whose density carries a
  Nyquist modulation along x; the field farther than 4 sigma_x from its centre along x is < 1e-3 of the peak with filter_passes = 2
  (4.3e-4) and more than 10 times larger without the filter (1.0).
- free_space F1 (tests/test_free_space.cpp): G_free far from the source (h_y / h_z = 40) = 1 / (2 pi r) along y, z and a
  diagonal to 2.6e-4. F2: a flat Gaussian slice (40:1, cells sigma / 8) in +-30 and +-60 sigma_z boxes: periodic field
  (independent DFT) + correction = the Bassetti-Erskine integral to 1.1e-4, the boxes equal to 1e-11; the periodic field alone
  +94 % at sigma_y. F3: probes (u = -1e4) crossing a rigid flat beam (10:1) in a run: kick = q Q E_BE to 1.3 % in +-10 and
  +-20 sigma_z boxes (equal to 2e-9); without free_space +55 %.

## References
- D. Schulte, GUINEA-PIG, PhD thesis, TESLA-97-08 (1997): luminosity from macro-particle pairs per cell.
- D. He, A. Formenti, S. Gessner, M. Peskin, arXiv:2511.20912 (2025): 10 TeV parameters, L_20.
