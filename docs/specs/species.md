# Particle species: any charge and mass, named particles, unstable particles and their decay products (decisions 135, 136)

Asked for by Alexander on 2026-12-06 ("we should add arbitrary charge-2-mass ratio in ALL codes. Add known lifetimes to
known particles (pions, muons) as well"), for muon and pion acceleration in plasma wakes. The same keys go into
GEM-PIC-RZ, QUARZ and GEM-PIC-3D.

## What VLPL had before

A `species` block always took any `charge` (units of e) and `mass` (units of m_e), and all movers use q / m of the species:
the explicit pushes (Boris, Higuera-Cary; CPU and GPU kernels), the implicit mover (O6) including its q^2 / m term, the RZ
push, the plasma-frequency checks, the beam diagnostics (MeV per unit of gamma = m 0.511) and the openPMD charge and mass
records. Only electrons and positrons were possible in the `bunch` block (`species = electron | positron`) and in beams
from openPMD files (`file`: anything else was rejected). Nothing decayed.

## Deck keys

    species <name> { species = muon-, density, ... }                   # a named particle: charge, mass, lifetime
    species <name> { particle.charge = 2, particle.mass = 4.001506 u, lifetime = 10 fs, ... }   # any particle (preferred names)
    species <name> { charge = 2, mass = 7294.29954, ... }              # the same, older VLPL names (charge in e, mass in m_e)
    species <name> { ..., lifetime = 10 ns }                           # proper lifetime; replaces the PDG value of a named particle
    species <name> { ..., decay = on | off }                           # default on when the particle has a lifetime
    species <name> { species = pion+- | muon+-, ..., decay_products = on | off | <species> }   # decision 136, default on
    species <name> { species = pion+-, ..., product_lifetime = 5 ns }  # lifetime of the created <name>_mu (tests)
    bunch <name> { species = pi+, charge = 10 pC, energy = 1 GeV, ... }       # any named particle; charge = TOTAL charge here
    bunch <name> { particle.mass = 12 u, particle.charge = 6, charge = 10 pC, ... }   # any particle in a bunch
    species <name> { file = beam.h5, species = muon+ (optional), ... }       # charge and mass from the file

Names of the VLPL family (muon_species.md, Alexander 2026-12-06: "suggest name: particle.charge and particle.mass"; the same
keys in GEM-PIC-RZ, QUARZ and GEM-PIC-3D):
- `species` = electron, positron, proton, antiproton, muon-, muon+, pion-, pion+; short forms mu-, mu+, pi-, pi+.
- `particle.mass` with a unit: m_e (default), m_mu, m_pi, m_p, u (1822.888486209 m_e), MeV/c^2, GeV/c^2, kg.
- `particle.charge`: the charge of ONE particle in e, any value except 0 (default 1 in a bunch; in a species block it is
  required with particle.mass unless `charge` is given). It is the preferred name. In a `species` block the older names
  `charge` (in e) and `mass` (in m_e) stay valid, so old decks run unchanged; both forms of one quantity given: an error
  unless equal. A `species` block `charge` with a unit (pC, nC) is the total charge (as `total_charge`). In a `bunch` block
  `charge` was and is the total charge of the bunch, which is why the per-particle keys carry the prefix `particle.`.
- `species` together with `particle.mass`, `particle.charge`, `charge` or `mass` is an error.

Named particles (src/particle_data.hpp; PDG 2024 masses, m_e c^2 = 0.51099895000 MeV):

| species | charge | m c^2 [MeV] | m / m_e | proper lifetime |
|---|---|---|---|---|
| electron, positron | -1, +1 | 0.51099895000 | 1 | stable |
| proton, antiproton | +1, -1 | 938.27208816 | 1836.15267343 | stable |
| muon-, muon+ | -1, +1 | 105.6583755 | 206.7682830 | 2.1969811e-6 s |
| pion-, pion+ | -1, +1 | 139.57039 | 273.1324399 | 2.6033e-8 s |

Rules: `species = <name>` excludes `charge`, `mass`, `particle.charge`, `particle.mass`, `element`, `charge_state`,
`ionization` and `plasma_state`; a named particle has its PDG lifetime unless `lifetime` is given (as in the family; before,
another value needed a general species); `decay = on` needs a lifetime.
In a `bunch` block `energy` is the kinetic energy of that particle, gamma = 1 + E / (m c^2), and `charge` (total) gives
N = Q / (|q| e) real particles. A beam file may hold any particle (its charge and mass records, SI); values within 1e-3 of a
named particle are replaced by the exact table values; a file without the records is electrons, or the particle named by
`species` (which must then match the records if they exist). A restart takes charge and mass of a file beam from the
checkpoint.

## Decay

Every step, in the stage Ionize (before the push), a macro-particle of a species with decay = true is removed with

    P = 1 - exp(-dt / (gamma tau)),     gamma = sqrt(1 + u^2)  (u = u^{n-1/2}),

tau the proper lifetime. The product over the steps is exp(-sum dt / gamma tau): exact for constant gamma at any dt; with
changing gamma it is the step sum of the proper time. dt / gamma is the proper time of the step, a Lorentz invariant, so the
boosted frame needs nothing extra (dt' / gamma' there). The random number of a particle is a counter-based hash
(splitmix64, as ionization and QED) of (numerics.seed, step, species index, particle id); the id is a hash of the position
when the particle is first seen (the same on every rank). The decayed set therefore does not depend on the number of threads,
ranks or GPUs, nor on the particle order (tests S4 and tests/mpi.sh).

Accepted on 2026-12-06 (Alexander: "Yes, on by default"): decay is on by default for the named unstable particles; `decay =
false` switches it off.

Without products (decision 135; general species, and pions or muons with decay_products = off) a decayed macro-particle is removed with its charge: the current up to x^n was deposited, so the field
keeps the Gauss law of the charge that was there (as a charge at rest at the decay point; the same as `metal.particles =
absorb`). The Gauss residual of diag.txt then contains the charge of the decayed particles. In wakefield runs this is small:
a pion at gamma = 1000 over 1 m decays with probability L / (gamma c tau) = 1.3e-4, a muon with 1.5e-6.
This treatment of the charge: Alexander, accepted on 2026-12-21 ("accept all 4 choices").

## Decay products: pi -> mu nu and mu -> e nu nu (decision 136)

Asked for by Alexander on 2026-12-06: "yes, add the correct pions decay with products. take care the simulation stays
numerically efficient and we don't breed too many macroparticles", and for the muons "yes, add the muon product too".

Common rules:
- No breeding: a decayed macro-particle becomes one product macro-particle of the same weight at the same position, appended
  to the product species (a scan over the decay flags, then one kernel; the parent is removed as in decision 135). The
  macro-particle count never grows. The product keeps the parent's id; a product that decays itself (the muon) draws from the
  stream of its own species, from the next step on (no pi -> mu -> e within one step).
- The neutrinos are not followed. The product's u in the simulation frame is the pure boost of its rest-frame u* with the
  parent's u^{n-1/2}: u = u* + (u_p . u* / (gamma_p + 1) + gamma*) u_p (u_p in units of the parent's m c, u in units of the
  product's).
- Gauss law: the product has the charge q w of the parent at the same x^n; its first push deposits the charge-conserving
  current from there, so div E - rho is unchanged (tests S7, S9: round-off, against a removal run).
- Keys, in the parent's block: `decay_products = on | off | <species>`.
  - `on` (the default): the products go to the species `<name>_mu` (muons of the pion species `<name>`) or `<name>_e`
    (electrons / positrons of the muon species `<name>`), the names of the daughter bunches of GEM-PIC-RZ. If the deck has no
    species of that name, it is created empty (density 0, mobile, the PDG lifetime; `product_lifetime` of the pion block
    replaces the muon's) and appended after the species of the deck: first the muon species of all pions in deck order, then
    the electron species of all muons, so a pion species `pi` gives `pi_mu` and `pi_mu_e`. A deck species of that name is used
    if it has the product's charge and mass (that is the way to give the created muons spin or other settings).
  - `<species>`: a species of the deck with the product's charge and mass, e.g. a muon species with `spin` for polarized
    muons, or the plasma electrons (charge -1, mass 1). Wrong charge or mass, or no such species: an error.
  - `off`: removal (decision 135).
  Only pions and muons take decay_products (given for another species: an error); with decay = off it does nothing.
- Accepted on 2026-12-06: the products of the pion and the muon decays as above (Alexander's requests), and
  `decay_products = on` as the default for the whole VLPL family (Alexander: "decay_products = on as the default for the whole
  VLPL family"); a working choice, `decay_products = off` switches it off. The creation rule `<name>_mu`, `<name>_e` is
  Claude's choice after GEM-PIC-RZ (muon_species.md), reported to him.
- Boosted frame: the kinematics is covariant (the parent's u in the simulation frame); not tested separately.
- GPU: the flags, the scan (cub) and the conversion kernel run on the device like the removal; CUDA compile for sm_90, sm_120.

Pions, pi+- -> mu+- nu_mu (branching taken as 100 %; PDG 99.988 %, the rest e nu and radiative modes):
- In the pion rest frame the muon has p* = (m_pi^2 - m_mu^2) / (2 m_pi) = 29.792 MeV/c (u* = 0.28197, gamma* = 1.03899), in an
  isotropic direction (cos theta* and phi* from two counter-based hashes of the pion id).
- Spin: if the muon species carries spin (`spin = ...`, attributes s0 s1 s2), the muon is fully polarized along -q p*/|p*| in
  the pion rest frame (helicity -1 for mu+, +1 for mu-: the nu_mu is left-handed, the pion has spin 0). VLPL keeps the
  rest-frame spin reached by the pure boost from the simulation frame, so the spin 4-vector (u*.s*, s* + (u*.s*) u* /
  (gamma* + 1)) is boosted with the pion and s = a - a^0 u / (gamma + 1) (Wigner rotation included; |s| = 1). Cost: ~30 flops
  per decay, nothing per step; T-BMT then runs for the muon species as for any species with spin (push / move split,
  decision 15). Named muons with spin precess with a_mu = 1.16592059e-3 (Muon g-2 world average 2023) unless `spin_anomaly`
  is given. Without `spin` on the muon species nothing is stored.

Muons, mu+- -> e+- nu nu (branching 100 %):
- Electron energy in the muon rest frame: the Michel spectrum dN/dx = 2 x^2 (3 - 2x) (rho = delta = 3/4, eta = 0), x =
  E / E_max, E_max = (m_mu^2 + m_e^2) / (2 m_mu) = 52.83 MeV; m_e is neglected in the shape and kept in |p| = sqrt(E^2 - m_e^2)
  (E clamped to >= m_e, which matters only for x < 0.01, probability 3e-6). x from the inverse of F(x) = 2 x^3 - x^4 (Newton
  with a bisection guard). <E> = (7/10) E_max = 36.98 MeV.
- Direction: isotropic for a muon without spin. For a muon species with spin, polarization P = |s| along s (the rest-frame
  spin): dN ~ x^2 [(3 - 2x) + P cos(theta) (2x - 1)] for mu+ and with - for mu- (theta to s). Sign: in mu+ decay the
  positrons go preferentially along the muon spin (Garwin, Lederman, Weinrich, Phys. Rev. 105, 1415 (1957); the basis of
  muSR), mu- the opposite; the same as the PDG review "Muon decay parameters" with rho = delta = 3/4, xi = 1. cos(theta) from
  the inverse of the linear distribution 1 + A c, A = +-P (2x - 1) / (3 - 2x). Cost: ~60 flops per decay (the spin is read
  only at the decay). The electron's own spin is not set (its species' initial value).
- The electron / positron joins the product species (often a dedicated `species = positron` block; then its energy spectrum
  stays separate from the plasma).

Output: dir/decay.txt at the diagnostic cadence: step, t, and per decaying species the macro-particles and the weight
decayed since the start of this run (removed or converted), and the weight left; the header names the conversions. The run
summary prints charge, mass, lifetime, the decay switch and the product species.

## Tests (tests/test_species.cpp, decisions 135, 136)

- S1: the table against PDG / CODATA; the deck (charge, mass, proper lifetime in code units, decay on by default, decay =
  false); 12 rejected combinations, also of decay_products, particle.charge != charge and product_lifetime; the family names
  (particle.charge, particle.mass in u and MeV/c^2, mu+ / pi-, lifetime of a named particle, a general bunch) and
  decay_products = on: the created p_mu, q_mu, mu_e, p_mu_e, q_mu_e in that order after the deck species, product_lifetime,
  `decay_products = mu` names a deck species.
- S2: orbits of a muon and of a particle with q = 2, m = 7294.3 in uniform parallel E and B against the closed form (u_par
  linear in t, |u_perp| kept, phase -(B / E) [asinh(u_par / a)]); Cart3D and RZ, Boris, Higuera-Cary and the implicit mover;
  Boris also against its step sum 2 atan(q B dt / (2 m gamma_n)).
- S3: surviving fraction of monoenergetic species (at rest and at gamma = sqrt 10, tau = 30 fs) against exp(-t / (gamma tau)),
  binomial error.
- S4: decay_species with 1 and all threads and in reversed particle order: the same survivors.
- S5: `bunch species = muon+`: q, m, total charge, gamma = 1 + E / (m c^2), decay on.
- S6: pi -> mu nu, 400000 pions at gamma = 10 and 20000 at rest: one muon per pion (same positions and weights), the invariant
  (p_pi - p_mu)^2 = 0, the flat lab spectrum between gamma_pi (gamma* -+ beta u*) (chi^2 in 20 bins), the largest lab angle
  sin theta_max = u* / u_pi, and the spin: boosted back to the pion frame by an explicit Lorentz matrix, hel (u*, gamma* n*).
- S7: pion beam (gamma = 2) in a periodic box: N_mu(z) against N0 (1 - exp(-z / (gamma beta c tau))), N_pi + N_mu = N0, the
  Gauss drift with products (`decay_products = mu`, round-off) against removal (`decay_products = off`) and no decay.
- S8: mu -> e nu nu, 400000 muons each: the Michel spectrum (chi^2 in 20 bins), <E> = 7/20 m_mu, isotropy without spin;
  with spin +z the asymmetry <cos theta> = +1/9 (mu+), -1/9 (mu-) and per x bin; a mu- beam at gamma = 10: the lab spectrum
  against the boosted Michel distribution (quadrature), <E_lab> = gamma <E*>, E* recovered from the lab 4-momenta in
  [m_e, E_max].
- S9: the chain pi+ -> mu+ -> e+ in a simulation (pions at rest, lambda0 = 10 m) into the created species pi_mu, pi_mu_e
  (decay_products = on, the default): the populations against the Bateman
  solution, N_pi + N_mu + N_e = N0, the net charge and the Gauss law kept.
- tests/mpi.sh: examples/unstable_particles.deck (Cart3D), an RZ deck, and the chain pi -> mu -> e (Cart3D into the created
  species, RZ into named species) on 1 and
  NP ranks: diag.txt to round-off, decay.txt the same decayed macro-particles.

## Where VLPL differs from the family reference (muon_species.md of GEM-PIC-RZ), and why

Rule (Alexander, 2026-12-06): the same names and conventions in the whole VLPL family unless the geometry or the model
reduction requires others. Same in VLPL: the keys `species` (with the short forms), `particle.mass` (same units),
`particle.charge`, `lifetime`, `decay`, `decay_products = on | off` (default on), `product_lifetime`, the names `<name>_mu`,
`<name>_e`, `<name>_mu_e` and their order, the decay kinematics and numbers, the openPMD records `mass`, `charge`, `weighting`.
Differences:
- Plasma `species` blocks, not only bunches: in VLPL a pion or muon population is a species (a lattice load, a file beam or a
  `bunch`); the products go into species. Hence also `decay_products = <species>`: a product can join an existing species
  (muons with spin, the plasma electrons). An extension, not a conflict.
- `charge` in a `species` block is the charge of one particle (older VLPL name, kept for old decks); in a `bunch` block it is
  the total charge as in the family. `particle.charge` is preferred in both.
- Decay scheme: VLPL removes or converts whole macro-particles with probability 1 - exp(-dt / (gamma tau)) per step, drawn
  from a counter-based hash of (seed, step, species, particle id) (decision 135, accepted 2026-12-06); GEM-PIC-RZ draws a
  proper decay time per macro-particle at loading and counts it down. Both follow the exponential law and are independent of
  threads, ranks and backends. With `decay_products = off` VLPL removes the macro-particle (its charge stays in the field as at
  rest), GEM-PIC-RZ lowers the weight deterministically. Not forced by geometry: a numerical choice of each code (open for
  Alexander, see the report of 2026-12-06).
- Muon polarization: VLPL gives the muon of a pion decay its helicity (if the muon species has spin) and the Michel
  asymmetry for muons with spin (asked for by Alexander); the reference has no polarization yet.
- Slow and backward decay electrons: VLPL is a full PIC code and keeps them (no vz_min). GEM-PIC-RZ has to return them to
  streaming (moving window at c); a quasi-static code drops them.
- Time, not z, is the independent variable: decay per time step, outputs at t = const.
- Outputs: VLPL has no bunches.txt; the species appear in diag.txt (energies with each species' mass), the counts of the
  decays in dir/decay.txt, and the run summary prints charge, mass, lifetime, decay and products of every species.
