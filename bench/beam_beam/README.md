# Beam-beam IP of a 10 TeV e+e- collider: VLPL vs GUINEA-PIG

Parameters: D. He, A. Formenti, S. Gessner, M. Peskin, arXiv:2511.20912 (2025), Table 1, flat beams at E_cm = 10 TeV;
their GUINEA-PIG inputs: Zenodo 10.5281/zenodo.17716686.

| | |
|---|---|
| E_beam | 5 TeV (gamma 9.7848e6), e- on e+ |
| N per bunch | 5e9 |
| eps_nx / eps_ny | 0.66 / 0.02 um |
| beta_x* / beta_y* | 5 / 0.1 mm |
| sigma_x / sigma_y / sigma_z | 18.365 nm / 0.4521 nm / 5 um (Gaussian) |
| D_x / D_y | 0.042 / 1.69 |
| Upsilon_av | 472 |

## Files
- `gen_beams.py`: the common initial particles (Gaussian at the waist, no energy spread): `electron.ini`, `positron.ini`
  for GUINEA-PIG (`load_beam = 3`) and `beam_e.h5`, `beam_p.h5` (openPMD) for VLPL, drifted back to the start of the run.
- `ip10_flat.deck`: VLPL (iRIP, `numerics.slice_neutral`, the `luminosity` block, QED with Breit-Wheeler pairs).
- Results and the comparison table: below (filled in by the runs).
