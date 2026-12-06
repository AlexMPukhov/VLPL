// Steady self-field of a charge density moving along x with velocity beta (docs/specs/beam_self_field.md):
// the discrete RIP-CC form of (dxx / gamma^2 + dyy + dzz) phi = -rho, Ex = -dx phi / gamma^2,
// E_perp = -grad_perp phi, B = beta x E, so that the Gauss law holds to round-off. beta = 0 is the
// electrostatic (Poisson) initialisation. Open x: DFT in y, z (periodic), tridiagonal solve along x with
// phi = 0 just beyond both x edges. Periodic x (RIP-CC, iRIP, Yee; decision 98): 3D DFT, Yee's own Gauss law for
// solver = yee. Host code for the setup; every rank solves the global problem.
#pragma once
#include "comm.hpp"
#include "fields.hpp"

// Adds the fields of rho (owned cells, guards reduced) to f; refreshes the guards of E and B. steady (RIP-CC, beta > 0;
// decision 99): the exact discrete steady state of the RIP-CC step for the rigid beam instead of the Gauss-law field.
// slice_neutral (decision 126): the k_perp = 0 sheet field Ex0 is left out (the slice-neutral box of
// remove_slice_mean_current). A beam along -x (beta < 0) gets Ex0 = 0 ahead of it, at the left edge.
void add_beam_field(Fields& f, const Field& rho, double beta, const Domain& d, Comm& comm, bool steady = false,
                    bool slice_neutral = false, bool local = false);
// local (numerics.beam_init = local, decision 126): the per-mode clamp of RIP-CC (the slice-local field where the continuum
// pancake is thinner than h_x / 2) also with iRIP. Needed at gamma h_x sqrt(K) >> 2 (gamma 1e7, h_z = c dt / 3700): the
// unclamped solve then fills the whole box along x (the zigzag modes; 50 % of the peak field at the box edges), and the
// non-co-moving tails gave a lone 5 TeV beam chi ~ 10 in its own field.

// A fully periodic box with a self_field beam carries a net charge and current; its k = 0 part has no field in the
// init (no neutralizing background is possible otherwise). Each step the mean of Jx, Jy, Jz is removed: a uniform
// background that co-moves with the mean current (div J unchanged, so the Gauss law stays exact). Without it the
// uniform Ex grows as -<Jx> t and decelerates the beam (decision 98).
void remove_mean_current(Fields& f, const Domain& d, Comm& comm);

// Open x, periodic y and z (numerics.slice_neutral, decision 126): the y-z mean of Jx, Jy, Jz is removed in every x slice,
// a neutralizing background per slice that co-moves with the slice-mean current. The slice means of rho and Jx obey the
// continuity equation by themselves (the transverse divergence has zero mean), so the background conserves its charge and
// the Gauss law including it stays exact; the k_perp = 0 field Ex0 = int rho_bar dx (the field of a charged sheet as wide as
// the box: 3e15 V/m for 5e9 electrons in (166 nm)^2) is never built up. A colliding-beam IP in a periodic transverse box.
void remove_slice_mean_current(Fields& f, const Domain& d, Comm& comm);
