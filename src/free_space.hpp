// numerics.free_space (decision 127, docs/specs/luminosity.md): open transverse boundaries for the fields that the beams of a
// collision feel, with the periodic iRIP box kept. Per field set of numerics.beam_split (the field of the +x movers, the
// field of the -x movers) and per x slice, the 2D field of the set's charge in free space minus the field of the same
// charge in the periodic box (the iRIP field with slice_neutral: the 5-point Poisson problem without its slice mean),
//   E_c = -grad (G_free - G_per) * rho,   B_c = beta x E_c   (beta = +-1 the direction of the set),
// is added to the set's E, B for the gather of the other direction's particles only and removed before the field step:
// the grid fields, their Gauss law and energy stay those of the periodic box. G_free and G_per are the lattice Green
// functions of the same 5-point operator, so the near field cancels exactly and E_c is the field of the periodic images
// and of the uniform background (harmonic in the box). The charge of a set is its luminal charge rho = beta jx, moved by
// half a cell to the time of the fields (jx^{n+1/2} at x_i -+ h/2 for rho^{n+1} at x_i); at the start the deposited
// charge. The convolution: zero padding to 2 ny x 2 nz (Hockney), the DFT lines of src/xlines.hpp.
#pragma once
#include <vector>
#include "grid.hpp"
#include "ysplit.hpp"

class Comm;
class Fields;

class FreeSpace {
public:
    // comm: needed with ranks along y or z (collective): the planes of a slab are shared out whole among its ranks (src/ysplit.hpp)
    explicit FreeSpace(const Domain& d, Comm* comm = nullptr);
    // the charge of set s (0: beta = +1, 1: beta = -1) for the next gather from its current jx^{n+1/2} (guards summed)
    void from_current(int s, const Field& jx, const Domain& d, Comm& comm);
    // add the deposited charge rho (at x half nodes, guards summed) of a species of set s (the start)
    void add_charge(int s, const Field& rho, const Domain& d, Comm& comm);
    // E_c of set s from its charge (guards exchanged)
    void solve(int s, const Domain& d, Comm& comm);
    // f.E += sign E_c, f.B += sign beta x E_c (whole arrays, guards included)
    void apply(Fields& f, int s, double sign) const;
    bool solved[2] = {false, false};
    // the kernel (tests): K(m, n) = G_free - G_per of a unit line charge, m in [-ny, ny], n in [-nz, nz],
    // index (n + nz) (2 ny + 1) + m + ny, up to a constant
    static std::vector<double> kernel(int ny, int nz, double hy, double hz);
    static std::vector<double> green_free(int ny, int nz, double hy, double hz);   // the same layout, G_free alone
    static std::vector<double> green_periodic(int ny, int nz, double hy, double hz);   // the same layout, G_per alone
private:
    int nx_, ny_, nz_, my_, mz_;             // nx_: the x planes this rank solves; ny_, nz_: of the whole box
    xlines::YSplit ys_;
    std::vector<xlines::Box> pl_;            // whole planes per rank (ranks along y or z)
    Buf<double> own_, pln_;                  // the rank's cells, its planes (complex)
    Buf<double> kern_, w_, t_, twy_, twz_;
    Field rho_[2], ec_[2][2], tmp_;
};
