// The split spectrum of the iRIP solve (decision 144; docs/specs/implicit_rip.md "MPI along y and z"): with ranks along y or z
// the transforms need whole y and z lines. Among the P = dims[1] dims[2] ranks of one x slab a complex array over (i local,
// j global, k global) is moved between layouts by all-to-alls:
//   Y: the fields' own split (the rank's y and z blocks, i whole);
//   Z: whole z lines; the z transform runs here. Equal to Y without ranks along z; else the rank's y block is cut into dims[2]
//      parts (i whole), or, if it has fewer than dims[2] cells, i is; with N_z < P equal to L;
//   L: whole y lines; the y transform runs here. Split over blocks of k (qz) when N_z >= P, else over blocks of i;
//   S: the modes of the x solve, i whole: equal to L when L is split over k; else blocks of qy (all qz), or with N_y < P
//      dims[1] x dims[2] blocks of qy and qz.
// So two moves each way with ranks along z (one or two without). In each layout a rank holds a box, stored as
// ((k - k0) * nj + (j - j0)) * ni + (i - i0), complex interleaved; a box may be empty. Y is the array of the single-rank solve,
// S the lines of solve_lines (mode m = (qy - qy0) + nqy (qz - qz0), its x line at 2 m ni). The ranks along x of one row hold
// the same modes, as the partition method needs.
#pragma once
#include <vector>
#include "comm.hpp"
#include "grid.hpp"
#include "portable.hpp"

namespace xlines {

struct Box {
    int i0 = 0, i1 = 0, j0 = 0, j1 = 0, k0 = 0, k1 = 0;
    long size() const { return long(i1 - i0) * (j1 - j0) * (k1 - k0); }
};

struct YSplit {
    bool on = false;                 // P > 1
    bool zs = false;                 // Z != Y (ranks along z)
    bool zl = false;                 // L != Z
    bool two = false;                // S != L (N_z < P: 2D, or few z cells)
    int P = 1, p = 0;                // the ranks of the x slab, this rank: coords[1] dims[2] + coords[2]
    std::vector<Box> Y, Z, L, S;     // per rank of the slab
    long cap = 0;                    // the largest layout of this rank (complex values)
    // the modes of this rank (all modes without the split): qy in [qy0, qy0 + nqy), qz in [qz0, qz0 + nqz)
    int nqy = 1, qy0 = 0, nqz = 1, qz0 = 0;
    long nm() const { return long(nqy) * nqz; }
    void setup(const Domain& d, Comm& comm);
    // whole y, z planes: the x cells of the slab in P blocks (free_space.cpp)
    std::vector<Box> planes(const Domain& d) const;
    // in: the layout A of this rank, out: the layout B (2 cap doubles each, distinct)
    void move(Comm& comm, const std::vector<Box>& A, const double* in, const std::vector<Box>& B, double* out);
private:
    Buf<double> sb_, rb_;
    std::vector<double> hs_, hr_;    // host staging (GPU build)
    std::vector<int> sc_, sd_, rc_, rd_;
};

// The mode m of a rank's S layout as the global mode qy + N_y qz of the coefficients (xlines::LineCoef).
template <class Coef> struct ModeMap {
    Coef c;
    int nqy, qy0, qz0, Ny;
    HD auto operator()(long m) const { return c(long(qy0 + int(m % nqy)) + long(Ny) * (qz0 + m / nqy)); }
};

}  // namespace xlines
