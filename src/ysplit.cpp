// The all-to-all moves of the split iRIP spectrum (src/ysplit.hpp, decision 144).
#include "ysplit.hpp"
#include <algorithm>
#include <stdexcept>
#include "prof.hpp"

namespace xlines {

namespace {
int blk(int n, int P, int r) { return int(long(n) * r / P); }   // block r of n items over P parts
Box meet(const Box& a, const Box& b) {
    Box c{std::max(a.i0, b.i0), std::min(a.i1, b.i1), std::max(a.j0, b.j0), std::min(a.j1, b.j1),
          std::max(a.k0, b.k0), std::min(a.k1, b.k1)};
    if (c.i1 <= c.i0 || c.j1 <= c.j0 || c.k1 <= c.k0) c = Box{};
    return c;
}
}  // namespace

void YSplit::setup(const Domain& d, Comm& comm) {
    const int Py = comm.dims[1], Pz = comm.dims[2];
    P = Py * Pz; p = comm.coords[1] * Pz + comm.coords[2];
    on = P > 1;
    const int nx = d.n[0], Ny = d.N[1], Nz = d.N[2];
    if (!on) {
        Y = Z = L = S = {Box{0, nx, 0, Ny, 0, Nz}};
        nqy = Ny; qy0 = 0; nqz = Nz; qz0 = 0;
        cap = Y[0].size();
        return;
    }
    // the y and z blocks of the slab (Comm::decompose: its ranks have the same nx)
    std::vector<int> b(size_t(4 * P));
    const int mine[4] = {d.off[1], d.n[1], d.off[2], d.n[2]};
    comm.allgather_yz(mine, 4, b.data());
    two = Nz < P;
    zs = Pz > 1;
    zl = !(zs && two);
    const bool cut_y = Ny / Py >= Pz;                 // the same on every rank: from the smallest y block
    Y.resize(size_t(P)); Z.resize(size_t(P)); L.resize(size_t(P)); S.resize(size_t(P));
    for (int r = 0; r < P; ++r) {
        const int py = r / Pz, pz = r % Pz, y0 = b[size_t(4 * r)], ny = b[size_t(4 * r + 1)];
        const int z0 = b[size_t(4 * r + 2)], nz = b[size_t(4 * r + 3)];
        Y[size_t(r)] = Box{0, nx, y0, y0 + ny, z0, z0 + nz};
        if (!two) L[size_t(r)] = S[size_t(r)] = Box{0, nx, 0, Ny, blk(Nz, P, r), blk(Nz, P, r + 1)};
        else {
            L[size_t(r)] = Box{blk(nx, P, r), blk(nx, P, r + 1), 0, Ny, 0, Nz};
            S[size_t(r)] = Ny >= P ? Box{0, nx, blk(Ny, P, r), blk(Ny, P, r + 1), 0, Nz}
                                   : Box{0, nx, blk(Ny, Py, py), blk(Ny, Py, py + 1), blk(Nz, Pz, pz), blk(Nz, Pz, pz + 1)};
        }
        if (!zs) Z[size_t(r)] = Y[size_t(r)];
        else if (two) Z[size_t(r)] = L[size_t(r)];
        else if (cut_y) Z[size_t(r)] = Box{0, nx, y0 + blk(ny, Pz, pz), y0 + blk(ny, Pz, pz + 1), 0, Nz};
        else Z[size_t(r)] = Box{blk(nx, Pz, pz), blk(nx, Pz, pz + 1), y0, y0 + ny, 0, Nz};
    }
    const Box& s = S[size_t(p)];
    nqy = s.j1 - s.j0; qy0 = s.j0; nqz = s.k1 - s.k0; qz0 = s.k0;
    cap = std::max(std::max(Y[size_t(p)].size(), Z[size_t(p)].size()), std::max(L[size_t(p)].size(), S[size_t(p)].size()));
    sc_.assign(size_t(P), 0); sd_.assign(size_t(P), 0); rc_.assign(size_t(P), 0); rd_.assign(size_t(P), 0);
}

std::vector<Box> YSplit::planes(const Domain& d) const {
    std::vector<Box> v;
    for (int r = 0; r < P; ++r) v.push_back(Box{blk(d.n[0], P, r), blk(d.n[0], P, r + 1), 0, d.N[1], 0, d.N[2]});
    return v;
}

void YSplit::move(Comm& comm, const std::vector<Box>& A, const double* in, const std::vector<Box>& B, double* out) {
    PROF_SCOPE("lines.transpose");
    const Box a = A[size_t(p)], b = B[size_t(p)];
    long ns = 0, nr = 0;
    for (int r = 0; r < P; ++r) {
        const long cs = 2 * meet(a, B[size_t(r)]).size(), cr = 2 * meet(A[size_t(r)], b).size();
        if (ns + cs > 2147483647L || nr + cr > 2147483647L) throw std::runtime_error("iRIP transpose: more than 2^31 doubles per rank");
        sc_[size_t(r)] = int(cs); sd_[size_t(r)] = int(ns); ns += cs;
        rc_[size_t(r)] = int(cr); rd_[size_t(r)] = int(nr); nr += cr;
    }
    if (sb_.size() < size_t(ns)) sb_.resize(size_t(ns));
    if (rb_.size() < size_t(nr)) rb_.resize(size_t(nr));
    double* sb = sb_.data();
    // pack: the part of this rank's A box that rank r holds in B, in the order (k, j, i) of the intersection
    const int ani = a.i1 - a.i0, anj = a.j1 - a.j0;
    for (int r = 0; r < P; ++r) {
        const Box c = meet(a, B[size_t(r)]);
        const long n = c.size();
        if (!n) continue;
        const int ci = c.i1 - c.i0, cj = c.j1 - c.j0;
        const long o = sd_[size_t(r)];
        const Box aa = a, cc = c;
        par_for(n, [=] HD(long q) {
            const int i = cc.i0 + int(q % ci), j = cc.j0 + int((q / ci) % cj), k = cc.k0 + int(q / (long(ci) * cj));
            const long s = 2 * ((long(k - aa.k0) * anj + (j - aa.j0)) * ani + (i - aa.i0));
            sb[o + 2 * q] = in[s]; sb[o + 2 * q + 1] = in[s + 1];
        });
    }
#if RIP_GPU
    hs_.resize(size_t(ns)); hr_.resize(size_t(nr));
    sb_.to_host(hs_.data(), 0, size_t(ns));
    comm.alltoallv_yz(hs_.data(), sc_.data(), sd_.data(), hr_.data(), rc_.data(), rd_.data());
    rb_.from_host(hr_.data(), 0, size_t(nr));
#else
    comm.alltoallv_yz(sb_.data(), sc_.data(), sd_.data(), rb_.data(), rc_.data(), rd_.data());
#endif
    const double* rb = rb_.data();
    const int bni = b.i1 - b.i0, bnj = b.j1 - b.j0;
    for (int r = 0; r < P; ++r) {
        const Box c = meet(A[size_t(r)], b);
        const long n = c.size();
        if (!n) continue;
        const int ci = c.i1 - c.i0, cj = c.j1 - c.j0;
        const long o = rd_[size_t(r)];
        const Box bb = b, cc = c;
        par_for(n, [=] HD(long q) {
            const int i = cc.i0 + int(q % ci), j = cc.j0 + int((q / ci) % cj), k = cc.k0 + int(q / (long(ci) * cj));
            const long s = 2 * ((long(k - bb.k0) * bnj + (j - bb.j0)) * bni + (i - bb.i0));
            out[s] = rb[o + 2 * q]; out[s + 1] = rb[o + 2 * q + 1];
        });
    }
}

}  // namespace xlines

// ---------------------------------------------------------------- the transforms between owned cells and modes (xlines.hpp)
#include "xlines.hpp"

namespace xlines {

void to_modes(LineWork& W, const Domain& d, Comm& comm, const double* My, const double* Mz) {
    YSplit& Y = W.ys;
    const int nx = d.n[0], ny = d.n[1], nz = d.n[2];
    if (!Y.on) {
        PROF_SCOPE("lines.transform");
        transform_y(W.w.data(), W.t.data(), nx, ny, nz, My, W.twy.data(), -1);
        transform_z(W.w.data(), W.t.data(), nx, ny, nz, Mz, W.twz.data(), -1);
        return;
    }
    if (Y.zs) { Y.move(comm, Y.Y, W.w.data(), Y.Z, W.t.data()); W.w.swap(W.t); }
    const Box z = Y.Z[size_t(Y.p)], l = Y.L[size_t(Y.p)];
    { PROF_SCOPE("lines.transform"); transform_z(W.w.data(), W.t.data(), z.i1 - z.i0, z.j1 - z.j0, d.N[2], Mz, W.twz.data(), -1); }
    if (Y.zl) { Y.move(comm, Y.Z, W.w.data(), Y.L, W.t.data()); W.w.swap(W.t); }
    { PROF_SCOPE("lines.transform"); transform_y(W.w.data(), W.t.data(), l.i1 - l.i0, d.N[1], l.k1 - l.k0, My, W.twy.data(), -1); }
    if (Y.two) { Y.move(comm, Y.L, W.w.data(), Y.S, W.t.data()); W.w.swap(W.t); }
}

void from_modes(LineWork& W, const Domain& d, Comm& comm, const double* My, const double* Mz) {
    YSplit& Y = W.ys;
    const int nx = d.n[0], ny = d.n[1], nz = d.n[2];
    if (!Y.on) {
        PROF_SCOPE("lines.transform");
        transform_z(W.w.data(), W.t.data(), nx, ny, nz, Mz, W.twz.data(), +1);
        transform_y(W.w.data(), W.t.data(), nx, ny, nz, My, W.twy.data(), +1);
        return;
    }
    if (Y.two) { Y.move(comm, Y.S, W.w.data(), Y.L, W.t.data()); W.w.swap(W.t); }
    const Box z = Y.Z[size_t(Y.p)], l = Y.L[size_t(Y.p)];
    { PROF_SCOPE("lines.transform"); transform_y(W.w.data(), W.t.data(), l.i1 - l.i0, d.N[1], l.k1 - l.k0, My, W.twy.data(), +1); }
    if (Y.zl) { Y.move(comm, Y.L, W.w.data(), Y.Z, W.t.data()); W.w.swap(W.t); }
    { PROF_SCOPE("lines.transform"); transform_z(W.w.data(), W.t.data(), z.i1 - z.i0, z.j1 - z.j0, d.N[2], Mz, W.twz.data(), +1); }
    if (Y.zs) { Y.move(comm, Y.Z, W.w.data(), Y.Y, W.t.data()); W.w.swap(W.t); }
}

}  // namespace xlines
