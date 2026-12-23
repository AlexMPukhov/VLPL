// numerics.free_space (decision 127): see free_space.hpp.
#include "free_space.hpp"
#include <cmath>
#include <stdexcept>
#include "comm.hpp"
#include "fields.hpp"
#include "xlines.hpp"

namespace {
// in-place DFT of a host line of n complex values with stride s (complex units)
void host_line(std::vector<double>& a, long off, long s, int n, const std::vector<double>& tw, int sign) {
    std::vector<double> l(size_t(2 * n)), t(size_t(2 * n));
    for (int q = 0; q < n; ++q) { l[size_t(2 * q)] = a[size_t(2 * (off + q * s))]; l[size_t(2 * q + 1)] = a[size_t(2 * (off + q * s) + 1)]; }
    xlines::dft_line(l.data(), 1, n, tw.data(), sign, t.data(), 1);
    for (int q = 0; q < n; ++q) { a[size_t(2 * (off + q * s))] = l[size_t(2 * q)]; a[size_t(2 * (off + q * s) + 1)] = l[size_t(2 * q + 1)]; }
}
// 2D DFT of a host array (k * ny + j), complex interleaved
void host_dft2(std::vector<double>& a, int ny, int nz, int sign) {
    const auto ty = xlines::twiddles(ny), tz = xlines::twiddles(nz);
    for (int k = 0; k < nz; ++k) host_line(a, long(k) * ny, 1, ny, ty, sign);
    for (int j = 0; j < ny; ++j) host_line(a, j, ny, nz, tz, sign);
}
}  // namespace

// G_free(m, n) of the 5-point operator -L = -(delta_y^2 / hy^2 + delta_z^2 / hz^2) with the source 1 / (hy hz) at the origin
// (a unit line charge): along y the Fourier integral over theta, along z per theta the exact solution C r^|n| of the
// three-point problem, r + 1/r = 2 + s, s = 4 sin^2(theta/2) hz^2 / hy^2, C = (hz / hy) r / (1 - r^2). The divergent constant
// (1/2pi) int C dtheta is subtracted: G = (1/M) sum_l [cos(m theta_l) C_l (r_l^|n| - 1) + (cos(m theta_l) - 1) C_l], midpoint
// rule on M points (its periodicity in y is M cells: images at M hy, M >= 32 ny).
std::vector<double> FreeSpace::green_free(int ny, int nz, double hy, double hz) {
    int M = 8192;
    while (M < 32 * ny) M *= 2;
    std::vector<double> C(static_cast<size_t>(M)), Lg(static_cast<size_t>(M)), cs(static_cast<size_t>(ny + 1) * M);
    for (int l = 0; l < M; ++l) {
        const double th = 2 * M_PI * (l + 0.5) / M, sn = std::sin(0.5 * th);
        const double s = 4 * sn * sn * hz * hz / (hy * hy);
        const double q = 0.5 * s + std::sqrt(s + 0.25 * s * s), r = 1 / (1 + q);   // 1 - r = q r
        C[size_t(l)] = (hz / hy) / (q * (1 + r));
        Lg[size_t(l)] = std::log1p(q);                                         // -log r
        for (int m = 0; m <= ny; ++m) cs[size_t(m) * M + l] = std::cos(m * th);
    }
    std::vector<double> B(size_t(ny + 1), 0.0);
    for (int m = 0; m <= ny; ++m) {
        double b = 0;
        for (int l = 0; l < M; ++l) b += (cs[size_t(m) * M + l] - 1) * C[size_t(l)];
        B[size_t(m)] = b / M;
    }
    const int W = 2 * ny + 1;
    std::vector<double> G(size_t(W) * size_t(2 * nz + 1));
#pragma omp parallel for schedule(dynamic, 4)
    for (int n = 0; n <= nz; ++n) {
        std::vector<double> f(static_cast<size_t>(M));
        for (int l = 0; l < M; ++l) f[size_t(l)] = C[size_t(l)] * std::expm1(-n * Lg[size_t(l)]);
        for (int m = 0; m <= ny; ++m) {
            double a = 0;
            const double* c = &cs[size_t(m) * M];
            for (int l = 0; l < M; ++l) a += c[l] * f[size_t(l)];
            const double g = a / M + B[size_t(m)];
            for (int sm = -1; sm <= 1; sm += 2)
                for (int sn = -1; sn <= 1; sn += 2) G[size_t(sn * n + nz) * W + size_t(sm * m + ny)] = g;
        }
    }
    return G;
}

// G_per(m, n): the same source minus its mean in the periodic ny x nz box (the iRIP field with slice_neutral):
// (1 / (ny nz hy hz)) sum_{(q,p) != 0} e^{2 pi i (q m / ny + p n / nz)} / lambda_qp with the 5-point eigenvalues of irip.cpp
std::vector<double> FreeSpace::green_periodic(int ny, int nz, double hy, double hz) {
    std::vector<double> a(size_t(2) * ny * nz, 0.0);
    for (int p = 0; p < nz; ++p)
        for (int q = 0; q < ny; ++q) {
            if (p == 0 && q == 0) continue;
            const double sy = std::sin(M_PI * q / ny), sz = std::sin(M_PI * p / nz);
            a[size_t(2) * (size_t(p) * ny + q)] = 1 / (4 * sy * sy / (hy * hy) + 4 * sz * sz / (hz * hz));
        }
    host_dft2(a, ny, nz, +1);
    const int W = 2 * ny + 1;
    std::vector<double> G(size_t(W) * size_t(2 * nz + 1));
    const double nrm = 1 / (double(ny) * nz * hy * hz);
    for (int n = -nz; n <= nz; ++n)
        for (int m = -ny; m <= ny; ++m) {
            const int j = ((m % ny) + ny) % ny, k = ((n % nz) + nz) % nz;
            G[size_t(n + nz) * W + size_t(m + ny)] = a[size_t(2) * (size_t(k) * ny + j)] * nrm;
        }
    return G;
}

std::vector<double> FreeSpace::kernel(int ny, int nz, double hy, double hz) {
    std::vector<double> K = green_free(ny, nz, hy, hz);
    const std::vector<double> P = green_periodic(ny, nz, hy, hz);
    for (size_t q = 0; q < K.size(); ++q) K[q] -= P[q];
    return K;
}

FreeSpace::FreeSpace(const Domain& d, Comm* comm) {
    if (d.flat) throw std::runtime_error("numerics.free_space: Cart3D (not cartesian2d)");
    nx_ = d.n[0]; ny_ = d.N[1]; nz_ = d.N[2]; my_ = 2 * ny_; mz_ = 2 * nz_;
    if (ny_ != d.n[1] || nz_ != d.n[2]) {              // ranks along y or z: each rank of the slab solves some whole planes
        if (!comm) throw std::runtime_error("FreeSpace: ranks along y or z need the communicator");
        ys_.setup(d, *comm);
        pl_ = ys_.planes(d);
        const xlines::Box& b = pl_[size_t(ys_.p)];
        nx_ = b.i1 - b.i0;
        own_.resize(size_t(2) * d.owned());
        pln_.resize(size_t(2) * std::max(b.size(), 1L));
    }
    const double hy = d.h[1], hz = d.h[2];
    const std::vector<double> K = kernel(ny_, nz_, hy, hz);
    const int W = 2 * ny_ + 1;
    auto k_at = [&](int m, int n) { return K[size_t(n + nz_) * W + size_t(m + ny_)]; };
    // E_y(j+1/2, k) = sum rho(j', k') Ky(j - j', k - k'), Ky = -hz [K(dj+1, dk) - K(dj, dk)]; E_z: Kz = -hy [K(dj, dk+1) - K(dj, dk)]
    // (phi = sum rho hy hz K, E = -grad phi); the kernel Ky + i Kz on the padded grid, dj in [-ny, ny), dk in [-nz, nz)
    std::vector<double> c(size_t(2) * my_ * mz_, 0.0);
    for (int dk = -nz_; dk < nz_; ++dk)
        for (int dj = -ny_; dj < ny_; ++dj) {
            const size_t q = size_t((dk + mz_) % mz_) * my_ + size_t((dj + my_) % my_);
            c[2 * q] = -hz * (k_at(dj + 1, dk) - k_at(dj, dk));
            c[2 * q + 1] = -hy * (k_at(dj, dk + 1) - k_at(dj, dk));
        }
    host_dft2(c, my_, mz_, -1);
    kern_.upload(c);
    twy_.upload(xlines::twiddles(my_));
    twz_.upload(xlines::twiddles(mz_));
    w_.resize(size_t(2) * std::max(nx_, 1) * my_ * mz_);
    t_.resize(size_t(2) * std::max(nx_, 1) * my_ * mz_);
    for (int s = 0; s < 2; ++s) {
        rho_[s].resize(d);
        ec_[s][0].resize(d); ec_[s][1].resize(d);
    }
    tmp_.resize(d);
}

// rho^{n+1}(x_i) of a set moving at beta = +-1: its jx^{n+1/2} half a cell behind (beta = 1) or ahead (beta = -1), / beta
void FreeSpace::from_current(int s, const Field& jx, const Domain& d, Comm& comm) {
    tmp_.assign(jx);
    comm.exchange(d, {&tmp_});
    const FV J = tmp_.view(), R = rho_[s].view();
    const int o = s == 0 ? -1 : 1;
    const double f = s == 0 ? 0.5 : -0.5;
    for_owned(d, [=] HD(int i, int j, int k) { R(i, j, k) = f * (J(i, j, k) + J(i + o, j, k)); });
    solved[s] = false;
}

// the deposited charge at x half nodes (i + 1/2) to the nodes: (rho(i - 1/2) + rho(i + 1/2)) / 2, added
void FreeSpace::add_charge(int s, const Field& rho, const Domain& d, Comm& comm) {
    tmp_.assign(rho);
    comm.exchange(d, {&tmp_});
    const FV T = tmp_.view(), R = rho_[s].view();
    for_owned(d, [=] HD(int i, int j, int k) { R(i, j, k) += 0.5 * (T(i - 1, j, k) + T(i, j, k)); });
    solved[s] = false;
}

void FreeSpace::solve(int s, const Domain& d, Comm& comm) {
    const int nx = nx_, ny = ny_, nz = nz_, my = my_, mz = mz_;
    double* w = w_.data();
    double* t = t_.data();
    const double* kn = kern_.data();
    const FV R = rho_[s].view(), Ey = ec_[s][0].view(), Ez = ec_[s][1].view();
    const bool sp = ys_.on;
    const int n0 = d.n[0], n1 = d.n[1];
    if (sp) {                                                 // the charge to whole planes
        double* o = own_.data();
        for_owned(d, [=] HD(int i, int j, int k) {
            const long q = 2 * ((long(k) * n1 + j) * n0 + i);
            o[q] = R(i, j, k); o[q + 1] = 0;
        });
        ys_.move(comm, ys_.Y, own_.data(), pl_, pln_.data());
    }
    double* pl = sp ? pln_.data() : nullptr;
    par_for(long(nx) * my * mz, [=] HD(long L) {               // L = (kp my + jp) nx + i, zero padded
        const int i = int(L % nx), jp = int((L / nx) % my), kp = int(L / (long(nx) * my));
        w[2 * L] = jp < ny && kp < nz ? (sp ? pl[2 * ((long(kp) * ny + jp) * nx + i)] : R(i, jp, kp)) : 0.0;
        w[2 * L + 1] = 0;
    });
    xlines::transform_y(w, t, nx, my, mz, nullptr, twy_.data(), -1);
    xlines::transform_z(w, t, nx, my, mz, nullptr, twz_.data(), -1);
    par_for(long(nx) * my * mz, [=] HD(long L) {
        const long q = L / nx;
        const double ar = w[2 * L], ai = w[2 * L + 1], br = kn[2 * q], bi = kn[2 * q + 1];
        w[2 * L] = ar * br - ai * bi;
        w[2 * L + 1] = ar * bi + ai * br;
    });
    xlines::transform_z(w, t, nx, my, mz, nullptr, twz_.data(), +1);
    xlines::transform_y(w, t, nx, my, mz, nullptr, twy_.data(), +1);
    const double nrm = 1.0 / (double(my) * mz);
    if (sp) {                                                 // the two components back to the rank's cells
        par_for(long(nx) * ny * nz, [=] HD(long q) {
            const int i = int(q % nx), j = int((q / nx) % ny), k = int(q / (long(nx) * ny));
            const long L = (long(k) * my + j) * nx + i;
            pl[2 * q] = w[2 * L] * nrm; pl[2 * q + 1] = w[2 * L + 1] * nrm;
        });
        ys_.move(comm, pl_, pln_.data(), ys_.Y, own_.data());
        const double* o = own_.data();
        for_owned(d, [=] HD(int i, int j, int k) {
            const long q = 2 * ((long(k) * n1 + j) * n0 + i);
            Ey(i, j, k) = o[q]; Ez(i, j, k) = o[q + 1];
        });
    } else for_owned(d, [=] HD(int i, int j, int k) {         // rho real: Re = rho * Ky, Im = rho * Kz
        const long L = (long(k) * my + j) * nx + i;
        Ey(i, j, k) = w[2 * L] * nrm;
        Ez(i, j, k) = w[2 * L + 1] * nrm;
    });
    comm.exchange(d, {&ec_[s][0], &ec_[s][1]});
    solved[s] = true;
}

// E_y, B_z at (i, j+1/2, k) and E_z, B_y at (i, j, k+1/2) are co-located (grid.hpp): B = beta x E, B_y = -beta E_z, B_z = beta E_y
void FreeSpace::apply(Fields& f, int s, double sign) const {
    const double beta = s == 0 ? 1.0 : -1.0;
    const long n = long(f.ey.size());
    if (long(ec_[s][0].size()) != n) throw std::runtime_error("FreeSpace::apply: layout");
    double *ey = f.ey.view().p, *ez = f.ez.view().p, *by = f.by.view().p, *bz = f.bz.view().p;
    const double *cy = ec_[s][0].view().p, *cz = ec_[s][1].view().p;
    par_for(n, [=] HD(long q) {
        ey[q] += sign * cy[q];
        ez[q] += sign * cz[q];
        by[q] -= sign * beta * cz[q];
        bz[q] += sign * beta * cy[q];
    });
}
