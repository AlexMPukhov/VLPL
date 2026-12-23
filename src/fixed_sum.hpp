// Order-independent deposits (decision 133): the additions of many particles into one grid array as 128-bit fixed-point
// integers. Integer additions are associative, so the sums, and the doubles made from them, do not depend on the order in
// which threads (or GPU blocks) add: a run gives the same bits with any number of OpenMP threads.
//
// A value v becomes the integer round(v 2^s) as two 64-bit words (lo, hi), added with two 64-bit atomics: the carry of the
// low word comes from its old value, so the sum of the carries is the carry of the sum in any order, and the result is the
// exact 128-bit sum (mod 2^128). s is chosen from a bound B on |v| and on every partial sum of one cell (B < 2^e,
// s = 125 - e): the sums stay below 2^126, and an addend is rounded to within 2^-s = B 2^-125 absolute (with B the total
// charge-like content of the rank, about 1e-30 of a single particle's contribution). The conversion back to double is a
// pure function of the integer sum (one or two roundings of the exact value).
//
// Use: FixedDeposit acc; auto add = acc.begin(fields, n, B); ... kernels call add(p, v) with p a pointer into one of the
// fields (the views of fields[c]), as cart3d::AddTo ...; acc.end(fields, n, mode) writes the sums (assign or add).
#pragma once
#include <cmath>
#include <cstdint>
#include "grid.hpp"
#include "portable.hpp"

using u64 = unsigned long long;

HD inline u64 fetch_add_u64(u64* p, u64 v) {        // returns the old value
#if defined(__CUDA_ARCH__)
    return atomicAdd(p, v);
#else
    u64 old;
#if defined(_OPENMP)
#pragma omp atomic capture
#endif
    { old = *p; *p += v; }
    return old;
#endif
}

struct Fx128Add {
    static constexpr bool skip_zero = true;
    const double* base[3] = {nullptr, nullptr, nullptr};   // the view origins of the target fields (index 0 of the array)
    u64* acc[3] = {nullptr, nullptr, nullptr};               // per field: lo words [0, n), hi words [n, 2 n)
    long n = 0;                                              // elements per field (guards included)
    double sc = 1;                                           // 2^(s - 64): v sc = the hi word plus the lo fraction
    HD void operator()(double* p, double v) const {
        // The field of p by its address as an integer: subtracting pointers into different arrays is undefined in C++
        // (external audit F-01, 2026-12-19). Unsigned: an address below base[c] wraps to a huge offset (>= n).
        const uintptr_t ad = reinterpret_cast<uintptr_t>(p);
        int c = 0;
        u64 q = u64(ad - reinterpret_cast<uintptr_t>(base[0])) / sizeof(double);
        if (q >= u64(n)) {
            c = 1; q = u64(ad - reinterpret_cast<uintptr_t>(base[1])) / sizeof(double);
            if (q >= u64(n)) { c = 2; q = u64(ad - reinterpret_cast<uintptr_t>(base[2])) / sizeof(double); }
        }
        // |v| sc = h + r (exact for a non-negative double), truncated to 64 fraction bits; a negative v adds the two's
        // complement of the integer of |v|, so q(-v) = -q(v) exactly and +v, -v cancel.
        const double x = fabs(v * sc);
        const double h = floor(x);
        u64 l = u64((x - h) * 18446744073709551616.0), hh = u64(h);
        if (l == 0 && hh == 0) return;
        if (v < 0) { hh = ~hh + (l == 0 ? 1 : 0); l = ~l + 1; }
        u64* a = acc[c];
        const u64 old = l ? fetch_add_u64(a + q, l) : 0;
        const u64 carry = (l && old + l < old) ? 1 : 0;
        if (hh + carry) fetch_add_u64(a + n + q, hh + carry);
    }
};

class FixedDeposit {
public:
    // Zeroes the integer sums of nf fields (all of the layout of f[0]) and returns the adder for the bound B (B <= 0: no
    // content expected; the adder still works with s = 125).
    Fx128Add begin(Field* const* f, int nf, double B) {
        const long n = long(f[0]->size());
        if (long(acc_.size()) < 2 * n * nf) acc_.resize(size_t(2 * n * nf));
        u64* a = acc_.data();
        const long m = 2 * n * nf;
        par_for(m, [=] HD(long q) { a[q] = 0; });
        int e = 0;
        if (B > 0 && std::isfinite(B)) std::frexp(B, &e);   // B < 2^e
        s_ = 125 - e;
        if (s_ > 900) s_ = 900;
        Fx128Add r;
        for (int c = 0; c < nf; ++c) { r.base[c] = f[c]->view().p; r.acc[c] = a + 2 * n * c; }
        for (int c = nf; c < 3; ++c) { r.base[c] = r.base[0]; r.acc[c] = r.acc[0]; }
        r.n = n;
        r.sc = std::ldexp(1.0, s_ - 64);
        return r;
    }
    // The sums into the fields: add = false: f = sum (every element, guards included), true: f += sum.
    void end(Field* const* f, int nf, bool add) {
        const long n = long(f[0]->size());
        const int s = s_;
        for (int c = 0; c < nf; ++c) {
            const u64* a = acc_.data() + 2 * n * c;
            double* p = f[c]->view().p;
            par_for(n, [=] HD(long q) {
                u64 lo = a[q], hi = a[n + q];
                const bool neg = (long long)hi < 0;
                if (neg) { hi = ~hi + (lo == 0 ? 1 : 0); lo = ~lo + 1; }   // the magnitude of the two's complement
                double v = ldexp(double(hi), 64 - s) + ldexp(double(lo), -s);
                if (neg) v = -v;
                p[q] = add ? p[q] + v : v;
            });
        }
    }
private:
    Buf<u64> acc_;
    int s_ = 125;
};
