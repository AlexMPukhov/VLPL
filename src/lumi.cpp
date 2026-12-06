// Luminosity of two colliding beams (src/lumi.hpp, docs/specs/luminosity.md, decision 126).
#include "lumi.hpp"
#include "fsutil.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include "sim.hpp"

std::vector<LumiConfig> lumi_from_deck(const Deck& d) {
    std::vector<LumiConfig> v;
    for (const std::string& b : d.block_names()) {
        if (b != "luminosity" && b.rfind("luminosity ", 0) != 0) continue;
        LumiConfig c;
        c.name = b == "luminosity" ? "lumi" : b.substr(11);
        c.species1 = d.str(b, "species1");
        c.species2 = d.str(b, "species2");
        c.cells[0] = int(d.integer(b, "cells_x", 1));
        c.cells[1] = int(d.integer(b, "cells_y", 1));
        c.cells[2] = int(d.integer(b, "cells_z", 1));
        c.e0_gev = d.num(b, "e0_gev", Kind::None, 0.0);
        c.bins = int(d.integer(b, "bins", 210));
        for (int a = 0; a < 3; ++a)
            if (c.cells[a] < 1) throw std::runtime_error(b + ": cells_x, cells_y, cells_z >= 1");
        if (c.bins < 1 || c.e0_gev < 0) throw std::runtime_error(b + ": bins >= 1, e0_gev >= 0");
        v.push_back(c);
    }
    return v;
}

namespace {
struct Key { int64_t k; int i; };
// NGP bin of every particle as one 64-bit key (21 bits per axis, offset so that negative indices stay ordered)
std::vector<Key> keys(const LumiParticles& p, const double bin[3]) {
    std::vector<Key> v(p.x.size());
    const int64_t o = int64_t(1) << 20;
    for (size_t q = 0; q < p.x.size(); ++q) {
        if (!(std::abs(p.x[q]) < 1e20)) { v[q] = Key{INT64_MAX, int(q)}; continue; }   // removed this step (reach_perp): no bin
        const int64_t ix = int64_t(std::floor(p.x[q] / bin[0])) + o, iy = int64_t(std::floor(p.y[q] / bin[1])) + o,
                      iz = int64_t(std::floor(p.z[q] / bin[2])) + o;
        v[q] = Key{(ix << 42) | (iy << 21) | iz, int(q)};
    }
    std::sort(v.begin(), v.end(), [](const Key& a, const Key& b) { return a.k < b.k || (a.k == b.k && a.i < b.i); });
    return v;
}
}  // namespace

LumiStep lumi_pairs(const LumiParticles& a, const LumiParticles& b, const double bin[3], double e0_mc2,
                    std::vector<double>& hist) {
    LumiStep r;
    if (a.x.empty() || b.x.empty()) return r;
    const std::vector<Key> ka = keys(a, bin), kb = keys(b, bin);
    const int nb = int(hist.size());
    size_t p = 0, q = 0;
    while (p < ka.size() && q < kb.size()) {
        if (ka[p].k == INT64_MAX || kb[q].k == INT64_MAX) break;
        if (ka[p].k < kb[q].k) { ++p; continue; }
        if (kb[q].k < ka[p].k) { ++q; continue; }
        const int64_t k = ka[p].k;
        size_t p1 = p, q1 = q;
        while (p1 < ka.size() && ka[p1].k == k) ++p1;
        while (q1 < kb.size() && kb[q1].k == k) ++q1;
        for (size_t s = p; s < p1; ++s) {
            const int i = ka[s].i;
            const double gi = std::sqrt(1 + a.ux[i] * a.ux[i] + a.uy[i] * a.uy[i] + a.uz[i] * a.uz[i]);
            const double bix = a.ux[i] / gi, biy = a.uy[i] / gi, biz = a.uz[i] / gi;
            for (size_t t = q; t < q1; ++t) {
                const int j = kb[t].i;
                const double gj = std::sqrt(1 + b.ux[j] * b.ux[j] + b.uy[j] * b.uy[j] + b.uz[j] * b.uz[j]);
                const double bjx = b.ux[j] / gj, bjy = b.uy[j] / gj, bjz = b.uz[j] / gj;
                const double dx = bix - bjx, dy = biy - bjy, dz = biz - bjz;
                const double cx = biy * bjz - biz * bjy, cy = biz * bjx - bix * bjz, cz = bix * bjy - biy * bjx;
                const double F = std::sqrt(std::max(0.0, dx * dx + dy * dy + dz * dz - (cx * cx + cy * cy + cz * cz)));
                // s / (m c^2)^2 = 2 (1 + gamma_i gamma_j - u_i . u_j): no cancellation for counter-moving beams
                const double sm = 2 * (1 + gi * gj - (a.ux[i] * b.ux[j] + a.uy[i] * b.uy[j] + a.uz[i] * b.uz[j]));
                const double e = std::sqrt(std::max(0.0, sm)) / e0_mc2;
                const double dL = a.w[i] * b.w[j] * F;
                r.L += dL;
                if (e > 0.99) r.L99 += dL;
                if (e > 0.8) r.L80 += dL;
                r.pairs += 1;
                const int h = int(e / 1.05 * nb);
                if (h >= 0 && h < nb) hist[size_t(h)] += dL;
            }
        }
        p = p1; q = q1;
    }
    return r;
}

namespace {
const double e_si = 1.602176634e-19, me_si = 9.1093837015e-31, eps0_si = 8.8541878128e-12, c_si = 299792458.0;
const double mec2_gev = 0.51099895000e-3;

LumiParticles take(const Species& s) {
    LumiParticles p;
    p.x = s.get(Species::X); p.y = s.get(Species::Y); p.z = s.get(Species::Z);
    p.ux = s.get(Species::UX); p.uy = s.get(Species::UY); p.uz = s.get(Species::UZ); p.w = s.get(Species::W);
    return p;
}

double mean_gamma(const Species& s, Comm& comm) {
    const std::vector<double> ux = s.get(Species::UX), uy = s.get(Species::UY), uz = s.get(Species::UZ),
                              w = s.get(Species::W);
    double v[2] = {0, 0};
    for (size_t q = 0; q < w.size(); ++q) {
        v[0] += w[q] * std::sqrt(1 + ux[q] * ux[q] + uy[q] * uy[q] + uz[q] * uz[q]);
        v[1] += w[q];
    }
    comm.allreduce_sum(v, 2);
    return v[1] > 0 ? v[0] / v[1] : 1.0;
}

class Lumi : public Operator {
public:
    explicit Lumi(const LumiConfig& c) : c_(c), hist_(size_t(c.bins), 0.0) {}
    const char* name() const override { return "luminosity"; }
    Stage stage() const override { return Stage::Diagnostics; }
    void setup(Simulation& s) override {
        if (s.cfg.rz) throw std::runtime_error("luminosity: Cart3D only");
        for (size_t i = 0; i < s.species.size(); ++i) {
            if (s.species[i].name == c_.species1) i1_ = int(i);
            if (s.species[i].name == c_.species2) i2_ = int(i);
        }
        if (i1_ < 0 || i2_ < 0) throw std::runtime_error("luminosity " + c_.name + ": species1 / species2 not found");
        for (int a = 0; a < 3; ++a) bin_[a] = c_.cells[a] * s.dom.h[a];
        const double k0 = 2 * M_PI / s.cfg.lambda0, w0 = c_si * k0;
        const double n_c = eps0_si * me_si * w0 * w0 / (e_si * e_si);
        const double nw = n_c / (k0 * k0 * k0);                       // real particles per unit weight
        // m^-2 per unit of sum w w F: (n_c / k0^3)^2 c dt / V_bin, lengths 1/k0 -> k0^2
        unit_ = nw * nw * s.dom.dt() / (bin_[0] * bin_[1] * bin_[2]) * k0 * k0;
        fs_ = 1e15 / w0;
        if (s.comm.rank == 0) {
            make_dirs(s.cfg.dir);
            bool fresh;
            out_ = open_log(s.cfg.dir + "/lumi_" + c_.name + ".txt", s.restart_step, fresh);
        }
    }
    void apply(Simulation& s) override {
        if (e0_ <= 0) {                                               // first call: the nominal E_cm
            e0_ = c_.e0_gev > 0 ? c_.e0_gev / mec2_gev
                                : 2 * std::sqrt(mean_gamma(s.species[size_t(i1_)], s.comm) * mean_gamma(s.species[size_t(i2_)], s.comm));
            if (s.comm.rank == 0)
                std::fprintf(out_, "# luminosity %s: %s x %s, E0 = %.10g GeV, bins %g x %g x %g um, per bunch crossing\n"
                             "# step t[fs] dL[m^-2] L[m^-2] L(E>0.99E0) L(E>0.8E0) pairs_step\n", c_.name.c_str(),
                             c_.species1.c_str(), c_.species2.c_str(), e0_ * mec2_gev, bin_[0] * um(s), bin_[1] * um(s),
                             bin_[2] * um(s));
        }
        const LumiStep r = lumi_pairs(take(s.species[size_t(i1_)]), take(s.species[size_t(i2_)]), bin_, e0_, hist_);
        double v[4] = {r.L, r.L99, r.L80, r.pairs};
        s.comm.allreduce_sum(v, 4);
        for (int a = 0; a < 3; ++a) tot_[a] += v[a] * unit_;
        const long step = s.istep + 1;
        if (s.comm.rank == 0) {
            std::fprintf(out_, "%ld %.6g %.10g %.10g %.10g %.10g %.0f\n", step, step * s.dom.dt() * fs_, v[0] * unit_,
                         tot_[0], tot_[1], tot_[2], v[3]);
            std::fflush(out_);
        }
    }
    void finish(Simulation& s) override {
        std::vector<double> h = hist_;
        s.comm.allreduce_sum(h.data(), int(h.size()));
        if (s.comm.rank != 0) return;
        FILE* f = std::fopen((s.cfg.dir + "/lumi_spectrum_" + c_.name + ".txt").c_str(), "w");
        if (!f) throw std::runtime_error("luminosity: cannot write the spectrum");
        std::fprintf(f, "# E0 = %.10g GeV; columns: E_cm/E0 (bin centre), dL [m^-2] in the bin of width %.6g\n",
                     e0_ * mec2_gev, 1.05 / double(h.size()));
        for (size_t b = 0; b < h.size(); ++b) std::fprintf(f, "%.6g %.10g\n", (b + 0.5) * 1.05 / double(h.size()), h[b] * unit_);
        std::fclose(f);
    }
    ~Lumi() override { if (out_) std::fclose(out_); }
private:
    static double um(const Simulation& s) { return 1e6 * s.cfg.lambda0 / (2 * M_PI); }
    LumiConfig c_;
    std::vector<double> hist_;
    int i1_ = -1, i2_ = -1;
    double bin_[3] = {1, 1, 1}, unit_ = 0, fs_ = 0, e0_ = 0, tot_[3] = {0, 0, 0};
    FILE* out_ = nullptr;
};
}  // namespace

std::unique_ptr<Operator> make_lumi_operator(const LumiConfig& c) { return std::make_unique<Lumi>(c); }
