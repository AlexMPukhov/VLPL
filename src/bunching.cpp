// Bunching diagnostic (bunching.hpp).
#include "bunching.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include "deck.hpp"
#include "fsutil.hpp"
#include "sim.hpp"

std::vector<BunchingConfig> bunching_from_deck(const Deck& d, const Config& c) {
    std::vector<BunchingConfig> v;
    const double k0 = 2 * M_PI / c.lambda0;
    int nspot = 0;
    for (const AnalyticLaserConfig& A : c.analytic) nspot = std::max(nspot, A.P.spot);
    for (const std::string& b : d.block_names()) {
        if (b != "bunching" && b.rfind("bunching ", 0) != 0) continue;
        BunchingConfig B;
        B.name = b == "bunching" ? "" : b.substr(9);
        B.species = d.str(b, "species");
        B.every = d.integer(b, "every", c.every);
        B.gamma_min = d.num(b, "gamma_min", Kind::None, 1.0);
        B.spots = d.flag(b, "spots", true) && nspot > 0;
        B.nspot = B.spots ? nspot : 0;
        if (d.has(b, "wavelengths")) {               // "1.3 nm, 2.6 nm, 13 nm"
            if (d.has(b, "lambda_min") || d.has(b, "lambda_max") || d.has(b, "n_lambda"))
                throw std::runtime_error(b + ": wavelengths or lambda_min, lambda_max, n_lambda");
            std::string t = d.str(b, "wavelengths");
            std::stringstream is(t);
            for (std::string w; std::getline(is, w, ',');)
                B.lambda_m.push_back(parse_with_unit(w, Kind::Length, b + ".wavelengths"));
        } else {                                     // a linear scan in wavelength
            const double l0 = d.num(b, "lambda_min", Kind::Length), l1 = d.num(b, "lambda_max", Kind::Length);
            const long n = d.integer(b, "n_lambda", 101);
            if (!(l1 >= l0) || n < 1) throw std::runtime_error(b + ": lambda_max >= lambda_min, n_lambda >= 1");
            for (long i = 0; i < n; ++i) B.lambda_m.push_back(n == 1 ? l0 : l0 + (l1 - l0) * double(i) / double(n - 1));
        }
        for (double l : B.lambda_m) {
            if (!(l > 0)) throw std::runtime_error(b + ": wavelengths > 0");
            B.k.push_back(2 * M_PI / (l * k0));
        }
        bool found = false;
        for (const SpeciesConfig& s : c.species) found = found || s.name == B.species;
        if (!found) throw std::runtime_error(b + ".species = " + B.species + ": no such species");
        if (B.every < 1) throw std::runtime_error(b + ".every >= 1");
        v.push_back(B);
    }
    return v;
}

namespace {
class BunchingOp : public Operator {
public:
    explicit BunchingOp(const BunchingConfig& c) : c_(c) {}
    ~BunchingOp() override { if (f_) std::fclose(f_); }
    const char* name() const override { return "bunching"; }
    Stage stage() const override { return Stage::Diagnostics; }
    void setup(Simulation& s) override {
        for (size_t i = 0; i < s.cfg.species.size(); ++i)
            if (s.cfg.species[i].name == c_.species) idx_ = int(i);
    }
    void apply(Simulation& s) override {
        if (s.istep % c_.every != 0) return;
        Species& sp = s.species[size_t(idx_)];
        const int G = 1 + c_.nspot, K = int(c_.k.size());
        // pass 1 per group g (0: all, 1 .. nspot: that tag): count, sum w, sum w gamma, sum w zeta -> the mean zeta;
        // pass 2: sum w (zeta - mean)^2 and per k sum w cos, sin of k (zeta - mean) (centred: zeta ~ mm, structure ~ nm)
        std::vector<double> M(size_t(G) * 4, 0.0), v(size_t(G) * (2 * K + 1), 0.0);
        const long n = long(sp.size());
        std::vector<double> z, w;
        std::vector<int> grp(size_t(n), -1);
        if (n > 0) {
            z = sp.get(Species::X); w = sp.get(Species::W);
            const std::vector<double> ux = sp.get(Species::UX), uy = sp.get(Species::UY), uz = sp.get(Species::UZ);
            const int ss = sp.slot("spot");
            const std::vector<int> tag = c_.nspot > 0 && ss >= 0 ? sp.get_as<int>(ss) : std::vector<int>();
            for (size_t q = 0; q < size_t(n); ++q) {
                const double g = std::sqrt(1 + ux[q] * ux[q] + uy[q] * uy[q] + uz[q] * uz[q]);
                if (g < c_.gamma_min || z[q] > 1e29) continue;
                const int t = tag.empty() ? 0 : tag[q];
                grp[q] = t >= 1 && t <= c_.nspot ? t : 0;
                for (int gr : {0, grp[q]}) {
                    M[4 * size_t(gr)] += 1; M[4 * size_t(gr) + 1] += w[q]; M[4 * size_t(gr) + 2] += w[q] * g;
                    M[4 * size_t(gr) + 3] += w[q] * z[q];
                    if (grp[q] == 0) break;
                }
            }
        }
        s.comm.allreduce_sum(M.data(), int(M.size()));
        std::vector<double> mean(size_t(G), 0.0);
        for (size_t g = 0; g < size_t(G); ++g) mean[g] = M[4 * g + 1] > 0 ? M[4 * g + 3] / M[4 * g + 1] : 0.0;
        for (size_t q = 0; q < size_t(n); ++q) {
            if (grp[q] < 0) continue;
            for (int gr : {0, grp[q]}) {
                double* row = v.data() + size_t(gr) * (2 * K + 1);
                const double dz = z[q] - mean[size_t(gr)];
                row[2 * K] += w[q] * dz * dz;
                for (int k = 0; k < K; ++k) {
                    const double ph = c_.k[size_t(k)] * dz;
                    row[2 * k] += w[q] * std::cos(ph);
                    row[2 * k + 1] += w[q] * std::sin(ph);
                }
                if (grp[q] == 0) break;
            }
        }
        s.comm.allreduce_sum(v.data(), int(v.size()));
        if (s.comm.rank != 0) return;
        if (!f_) {
            bool fresh;
            f_ = open_log(s.cfg.dir + "/bunching" + (c_.name.empty() ? "" : "_" + c_.name) + ".txt", s.restart_step, fresh);
            if (fresh) {
                std::fprintf(f_, "# bunching factor |sum w exp(i k zeta)| / sum w of %s with gamma >= %g, zeta along the transport axis\n",
                             c_.species.c_str(), c_.gamma_min);
                std::fprintf(f_, "# wavelengths [m]:");
                for (double l : c_.lambda_m) std::fprintf(f_, " %.9e", l);
                std::fprintf(f_, "\n# step  t  then per group (all");
                for (int g = 1; g < G; ++g) std::fprintf(f_, ", spot %d", g);
                std::fprintf(f_, "): count  sum_w  <gamma>  <zeta> [m]  rms zeta [m]  b(lambda_1) .. b(lambda_%d)\n", K);
            }
        }
        std::fprintf(f_, "%ld %.9e", s.istep, s.t);
        const double k0 = 2 * M_PI / s.cfg.lambda0;
        for (size_t g = 0; g < size_t(G); ++g) {
            const double W = M[4 * g + 1];
            const double* row = v.data() + g * (2 * K + 1);
            std::fprintf(f_, "  %.0f %.9e %.9e %.12e %.6e", M[4 * g], W, W > 0 ? M[4 * g + 2] / W : 0.0, mean[g] / k0,
                         W > 0 ? std::sqrt(row[2 * K] / W) / k0 : 0.0);
            for (int q = 0; q < K; ++q)
                std::fprintf(f_, " %.6e", W > 0 ? std::sqrt(row[2 * q] * row[2 * q] + row[2 * q + 1] * row[2 * q + 1]) / W : 0.0);
        }
        std::fprintf(f_, "\n");
        std::fflush(f_);
    }
private:
    BunchingConfig c_;
    int idx_ = 0;
    FILE* f_ = nullptr;
};
}  // namespace

std::unique_ptr<Operator> make_bunching_operator(const BunchingConfig& b) { return std::make_unique<BunchingOp>(b); }
