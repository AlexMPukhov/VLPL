// Decay of unstable particles (decisions 135, 136; src/decay.hpp, docs/specs/species.md "Unstable particles").
#include "decay.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include "fsutil.hpp"
#include "ionization.hpp"   // ion_mix, ion_uniform (counter-based random numbers)
#include "particle_data.hpp"
#include "sim.hpp"
#if RIP_GPU
#include <cub/cub.cuh>
#endif

bool decay_active(const Config& c) {
    for (const SpeciesConfig& sc : c.species)
        if (sc.decay) return true;
    return false;
}

// decision 136: decay_products = on (default, accepted on 2026-12-06 for the VLPL family) | off | <species>. on: the products
// go to the species <name>_mu (muons of the pion species <name>) or <name>_e (electrons / positrons of the muon species
// <name>), as the daughter bunches of GEM-PIC-RZ; such a species is created empty after the species of the deck (first the
// muon species of all pions, then the electron species of all muons, so a pion species pi gives pi_mu and pi_mu_e). A species
// of that name in the deck is used if it has the product's charge and mass. <species>: a species of the deck with the
// product's charge and mass (e.g. a muon species with spin for polarized muons, or the plasma electrons). off: removal.
static int decay_product_species(Config& c, size_t i, bool create) {
    SpeciesConfig& s = c.species[i];
    const std::string k = s.decay_products_key;     // copy: push_back below may move s
    const bool pion = s.particle == "pion+" || s.particle == "pion-";
    const bool muon = s.particle == "muon+" || s.particle == "muon-";
    const std::string blk = "species " + s.name;
    if (k == "off") return -1;
    if (!pion && !muon) {
        if (k != "on" || s.decay_products_set)
            throw std::runtime_error(blk + ".decay_products: only for species = pion+- (pi -> mu nu) or muon+- (mu -> e nu nu)");
        return -1;
    }
    if (!s.decay) {
        if (s.decay_products_set && k != "off") throw std::runtime_error(blk + ".decay_products: needs decay = on");
        return -1;
    }
    if (s.product_lifetime > 0 && k != "on")
        throw std::runtime_error(blk + ".product_lifetime: only with decay_products = on (a named product species has its own lifetime)");
    const bool plus = s.particle.back() == '+';      // from the name: a file species has its charge only at the load
    const std::string prod = pion ? (plus ? "muon+" : "muon-") : (plus ? "positron" : "electron");
    const NamedParticle* P = find_particle(prod);
    const double mprod = particle_mass_me(*P), q = P->charge;
    const std::string name = k == "on" ? s.name + (pion ? "_mu" : "_e") : k;
    for (size_t j = 0; j < c.species.size(); ++j) {
        if (c.species[j].name != name) continue;
        const SpeciesConfig& t = c.species[j];
        const bool fits = t.particle.empty() ? t.q == q && std::abs(t.m / mprod - 1) <= 1e-9 && !t.photon : t.particle == prod;
        if (!fits)
            throw std::runtime_error(blk + ".decay_products: species " + name + " must have the charge and mass of a " + prod + " (" +
                                     s.particle + " -> " + prod + (pion ? " nu)" : " nu nu)"));
        return int(j);
    }
    if (k != "on") throw std::runtime_error(blk + ".decay_products: no species " + k + " (on, off or a species name)");
    if (!create) return -1;
    SpeciesConfig t;                                 // empty, filled by the decays
    t.name = name; t.particle = P->name; t.q = q; t.m = mprod;
    t.density = 0; t.mobile = true;
    for (int a = 0; a < 3; ++a) { t.rmin[a] = -1e300; t.rmax[a] = 1e300; }
    t.lifetime = s.product_lifetime > 0 ? s.product_lifetime : P->lifetime_s * 299792458.0 * 2 * M_PI / c.lambda0;
    t.decay = t.lifetime > 0;
    t.decay_products_key = "on";
    t.created_by = s.name;
    c.species.push_back(t);
    return int(c.species.size() - 1);
}

void species_decay_products(Config& c) {
    for (SpeciesConfig& s : c.species) s.decay_products = -1;
    for (int pass = 0; pass < 2; ++pass)              // the muons of all pions first, then the electrons of all muons
        for (size_t i = 0; i < c.species.size(); ++i) {
            const std::string& pt = c.species[i].particle;
            const bool pion = pt == "pion+" || pt == "pion-";
            if (pion == (pass == 0)) c.species[i].decay_products = decay_product_species(c, i, true);
        }
}

void decay_register(Simulation& s, size_t i) {
    if (s.cfg.species[i].decay) s.species[i].require("id", Attr::I64, 0);
}

unsigned long long decay_key(unsigned long long seed, long step, size_t species) {
    return ion_mix(ion_mix(seed * 0x9E3779B97F4A7C15ULL + (unsigned long long)step) ^ ion_mix(0xdeca7ULL + (unsigned long long)species));
}

DecayProducts decay_products_of(double m_pi, double m_mu, double q_mu, Species* mu) {
    DecayProducts P;
    const double r = m_pi / m_mu;
    P.mu = mu;
    P.ustar = (r * r - 1) / (2 * r);    // p* / (m_mu c) = (m_pi^2 - m_mu^2) / (2 m_pi m_mu c)
    P.gstar = (r * r + 1) / (2 * r);    // E* / (m_mu c^2)
    P.hel = q_mu > 0 ? -1.0 : 1.0;      // mu+ helicity -1, mu- helicity +1 (the nu_mu is left-handed, the anti-nu right-handed)
    return P;
}

DecayProducts decay_products_muon(double m_mu, double m_e, double q_mu, Species* e) {
    DecayProducts P;
    const double r = m_mu / m_e;
    P.mu = e;
    P.kind = 1;
    P.wmax = (r * r + 1) / (2 * r);     // E_max / (m_e c^2) = (m_mu^2 + m_e^2) / (2 m_mu m_e) (52.83 MeV)
    P.asym = q_mu > 0 ? 1.0 : -1.0;     // mu+: e+ preferentially along the muon spin; mu-: e- against it
    return P;
}

namespace {
long exclusive_scan(const int* C, int* O, long n, Buf<unsigned char>& tmp) {
#if RIP_GPU
    size_t bytes = 0;
    gpu_check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, C, O, int(n)), "cub scan (size)");
    if (tmp.size() < bytes) tmp.resize(bytes);
    gpu_check(cub::DeviceScan::ExclusiveSum(tmp.data(), bytes, C, O, int(n)), "cub scan");
    int last[2] = {0, 0};
    gpu_check(cudaMemcpy(&last[0], O + n - 1, sizeof(int), cudaMemcpyDeviceToHost), "scan last");
    gpu_check(cudaMemcpy(&last[1], C + n - 1, sizeof(int), cudaMemcpyDeviceToHost), "scan last");
    return long(last[0]) + last[1];
#else
    (void)tmp;
    long t = 0;
    for (long q = 0; q < n; ++q) { O[q] = int(t); t += C[q]; }
    return t;
#endif
}
Buf<int> scan_off;               // scratch of the conversion (kept: no allocation per step)
Buf<unsigned char> scan_tmp;
}  // namespace

long decay_species(Species& sp, double dt, double tau, unsigned long long key, double& wsum, long nlim, const DecayProducts* P) {
    wsum = 0;
    const long n = long(sp.size());
    if (n == 0) return 0;
    const long nl = nlim < 0 ? n : std::min(nlim, n);
    long long* ID = sp.ptr<long long>(sp.slot("id"));
    const double *X = sp.ptr<double>(Species::X), *Y = sp.ptr<double>(Species::Y), *Z = sp.ptr<double>(Species::Z);
    const double *UX = sp.ptr<double>(Species::UX), *UY = sp.ptr<double>(Species::UY), *UZ = sp.ptr<double>(Species::UZ);
    const double* W = sp.ptr<double>(Species::W);
    int* F = removal_flags(n);
    const double a = dt / tau;
    const unsigned long long base = ion_mix(0x5eedULL + 0xdeca7ULL);
    wsum = par_sum(n, [=] HD(long p) {
        if (ID[p] == 0) {                            // first seen: a hash of the position (the same on every rank)
            unsigned long long h = base, b;
            double v = X[p]; memcpy(&b, &v, 8); h = ion_mix(h ^ b);
            v = Y[p]; memcpy(&b, &v, 8); h = ion_mix(h ^ b);
            v = Z[p]; memcpy(&b, &v, 8); h = ion_mix(h ^ b);
            ID[p] = (long long)(h == 0 ? 1 : h);
        }
        if (p >= nl) { F[p] = 0; return 0.0; }
        const double g = sqrt(1.0 + UX[p] * UX[p] + UY[p] * UY[p] + UZ[p] * UZ[p]);
        const double Pd = -expm1(-a / g);            // 1 - exp(-dt / (gamma tau)), exact for any dt
        F[p] = ion_uniform(ion_mix(key ^ ion_mix((unsigned long long)ID[p]))) < Pd ? 1 : 0;
        return F[p] ? W[p] : 0.0;
    });
    if (par_sum(n, [=] HD(long p) { return double(F[p]); }) == 0) return 0;   // nothing decayed: keep the order
    if (P && P->mu) {
        // decision 136: every decayed pion becomes one muon at the end of the muon species, in the order of the pions
        Species& mu = *P->mu;
        if (scan_off.size() < size_t(n)) scan_off.resize(size_t(n) + size_t(n) / 2);
        int* O = scan_off.data();
        const long total = exclusive_scan(F, O, n, scan_tmp);
        const long first = long(mu.extend(size_t(total)));
        double *MX = mu.ptr<double>(Species::X), *MY = mu.ptr<double>(Species::Y), *MZ = mu.ptr<double>(Species::Z);
        double *MUX = mu.ptr<double>(Species::UX), *MUY = mu.ptr<double>(Species::UY), *MUZ = mu.ptr<double>(Species::UZ);
        double* MW = mu.ptr<double>(Species::W);
        const int ids = mu.slot("id");
        long long* MID = ids >= 0 ? mu.ptr<long long>(ids) : nullptr;
        const bool michel = P->kind == 1;
        const int s0 = mu.slot("s0");                // spin of the products: only the muons of a pion (kind 0)
        double* S0 = s0 >= 0 && !michel ? mu.ptr<double>(s0) : nullptr;
        double* S1 = S0 ? mu.ptr<double>(mu.slot("s1")) : nullptr;
        double* S2 = S0 ? mu.ptr<double>(mu.slot("s2")) : nullptr;
        const int r0 = sp.slot("s0");                // spin of the decaying muon (kind 1): the asymmetry of the Michel decay
        const double* R0 = r0 >= 0 && michel ? sp.ptr<double>(r0) : nullptr;
        const double* R1 = R0 ? sp.ptr<double>(sp.slot("s1")) : nullptr;
        const double* R2 = R0 ? sp.ptr<double>(sp.slot("s2")) : nullptr;
        const double us0 = P->ustar, gs0 = P->gstar, hel = P->hel, wmax = P->wmax, asym = P->asym;
        const unsigned long long k1 = ion_mix(key ^ 0xc05e11ULL), k2 = ion_mix(key ^ 0xa21a7ULL), k3 = ion_mix(key ^ 0x3c4e1ULL);
        const int* Fc = F;
        par_for(n, [=] HD(long p) {
            if (!Fc[p]) return;
            const long q = first + O[p];
            const unsigned long long id = ion_mix((unsigned long long)ID[p]);
            const double r1 = ion_uniform(ion_mix(k1 ^ id)), ph = 2.0 * M_PI * ion_uniform(ion_mix(k2 ^ id));
            double us = us0, gs = gs0, nx, ny, nz;
            if (!michel) {                                                      // isotropic in the pion rest frame
                const double ct = 2.0 * r1 - 1.0, st = sqrt(fmax(0.0, 1.0 - ct * ct));
                nx = st * cos(ph); ny = st * sin(ph); nz = ct;
            } else {
                // Michel: x from F(x) = 2 x^3 - x^4 = r3 (Newton from the bisection-safe start, F' = 6x^2 - 4x^3)
                const double r3 = ion_uniform(ion_mix(k3 ^ id));
                double x = fmin(0.999, cbrt(0.5 * r3));
                double lo = 0, hi = 1;
                for (int it = 0; it < 60; ++it) {
                    const double Fx = x * x * x * (2.0 - x) - r3;
                    if (Fx > 0) hi = x; else lo = x;
                    const double dF = x * x * (6.0 - 4.0 * x);
                    double xn = dF > 0 ? x - Fx / dF : 0.5 * (lo + hi);
                    if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
                    if (fabs(xn - x) < 1e-15) { x = xn; break; }
                    x = xn;
                }
                const double E = x * wmax;                                      // units of m_e c^2
                gs = fmax(E, 1.0);
                us = sqrt(gs * gs - 1.0);
                // direction: cos(theta) to the muon spin with dN ~ 1 + A c, A = asym P (2x - 1) / (3 - 2x)
                double ex = 0, ey = 0, ez = 1, Pm = 0;
                if (R0) {
                    Pm = sqrt(R0[p] * R0[p] + R1[p] * R1[p] + R2[p] * R2[p]);
                    if (Pm > 0) { ex = R0[p] / Pm; ey = R1[p] / Pm; ez = R2[p] / Pm; }
                }
                const double A = fmin(1.0, fmax(-1.0, asym * fmin(Pm, 1.0) * (2.0 * x - 1.0) / (3.0 - 2.0 * x)));
                // inverse of G(c) = [(c + 1) + A (c^2 - 1) / 2] / 2 = r1
                const double ct = fabs(A) < 1e-12 ? 2.0 * r1 - 1.0
                                                  : fmin(1.0, fmax(-1.0, (-1.0 + sqrt(fmax(0.0, 1.0 - 2.0 * A * (1.0 - 0.5 * A - 2.0 * r1)))) / A));
                const double st = sqrt(fmax(0.0, 1.0 - ct * ct));
                // an orthonormal pair (f, g) perpendicular to the spin axis e
                double fx, fy, fz;
                if (fabs(ez) < 0.9) { fx = -ey; fy = ex; fz = 0; } else { fx = 0; fy = -ez; fz = ey; }
                const double fn = sqrt(fx * fx + fy * fy + fz * fz);
                fx /= fn; fy /= fn; fz /= fn;
                const double gx = ey * fz - ez * fy, gy = ez * fx - ex * fz, gz = ex * fy - ey * fx;
                const double cp = cos(ph), sp_ = sin(ph);
                nx = ct * ex + st * (cp * fx + sp_ * gx);
                ny = ct * ey + st * (cp * fy + sp_ * gy);
                nz = ct * ez + st * (cp * fz + sp_ * gz);
            }
            const double ax = us * nx, ay = us * ny, az = us * nz;              // product u* (units of its mass times c)
            const double vx = UX[p], vy = UY[p], vz = UZ[p];                    // parent u (units of its mass times c) = gamma beta
            const double gp = sqrt(1.0 + vx * vx + vy * vy + vz * vz);
            const double d = vx * ax + vy * ay + vz * az;
            const double f = d / (gp + 1.0) + gs;                               // boost: u = u* + (u_p.u* / (g_p + 1) + g*) u_p
            const double ux = ax + f * vx, uy = ay + f * vy, uz = az + f * vz;
            MX[q] = X[p]; MY[q] = Y[p]; MZ[q] = Z[p]; MW[q] = W[p];
            MUX[q] = ux; MUY[q] = uy; MUZ[q] = uz;
            if (MID) MID[q] = ID[p];
            if (S0) {
                // rest-frame spin s* = hel n in the muon frame reached from the pion frame: the spin 4-vector
                // (u*.s*, s* + (u*.s*) u* / (g* + 1)), boosted with the pion, and s = a - a^0 u / (g + 1)
                const double sx = hel * nx, sy = hel * ny, sz = hel * nz;
                const double a0 = ax * sx + ay * sy + az * sz;
                const double c0 = a0 / (gs + 1.0);
                const double bx = sx + c0 * ax, by = sy + c0 * ay, bz = sz + c0 * az;
                const double vb = vx * bx + vy * by + vz * bz;
                const double e = vb / (gp + 1.0) + a0;
                const double A0 = gp * a0 + vb;
                const double Ax = bx + e * vx, Ay = by + e * vy, Az = bz + e * vz;
                const double g = gp * gs + d;
                const double c1 = A0 / (g + 1.0);
                S0[q] = Ax - c1 * ux; S1[q] = Ay - c1 * uy; S2[q] = Az - c1 * uz;
            }
        });
    }
    return remove_flagged(sp);
}

namespace {
class DecayOp : public Operator {
public:
    const char* name() const override { return "decay"; }
    Stage stage() const override { return Stage::Ionize; }
    void setup(Simulation& s) override {
        auto D = std::make_shared<Decay>();
        for (size_t i = 0; i < s.cfg.species.size(); ++i)
            if (s.cfg.species[i].decay) { D->sp.push_back(int(i)); D->prod.push_back(s.cfg.species[i].decay_products); }
        D->removed.assign(D->sp.size(), 0.0);
        D->wremoved.assign(D->sp.size(), 0.0);
        s.decay = D;
    }
    void apply(Simulation& s) override {
        Decay& D = *s.decay;
        std::vector<long> n0(D.sp.size());           // the muons a pion makes in this step decay from the next step on
        for (size_t k = 0; k < D.sp.size(); ++k) n0[k] = long(s.species[size_t(D.sp[k])].size());
        for (size_t k = 0; k < D.sp.size(); ++k) {
            const size_t i = size_t(D.sp[k]);
            DecayProducts P;
            if (D.prod[k] >= 0) {
                const size_t j = size_t(D.prod[k]);
                const std::string& pt = s.cfg.species[i].particle;
                P = pt == "muon+" || pt == "muon-" ? decay_products_muon(s.species[i].m, s.species[j].m, s.species[i].q, &s.species[j])
                                                   : decay_products_of(s.species[i].m, s.species[j].m, s.species[j].q, &s.species[j]);
            }
            double w = 0;
            const long r = decay_species(s.species[i], s.dom.dt(), s.cfg.species[i].lifetime, decay_key(s.cfg.seed, s.istep, i), w,
                                         n0[k], D.prod[k] >= 0 ? &P : nullptr);
            D.removed[k] += double(r);
            D.wremoved[k] += w;
        }
    }
};
}  // namespace

std::unique_ptr<Operator> make_decay_operator() { return std::make_unique<DecayOp>(); }

void decay_diagnostics(Simulation& s, bool root) {
    if (!s.decay) return;
    Decay& D = *s.decay;
    std::vector<double> v;
    for (size_t k = 0; k < D.sp.size(); ++k) {
        const Species& sp = s.species[size_t(D.sp[k])];
        const double* W = sp.ptr<double>(Species::W);
        v.push_back(D.removed[k]);
        v.push_back(D.wremoved[k]);
        v.push_back(par_sum(long(sp.size()), [=] HD(long p) { return W[p]; }));
    }
    s.comm.allreduce_sum(v.data(), int(v.size()));
    if (!root) return;
    if (!D.f) {
        bool fresh;
        D.f = open_log(s.cfg.dir + "/decay.txt", s.restart_step, fresh);
        if (fresh) {
            std::fprintf(D.f, "# step  t");
            for (int i : D.sp) {
                const char* nm = s.cfg.species[size_t(i)].name.c_str();
                std::fprintf(D.f, "  decayed_%s  decayed_weight_%s  weight_%s", nm, nm, nm);
            }
            std::fprintf(D.f, "   (macro-particles and sums of weights; decayed: since the start of this run");
            for (size_t k = 0; k < D.sp.size(); ++k)
                if (D.prod[k] >= 0)
                    std::fprintf(D.f, "; %s -> %s: converted one to one", s.cfg.species[size_t(D.sp[k])].name.c_str(),
                                 s.cfg.species[size_t(D.prod[k])].name.c_str());
            std::fprintf(D.f, ")\n");
        }
    }
    std::fprintf(D.f, "%ld %.6e", s.istep, s.t);
    for (size_t q = 0; q < v.size(); q += 3) std::fprintf(D.f, " %.0f %.10e %.10e", v[q], v[q + 1], v[q + 2]);
    std::fprintf(D.f, "\n");
    std::fflush(D.f);
}

void decay_summary(FILE* f, const Config& c) {
    const double ck0 = 299792458.0 * 2 * M_PI / c.lambda0;   // 1 / omega0 per second
    for (const SpeciesConfig& sc : c.species) {
        if (sc.particle.empty() && !(sc.lifetime > 0)) continue;
        std::fprintf(f, "  species %s: %s", sc.name.c_str(), sc.particle.empty() ? "general particle" : sc.particle.c_str());
        if (!sc.created_by.empty()) std::fprintf(f, " (created empty for the decay products of %s)", sc.created_by.c_str());
        if (!sc.file.path.empty() && !sc.file.gen.on && sc.particle.empty()) std::fprintf(f, ", charge and mass from the file");
        else std::fprintf(f, ", charge %.10g e, mass %.10g m_e", sc.q, sc.m);
        if (sc.lifetime > 0)
            std::fprintf(f, ", proper lifetime %.8g s, decay %s", sc.lifetime / ck0,
                         sc.decay ? "on (probability 1 - exp(-dt / (gamma tau)) per step)" : "off");
        if (sc.decay && sc.decay_products >= 0)
            std::fprintf(f, ", products: pi -> mu nu, each decayed macro-particle becomes a muon of species %s (decision 136)",
                         c.species[size_t(sc.decay_products)].name.c_str());
        else if (sc.decay) std::fprintf(f, ", no products (removed)");
        std::fprintf(f, " (decision 135)\n");
    }
}
