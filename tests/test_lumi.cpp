// Colliding beams: luminosity (docs/specs/luminosity.md) and the slice-neutral box (numerics.slice_neutral, decision 126).
#include <cmath>
#include <cstdio>
#include <random>
#include "common.hpp"
#include "lumi.hpp"
#include "sim.hpp"
#ifdef RIP_HDF5
#include "h5.hpp"
#endif

// L1. Pairs of one bin, exactly: two particles of beam a against three of beam b in the same bin, one of b in another
//     bin. Sum w w F and the E_cm bins against a direct computation (F = sqrt(|b1 - b2|^2 - |b1 x b2|^2)).
static void lumi_exact() {
    LumiParticles a, b;
    auto add = [](LumiParticles& p, double x, double y, double z, double ux, double uy, double uz, double w) {
        p.x.push_back(x); p.y.push_back(y); p.z.push_back(z); p.ux.push_back(ux); p.uy.push_back(uy); p.uz.push_back(uz);
        p.w.push_back(w);
    };
    add(a, 0.1, 0.2, 0.3, 1e4, 3, -2, 1.5);
    add(a, 0.9, 0.7, 0.1, 2e4, 0, 5, 0.5);
    add(b, 0.5, 0.5, 0.5, -1e4, 1, 1, 2.0);
    add(b, 0.2, 0.9, 0.9, -5e3, -4, 0, 1.0);
    add(b, 0.3, 0.3, 0.3, 30, 20, 0, 3.0);          // not ultrarelativistic, oblique
    add(b, 1.5, 0.5, 0.5, -1e4, 0, 0, 7.0);          // another bin along x: no pair
    const double bin[3] = {1, 1, 1};
    const double e0 = 2 * std::sqrt(2e4 * 1e4);       // the largest E_cm of the pairs: all inside the histogram [0, 1.05 E0)
    std::vector<double> hist(105, 0.0);
    const LumiStep r = lumi_pairs(a, b, bin, e0, hist);
    double L = 0, L99 = 0, H = 0;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j) {
            const double gi = std::sqrt(1 + a.ux[i] * a.ux[i] + a.uy[i] * a.uy[i] + a.uz[i] * a.uz[i]);
            const double gj = std::sqrt(1 + b.ux[j] * b.ux[j] + b.uy[j] * b.uy[j] + b.uz[j] * b.uz[j]);
            const double v1[3] = {a.ux[i] / gi, a.uy[i] / gi, a.uz[i] / gi}, v2[3] = {b.ux[j] / gj, b.uy[j] / gj, b.uz[j] / gj};
            const double d2 = (v1[0] - v2[0]) * (v1[0] - v2[0]) + (v1[1] - v2[1]) * (v1[1] - v2[1]) + (v1[2] - v2[2]) * (v1[2] - v2[2]);
            const double c[3] = {v1[1] * v2[2] - v1[2] * v2[1], v1[2] * v2[0] - v1[0] * v2[2], v1[0] * v2[1] - v1[1] * v2[0]};
            const double F = std::sqrt(d2 - (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]));
            // E_cm from the four-momenta directly: (gi + gj)^2 - |ui + uj|^2
            const double sx = a.ux[i] + b.ux[j], sy = a.uy[i] + b.uy[j], sz = a.uz[i] + b.uz[j];
            const double ecm = std::sqrt((gi + gj) * (gi + gj) - (sx * sx + sy * sy + sz * sz));
            L += a.w[i] * b.w[j] * F;
            if (ecm / e0 > 0.99) L99 += a.w[i] * b.w[j] * F;
        }
    for (double h : hist) H += h;
    const double err = std::abs(r.L - L) / L;
    check("luminosity L1: pairs of one bin = direct sum (flux factor, E_cm > 0.99 E0, histogram)",
          err < 1e-12 && std::abs(r.L99 - L99) <= 1e-12 * L && r.pairs == 6 && std::abs(H - r.L) < 1e-12 * L && L99 > 0 && L99 < L,
          fmt("L %.15g vs %.15g", r.L, L) + fmt(", L99 %.6g vs %.6g", r.L99, L99) + fmt(", pairs %.0f", r.pairs));
}

// L2. Two rigid Gaussian bunches (sigma_x 1, sigma_y 0.5, sigma_z 0.2; N1 = N2 = 1) colliding head-on at c, moved
//     ballistically by c dt per step: sum over the steps of the pair sums x dt / V_bin = the overlap integral
//     2 c int n1 n2 dV dt = N1 N2 / (4 pi sigma_y sigma_z) (no hourglass: no transverse motion). Monte Carlo, 2e5 each.
static void lumi_gauss() {
    const int n = 200000;
    const double sx = 1, sy = 0.5, sz = 0.2, dt = 0.05;
    std::mt19937_64 rng(7);
    std::normal_distribution<double> g(0, 1);
    LumiParticles a, b;
    for (LumiParticles* p : {&a, &b})
        for (int q = 0; q < n; ++q) {
            p->x.push_back(sx * g(rng) + (p == &a ? -6 : 6)); p->y.push_back(sy * g(rng)); p->z.push_back(sz * g(rng));
            p->ux.push_back(p == &a ? 1e6 : -1e6); p->uy.push_back(0); p->uz.push_back(0); p->w.push_back(1.0 / n);
        }
    const double bin[3] = {0.1, sy / 6, sz / 6};
    std::vector<double> hist(105, 0.0);
    double L = 0;
    for (int s = 0; s < int(12 / dt); ++s) {
        for (int q = 0; q < n; ++q) { a.x[size_t(q)] += dt; b.x[size_t(q)] -= dt; }
        L += lumi_pairs(a, b, bin, 2e6, hist).L * dt / (bin[0] * bin[1] * bin[2]);
    }
    const double ref = 1 / (4 * M_PI * sy * sz);
    check("luminosity L2: rigid Gaussian bunches = N1 N2 / (4 pi sigma_y sigma_z) to 2 %", std::abs(L / ref - 1) < 0.02,
          fmt("L / ref = %.4f", L / ref));
}

// L3. numerics.slice_neutral: a beam moving along -x (u = -50, iRIP, open x, periodic y, z) with self_field. The init puts
//     no field ahead of it (left), the near field is steady (moved by -n cells), the slice-mean Ex stays 0 (it grows
//     without slice_neutral: the sheet field), and the Gauss law holds up to the slice-mean charge (the background).
static void lumi_slice_neutral(Comm& comm) {
    double mean_ex[2] = {0, 0};
    for (int sn : {1, 0}) {
        Config c;
        c.N[0] = 128; c.N[1] = 32; c.N[2] = 32;
        c.h[0] = 0.1; c.h[1] = 0.25; c.h[2] = 0.25;
        c.periodic[0] = false;
        c.solver = Solver::IRip;
        c.slice_neutral = sn;
        SpeciesConfig bm;
        bm.name = "beam"; bm.q = -1; bm.m = 1; bm.density = 0.01;
        bm.ppc[0] = 1; bm.ppc[1] = 2; bm.ppc[2] = 2;
        for (int a = 0; a < 3; ++a) { bm.rmin[a] = -1e300; bm.rmax[a] = 1e300; }
        bm.u0[0] = -50;
        bm.density_fn = Expr("(sqrt((y-4)^2 + (z-4)^2) < 2.4) * gauss(x - 9.5, 0.5) * gauss(sqrt((y-4)^2 + (z-4)^2), 0.6)",
                             {"x", "y", "z"}, nullptr);
        bm.self_field = true;
        c.species.push_back(bm);
        c.t_end = 40 * c.h[0];
        c.check();
        Simulation sim(c, comm);
        sim.init();
        const std::vector<double> e0 = sim.fields->ey.host(), ex0 = sim.fields->ex.host();
        double ahead = 0, m0 = 0;
        const int i0 = 95;                                  // beam centre at x = 9.5
        for (int k = 0; k < 32; ++k)
            for (int j = 0; j < 32; ++j) {
                for (int i = 0; i < 60; ++i) ahead = std::max(ahead, std::abs(ex0[sim.fields->ex.idx(i, j, k)]));
                for (int i = i0 - 8; i <= i0 + 8; ++i) m0 = std::max(m0, std::abs(e0[sim.fields->ey.idx(i, j, k)]));
            }
        while (!sim.finished()) sim.step();
        const int n = int(sim.istep);
        const std::vector<double> e = sim.fields->ey.host(), ex = sim.fields->ex.host();
        double d = 0, me = 0;
        for (int i = 0; i < 128; ++i) {
            double s = 0;
            for (int k = 0; k < 32; ++k)
                for (int j = 0; j < 32; ++j) s += ex[sim.fields->ex.idx(i, j, k)];
            me = std::max(me, std::abs(s / 1024));
        }
        for (int k = 0; k < 32; ++k)
            for (int j = 0; j < 32; ++j)
                for (int i = i0 - 8; i <= i0 + 8; ++i)
                    d = std::max(d, std::abs(e[sim.fields->ey.idx(i - n, j, k)] - e0[sim.fields->ey.idx(i, j, k)]));
        mean_ex[sn] = me / m0;
        if (!sn) {
            check("self_field: beam along -x, no Ex ahead of it (left) at the init", ahead < 1e-6 * m0, fmt("max|Ex| ahead / max Ey %.1e", ahead / m0));
            continue;
        }
        sim.compute_rho();                                  // Gauss residual minus its slice mean (the background)
        Field res(sim.dom);
        sim.fields->gauss_residual(res);
        H R(res), Q(sim.fields->rho);
        double g = 0, r = 0;
        for (int i = 0; i < 128; ++i) {
            double s = 0;
            for (int k = 0; k < 32; ++k)
                for (int j = 0; j < 32; ++j) s += R(i, j, k);
            for (int k = 0; k < 32; ++k)
                for (int j = 0; j < 32; ++j) { g = std::max(g, std::abs(R(i, j, k) - s / 1024)); r = std::max(r, std::abs(Q(i, j, k))); }
        }
        check("slice_neutral L3: beam along -x, no field ahead, near field steady, slice-mean Ex 0, Gauss up to the background",
              ahead < 1e-6 * m0 && d < 2e-2 * m0 && me < 1e-12 * m0 && g < 1e-10 * r,
              fmt("ahead %.1e, near-field change %.1e", ahead / m0, d / m0) + fmt(", slice-mean Ex %.1e, Gauss %.1e (of max field / rho)", me / m0, g / r));
    }
    check("slice_neutral L3: without it the slice-mean Ex (sheet field) is there", mean_ex[0] > 1e-3,
          fmt("slice-mean Ex / max Ey %.2e", mean_ex[0]));
}


// L4. numerics.reach_perp: iRIP with h_perp = c dt / 10 (the guards would need 10 cells of move). With reach_perp = 2 a species
//     moving 9.8 cells per step along y is removed in its first step, one moving 0.2 cells per step (u_x = 50, u_y = 0.1)
//     is kept; without the cap both are kept (guards of 12 cells).
static void lumi_reach(Comm& comm) {
    double kept[2][2], rc[2][2], rw[2][2], w0[2][2];
    for (int cap = 0; cap < 2; ++cap) {
        Config c;
        c.N[0] = 64; c.N[1] = 32; c.N[2] = 32;
        c.h[0] = 0.1; c.h[1] = 0.01; c.h[2] = 0.01;
        c.periodic[0] = false;
        c.solver = Solver::IRip;
        c.reach_perp = cap ? 2 : 0;
        const double u[2][2] = {{0, 5}, {50, 0.1}};
        const char* nm[2] = {"fast", "slow"};
        for (int s = 0; s < 2; ++s) {
            SpeciesConfig b;
            b.name = nm[s]; b.q = -1; b.m = 1; b.density = 1e-6;
            b.ppc[0] = 1; b.ppc[1] = 1; b.ppc[2] = 1;
            for (int a = 0; a < 3; ++a) { b.rmin[a] = -1e300; b.rmax[a] = 1e300; }
            b.rmin[0] = 2.0; b.rmax[0] = 4.0;
            b.u0[0] = u[s][0]; b.u0[1] = u[s][1];
            c.species.push_back(b);
        }
        c.t_end = 3 * c.h[0];
        c.check();
        Simulation sim(c, comm);
        sim.init();
        double n0[2] = {double(sim.species[0].size()), double(sim.species[1].size())};
        comm.allreduce_sum(n0, 2);
        double ws[2] = {0, 0};
        for (int s = 0; s < 2; ++s) { const std::vector<double> w = sim.species[size_t(s)].get(Species::W); for (double x : w) ws[s] += x; }
        comm.allreduce_sum(ws, 2);
        while (!sim.finished()) sim.step();
        double n1[2] = {double(sim.species[0].size()), double(sim.species[1].size())};
        comm.allreduce_sum(n1, 2);
        for (int s = 0; s < 2; ++s) kept[cap][s] = n1[s] / n0[s];
        double r[4] = {sim.species[0].reach_count, sim.species[1].reach_count, sim.species[0].reach_weight, sim.species[1].reach_weight};
        comm.allreduce_sum(r, 4);
        for (int s = 0; s < 2; ++s) { rc[cap][s] = r[s] / n0[s]; rw[cap][s] = r[2 + s]; w0[cap][s] = ws[s]; }
    }
    check("reach_perp L4: a particle moving more than reach_perp cells along y per step is removed, slower ones kept",
          kept[1][0] == 0 && kept[1][1] == 1 && kept[0][0] == 1 && kept[0][1] == 1,
          fmt("kept with the cap: fast %.3f, slow %.3f", kept[1][0], kept[1][1]) + fmt("; without: %.3f, %.3f", kept[0][0], kept[0][1]));
    // decision 128: the removed macro-particles are counted per species (reach_report prints them at the end of a run)
    check("reach_perp L4b: the removed macro-particles and their weight are counted per species (Species::reach_count, reach_weight)",
          rc[1][0] == 1 && std::abs(rw[1][0] / w0[1][0] - 1) < 1e-12 && rc[1][1] == 0 && rw[1][1] == 0 && rc[0][0] == 0 && rc[0][1] == 0,
          fmt("with the cap: fast %.3f of the macro-particles", rc[1][0]) + fmt(" and %.6f of the weight counted, slow %.3f", rw[1][0] / w0[1][0], rc[1][1]) +
              fmt("; without the cap: %.3f, %.3f", rc[0][0], rc[0][1]));
}

// L5. The periodic wrap of migrate for moves longer than the box (decision 126): photons crossing the periodic z box
//     1.6 times per step (h_z = c dt / 100, L_z = 32 h_z) stay inside [0, L_z) and none is lost.
static void lumi_wrap(Comm& comm) {
    const char* text = "grid {\n lambda0 = 1 um\n nx = 16\n ny = 8\n nz = 32\n dx = 0.1 um\n dy = 0.01 um\n dz = 0.001 um\n"
                       " boundary_x = open\n t_end = 1 fs\n}\nnumerics {\n solver = irip\n reach_perp = 2\n}\n"
                       "species e {\n charge = -1\n mass = 1\n density = 0\n}\nspecies ph {\n kind = photon\n}\n"
                       "qed {\n species = e\n photons = ph\n}\n";
    const char* path = "lumi_wrap_tmp.deck";
    if (comm.rank == 0)
        if (FILE* f = std::fopen(path, "w")) { std::fputs(text, f); std::fclose(f); }
    comm.barrier();
    Config c = Config::from_deck(Deck::read(path));
    Simulation sim(c, comm);
    sim.init();
    size_t ip = 0;
    for (size_t i = 0; i < sim.species.size(); ++i) if (sim.species[i].name == "ph") ip = i;
    const int n = 64;
    std::vector<double> h[Species::NC];
    const double Lz = sim.dom.L(2);
    for (int q = 0; q < n; ++q) {
        h[Species::X].push_back(0.5 * sim.dom.L(0)); h[Species::Y].push_back(0.5 * sim.dom.L(1));
        h[Species::Z].push_back((q + 0.5) / n * Lz);
        h[Species::UX].push_back(10); h[Species::UY].push_back(0); h[Species::UZ].push_back(q % 2 ? 6 : -6);
        h[Species::W].push_back(1);
    }
    if (comm.rank == 0) sim.species[ip].append(h);
    while (!sim.finished()) sim.step();
    const std::vector<double> z = sim.species[ip].get(Species::Z);
    double out = 0, cnt = double(z.size());
    for (double v : z) if (!(v >= 0 && v < Lz)) out += 1;
    comm.allreduce_sum(&out, 1);
    comm.allreduce_sum(&cnt, 1);
    if (comm.rank == 0) std::remove(path);
    check("periodic wrap L5: photons crossing the z box 1.6 times per step stay inside it", out == 0 && cnt == n,
          fmt("%.0f photons, %.0f outside [0, L_z)", cnt, out));
}
// L6. numerics.beam_split (decision 126). (a) Two ballistic beams (no push) (u = +50 at x = 4, u = -50 at x = 9.5, iRIP, open x, periodic
//     y, z, slice_neutral) cross: the sum of the two field sets equals the field of the plain run (one set, the same ballistic
//     currents) to round-off: the solver is linear. (b) A lone beam (u = +50, not rigid) with the split feels no field (its own
//     set is not gathered): its momenta stay exactly; without the split its own (numerical) field changes them.
static Config split_case(bool split, bool two, bool rigid) {
    Config c;
    c.N[0] = 128; c.N[1] = 32; c.N[2] = 32;
    c.h[0] = 0.1; c.h[1] = 0.25; c.h[2] = 0.25;
    c.periodic[0] = false;
    c.solver = Solver::IRip;
    c.slice_neutral = true;
    c.beam_split = split;
    c.t_end = 30 * c.h[0];
    for (int s = 0; s < (two ? 2 : 1); ++s) {
        SpeciesConfig bm;
        bm.name = s ? "b" : "a"; bm.q = s ? 1 : -1; bm.m = 1; bm.density = 0.01;
        bm.ppc[0] = 1; bm.ppc[1] = 2; bm.ppc[2] = 2;
        for (int a = 0; a < 3; ++a) { bm.rmin[a] = -1e300; bm.rmax[a] = 1e300; }
        bm.u0[0] = s ? -50 : 50;
        bm.density_fn = Expr(std::string("(sqrt((y-4)^2 + (z-4)^2) < 2.4) * gauss(x - ") + (s ? "9.5" : "4") +
                             ", 0.5) * gauss(sqrt((y-4)^2 + (z-4)^2), 0.6)", {"x", "y", "z"}, nullptr);
        bm.self_field = true;
        c.species.push_back(bm);
    }
    if (rigid) c.pusher = Pusher::None;   // exactly ballistic (rigid_until still moves with the pushed momentum once per step)
    c.check();
    return c;
}

static void lumi_split(Comm& comm) {
    std::vector<double> f[2][3], g[2][3];
    for (int sp = 0; sp < 2; ++sp) {
        Simulation sim(split_case(sp, true, true), comm);
        sim.init();
        g[sp][0] = sim.fields->ey.host(); g[sp][1] = sim.fields->bz.host(); g[sp][2] = sim.fields->ex.host();
        while (!sim.finished()) sim.step();
        f[sp][0] = sim.fields->ey.host(); f[sp][1] = sim.fields->bz.host(); f[sp][2] = sim.fields->ex.host();
    }
    double d = 0, m = 0, di = 0;
    for (int c = 0; c < 3; ++c)
        for (size_t q = 0; q < f[0][c].size(); ++q) {
            d = std::max(d, std::abs(f[1][c][q] - f[0][c][q])); m = std::max(m, std::abs(f[0][c][q]));
            di = std::max(di, std::abs(g[1][c][q] - g[0][c][q]));
        }
    check("beam_split L6a: crossing ballistic beams, the sum of the two field sets = the plain field (linearity)", d < 1e-10 * m,
          fmt("max |difference| / max field %.1e after the steps", d / m) + fmt(", %.1e after the init", di / m));
    double du[2] = {0, 0};
    for (int sp = 0; sp < 2; ++sp) {
        Simulation sim(split_case(sp, false, false), comm);
        sim.init();
        const std::vector<double> u0 = sim.species[0].get(Species::UX), v0 = sim.species[0].get(Species::UY);
        while (!sim.finished()) sim.step();
        const std::vector<double> u1 = sim.species[0].get(Species::UX), v1 = sim.species[0].get(Species::UY);
        for (size_t q = 0; q < u0.size() && q < u1.size(); ++q)
            du[sp] = std::max(du[sp], std::max(std::abs(u1[q] - u0[q]), std::abs(v1[q] - v0[q])));
        du[sp] = comm.allreduce_max(du[sp]);
    }
    check("beam_split L6b: a lone beam feels no field with the split (momenta exact), it does without", du[1] == 0 && du[0] > 0,
          fmt("max |du| split %.1e, plain %.1e", du[1], du[0]));
    // (c) the split by species: slow probes (pair-like, u = (10, 1, 0), weight 1e-20, in the rest set) flying next to the lone
    //     beam feel its field as in the plain run (a split by direction would hide it from them: they move along +x like the beam)
    double kick[2][4];
    for (int sp = 0; sp < 2; ++sp) {
        Config c = split_case(sp, false, false);
        SpeciesConfig pr;
        pr.name = "probe"; pr.q = -1; pr.m = 1; pr.density = 0;
        c.species.push_back(pr);
        c.check();
        Simulation sim(c, comm);
        sim.init();
        std::vector<double> h[Species::NC];
        for (int q = 0; q < 2; ++q) {
            h[Species::X].push_back(4); h[Species::Y].push_back(q ? 4 : 5); h[Species::Z].push_back(q ? 5.2 : 4);
            h[Species::UX].push_back(10); h[Species::UY].push_back(1); h[Species::UZ].push_back(0);
            h[Species::W].push_back(1e-20);
        }
        if (comm.rank == 0) sim.species[1].append(h);
        while (!sim.finished()) sim.step();
        const std::vector<double> uy = sim.species[1].get(Species::UY), uz = sim.species[1].get(Species::UZ);
        for (int q = 0; q < 2; ++q) { kick[sp][2 * q] = q < int(uy.size()) ? uy[size_t(q)] - 1 : 0; kick[sp][2 * q + 1] = q < int(uz.size()) ? uz[size_t(q)] : 0; }
    }
    double dk = 0, mk = 0;
    for (int q = 0; q < 4; ++q) { dk = std::max(dk, std::abs(kick[1][q] - kick[0][q])); mk = std::max(mk, std::abs(kick[0][q])); }
    check("beam_split L6c: slow probes (gamma 10, 0.1 rad) next to a lone beam feel its field as in the plain run (split by species)",
          mk > 0 && dk < 1e-4 * mk, fmt("max |kick difference| / max kick %.1e (max kick %.2e)", dk / mk, mk));
}

#ifdef RIP_HDF5
// L6d. Beams from files (species key file, u0 not in the deck: the file sets it when loaded). The particles of the two crossing
//      beams of L6 (pushed) are written as openPMD files and read back; with beam_split each beam must land in the set of its
//      direction (fixed at load_species, after u0 is known) and feel the other: the momenta after the run = those of the deck
//      run. (The first species split fixed the sets in the constructor from the deck's u0 = 0: both beams in set 0, each blind
//      to the other.)
static void lumi_split_file(Comm& comm) {
    const double QE = 1.602176634e-19, ME = 9.1093837015e-31, CL = 299792458.0;
    Config ref = split_case(true, true, false);
    const double k0 = 2 * M_PI / ref.lambda0, w0 = CL * k0, nc = 8.8541878128e-12 * ME * w0 * w0 / (QE * QE);
    double mom[2][2][3];                               // [run][species]: sum w u_x, sum w (u_y^2 + u_z^2), sum w
    std::vector<double> P[2][Species::NC];
    for (int run = 0; run < 2; ++run) {
        Config c = ref;
        if (run == 1)
            for (int s = 0; s < 2; ++s) {
                SpeciesConfig& b = c.species[size_t(s)];
                const std::vector<double>& X = P[s][Species::X];
                double W = 0, xc = 0;
                for (size_t p = 0; p < X.size(); ++p) { W += P[s][Species::W][p]; xc += P[s][Species::W][p] * X[p]; }
                b.density = 0; b.density_fn = Expr(); b.u0[0] = 0;
                b.file.path = std::string("test_lumi_beam") + (s ? "b" : "a") + ".h5";
                b.file.x_center = xc / W;
            }
        c.check();
        Simulation sim(c, comm);
        sim.init();
        if (run == 0)
            for (int s = 0; s < 2; ++s) {
                for (int q = 0; q < Species::NC; ++q) P[s][q] = sim.species[size_t(s)].get(q);
                const std::vector<double>* v = P[s];
                const size_t n = v[Species::X].size();
                h5::Id f = h5::create_file(std::string("test_lumi_beam") + (s ? "b" : "a") + ".h5");
                h5::attr(f, "openPMD", "1.1.0"); h5::attr(f, "basePath", "/data/%T/"); h5::attr(f, "particlesPath", "particles/");
                h5::attr(f, "meshesPath", "meshes/");
                const std::string g = "/data/0/particles/beam/";
                auto ds = [&](const std::string& p, const std::vector<double>& x, double unit) {
                    h5::Id grp = h5::group(f, p.substr(0, p.rfind('/')));
                    h5::Id d = h5::dataset<double>(grp, p.substr(p.rfind('/') + 1), {hsize_t(n)});
                    h5::write<double>(d, x.data(), {0}, {hsize_t(n)});
                    h5::attr<double>(d, "unitSI", unit);
                };
                auto cst = [&](const std::string& p, double x, double unit) {
                    h5::Id gr = h5::group(f, p);
                    h5::attr<double>(gr, "value", x); h5::attr<double>(gr, "unitSI", unit);
                    h5::attr<double>(gr, "shape", std::vector<double>{double(n)});
                };
                // the file's z is the code's x, its x, y the code's y, z (beam_import.hpp); weights in real particles
                std::vector<double> w(n), mx(n), my(n), mz(n);
                for (size_t p = 0; p < n; ++p) {
                    w[p] = v[Species::W][p] * nc / (k0 * k0 * k0);
                    mx[p] = v[Species::UY][p] * w[p]; my[p] = v[Species::UZ][p] * w[p]; mz[p] = v[Species::UX][p] * w[p];
                }
                ds(g + "position/x", v[Species::Y], 1 / k0); ds(g + "position/y", v[Species::Z], 1 / k0);
                ds(g + "position/z", v[Species::X], 1 / k0);
                cst(g + "positionOffset/x", 0, 1); cst(g + "positionOffset/y", 0, 1); cst(g + "positionOffset/z", 0, 1);
                ds(g + "momentum/x", mx, ME * CL); ds(g + "momentum/y", my, ME * CL); ds(g + "momentum/z", mz, ME * CL);
                { h5::Id m = h5::open_group(f, g + "momentum"); h5::attr<double>(m, "macroWeighted", 1.0); h5::attr<double>(m, "weightingPower", 1.0); }
                ds(g + "weighting", w, 1);
                cst(g + "charge", s ? QE : -QE, 1); cst(g + "mass", ME, 1);
            }
        while (!sim.finished()) sim.step();
        for (int s = 0; s < 2; ++s) {
            const Species& sp = sim.species[size_t(s)];
            const std::vector<double> UX = sp.get(Species::UX), UY = sp.get(Species::UY), UZ = sp.get(Species::UZ), Wt = sp.get(Species::W);
            double* m = mom[run][s];
            m[0] = m[1] = m[2] = 0;
            for (size_t p = 0; p < UX.size(); ++p) { m[0] += Wt[p] * UX[p]; m[1] += Wt[p] * (UY[p] * UY[p] + UZ[p] * UZ[p]); m[2] += Wt[p]; }
        }
    }
    std::remove("test_lumi_beama.h5"); std::remove("test_lumi_beamb.h5");
    double err = 0, kick = 0;
    for (int s = 0; s < 2; ++s) {
        kick = std::max(kick, mom[0][s][1] / mom[0][s][2]);
        err = std::max(err, std::abs(mom[1][s][1] / mom[1][s][2] / (mom[0][s][1] / mom[0][s][2]) - 1));
        err = std::max(err, std::abs(mom[1][s][0] / mom[1][s][2] - mom[0][s][0] / mom[0][s][2]) / 50);
    }
    check("beam_split L6d: crossing beams from files (u0 from the file) are kicked by each other as with u0 in the deck",
          kick > 0 && err < 1e-8, fmt("max rel. difference of <u_perp^2>, <u_x> %.1e (<u_perp^2> %.2e)", err, kick));
}
#endif

// L7. The near-Nyquist wake of iRIP at c dt k_perp >> 1 (decision 126). A luminal source (u = 1e4) with charge content at
//     k_x h_x ~ pi drives modes whose frequency mismatch vanishes as (k_perp c dt)^2 eps^3 (eps = pi - k_x h_x): a zigzag wake
//     along x far outside the beam. Lone ballistic beam, h_x / h_z = 20, density with a Nyquist modulation
//     (1 + 0.5 sin(pi x / h_x)), Gaussian along x (sigma 5 cells). Reference: the pancake of the continuum, whose field at 4 sigma
//     from the centre is exp(-8) = 3.4e-4 of the peak. With numerics.filter_passes = 2 along x (zero response at k_x h_x = pi,
//     the start-up from the filtered charge) the field beyond 4 sigma stays below 1e-3 of the peak; without it the wake is there.
static double nyquist_tail(Comm& comm, int passes, double& peak) {
    Config c;
    c.N[0] = 128; c.N[1] = 16; c.N[2] = 64;
    c.h[0] = 0.1; c.h[1] = 0.05; c.h[2] = 0.005;
    c.periodic[0] = false;
    c.solver = Solver::IRip;
    c.slice_neutral = true;
    c.beam_split = true;
    c.pusher = Pusher::None;
    c.reach_perp = 2;                                       // guards for the ballistic beam (no transverse motion)
    c.filter_passes = passes; c.filter_xonly = passes > 0;
    c.t_end = 30 * c.h[0];
    SpeciesConfig bm;
    bm.name = "a"; bm.q = -1; bm.m = 1; bm.density = 0.01;
    bm.ppc[0] = 1; bm.ppc[1] = 1; bm.ppc[2] = 1;
    for (int a = 0; a < 3; ++a) { bm.rmin[a] = -1e300; bm.rmax[a] = 1e300; }
    bm.u0[0] = 1e4;
    bm.density_fn = Expr("(1 + 0.5 * sin(pi * x / 0.1)) * gauss(x - 4, 0.5) * gauss(y - 0.4, 0.2) * gauss(z - 0.16, 0.05)",
                         {"x", "y", "z"}, nullptr);
    bm.self_field = true;
    c.species.push_back(bm);
    c.check();
    Simulation sim(c, comm);
    sim.init();
    while (!sim.finished()) sim.step();
    const double xb = 4 + sim.t;                            // the centre now (beta = 1 - 5e-9)
    H Ez(sim.fields->ez);
    double tail = 0;
    peak = 0;
    for (int k = 0; k < 64; ++k)
        for (int j = 0; j < 16; ++j)
            for (int i = 0; i < 128; ++i) {
                const double v = std::abs(Ez(i, j, k));
                peak = std::max(peak, v);
                if (std::abs((i + 0.5) * c.h[0] - xb) > 2.0) tail = std::max(tail, v);
            }
    return tail;
}

static void lumi_nyquist(Comm& comm) {
    double p0, p2;
    const double t0 = nyquist_tail(comm, 0, p0), t2 = nyquist_tail(comm, 2, p2);
    check("beam_split L7: the near-Nyquist wake (h_x / h_z = 20) is removed by the binomial x filter: field beyond 4 sigma "
          "< 1e-3 of the peak (pancake 3.4e-4); without the filter it is there",
          t2 < 1e-3 * p2 && t0 > 10 * t2, fmt("beyond 4 sigma / peak: filter 2 %.1e, none %.1e", t2 / p2, t0 / p0));
}

void test_lumi(Comm& comm) {
    if (comm.size == 1) {
        lumi_exact();
        lumi_gauss();
        lumi_slice_neutral(comm);
        lumi_reach(comm);
        lumi_wrap(comm);
        lumi_split(comm);
#ifdef RIP_HDF5
        lumi_split_file(comm);
#endif
        lumi_nyquist(comm);
    }
}
