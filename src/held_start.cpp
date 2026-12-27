// Held start (plasma_state.hold; docs/specs/plasma_state.md "Held start"). A run from a plasma state file starts without light in
// the plasma: until the light has reached n_c the plasma there cools by heat flow and is not heated. With hold = T the run starts with
// the whole plasma of the file (above min_density) as markers at rest that carry the Drude medium of iRIP, density and collision
// frequency of the file; no particles, no marker steps, no heating. The laser enters with the intensity of the cut and builds up
// the standing wave of this plasma. At t = T:
//   1. the drift of the medium's electrons, u = -J / wp^2 (charge -1), is taken from the grid,
//   2. the markers are set up again, above the switch density only; the medium keeps the part of J that belongs to its new wp^2,
//   3. the particles below the switch are loaded from the file, and the electrons get u at their position,
// so that the current is the same before and after, up to the interpolation. The table time of the laser starts at T.
// s polarization in cartesian2d only: E, J, P point along the ignorable axis z, so div J = 0 and no charge is left behind.
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include "sim.hpp"
#include "tiles.hpp"

void plasma_state_check_hold(const Config& c) {
    const PlasmaStateConfig& P = c.pstate;
    if (P.hold == 0) return;
    auto bad = [](const std::string& w) { throw std::runtime_error("plasma_state.hold: " + w + " (docs/specs/plasma_state.md)"); };
    if (!(P.hold > 0)) bad("a time > 0");
    if (!c.flat) bad("geometry = cartesian2d only");
    if (!c.hybrid.on || c.hybrid.pstate.empty()) bad("needs the block hybrid with plasma_state (the held plasma is its medium)");
    if (!c.mover_implicit) bad("needs numerics.mover = implicit");
    for (const SpeciesConfig& s : c.species)
        if (s.pstate.empty()) bad("species " + s.name + ": all species from the plasma state file");
    bool any = false;
    for (const LaserConfig& L : c.all_lasers()) {
        if (!L.enabled) continue;
        any = true;
        if (!L.nenv) bad("lasers with envelope = plasma_state only");
        if (L.pol != 'z') bad("polarization = z only (along the ignorable axis; otherwise the light leaves charge at the critical surface)");
    }
    if (!any || !c.file_lasers.empty()) bad("needs a laser with envelope = plasma_state (and no laser file)");
    if (P.hold >= c.t_end) bad("shorter than grid.t_end");
}

namespace {
class HeldStart : public Operator {
public:
    const char* name() const override { return "held_start"; }
    Stage stage() const override { return Stage::Inject; }
    void apply(Simulation& s) override {
        if (!s.held) return;
        const double T = s.cfg.pstate.hold, half = 0.5 * s.dom.dt();
        for (int k = 0; k < 3; ++k)                    // the heat rate over the last three laser periods: is the wave stationary?
            if (heat_[k] < 0 && s.t >= T - 2 * M_PI * (3 - k) - half) { heat_[k] = s.medium->dissipated; at_[k] = s.t; }
        if (s.t >= T - half) release(s);
    }
private:
    double heat_[3] = {-1, -1, -1}, at_[3] = {0, 0, 0};

    void release(Simulation& s) {
        const Domain& d = s.dom;
        Medium& M = *s.medium;
        const double heat = M.dissipated;
        const std::vector<double> w0 = M.wp2[2].host(), J0 = M.J[2].host();
        Field u, a;                                    // the drift where there is medium, and 1 there (for the edge of the medium)
        u.resize(d); a.resize(d); u.fill(0); a.fill(0);
        std::vector<double> uh = u.host(), ah = a.host();
        for (int j = 0; j < d.n[1]; ++j)
            for (int i = 0; i < d.n[0]; ++i) {
                const size_t q = size_t(u.idx(i, j, 0));
                if (w0[q] > 0) { uh[q] = -J0[q] / w0[q]; ah[q] = 1; }
            }
        u.upload(uh); a.upload(ah);
        s.comm.exchange(d, {&u, &a});
        uh = u.host(); ah = a.host();

        s.held = false;
        s.setup_hybrid();                              // the markers above the switch, wp^2 and nu of them
        const std::vector<double> w1 = M.wp2[2].host();
        std::vector<double> J1 = M.J[2].host(), P1 = M.P[2].host();
        for (size_t q = 0; q < J1.size(); ++q) { J1[q] = w0[q] > 0 && w1[q] > 0 ? J0[q] * (w1[q] / w0[q]) : 0.0; P1[q] = 0; }
        M.J[2].upload(J1);
        M.P[2].upload(P1);                             // along the ignorable axis: no charge, no force
        M.dissipated = 0;                              // the heat of the held time is given to nobody
        M.have_last = false;

        double kick = 0;
        for (size_t i = 0; i < s.species.size(); ++i) {
            s.load_species(i);
            Species& sp = s.species[i];
            if (s.cfg.species[i].pstate == "electrons" && sp.size() > 0) {
                const std::vector<double> X = sp.get(Species::X), Y = sp.get(Species::Y);
                std::vector<double> U = sp.get(Species::UZ);
                for (size_t p = 0; p < X.size(); ++p) {   // linear, from the positions of Jz (i + 1/2, j)
                    const double x = (X[p] - d.lo(0)) / d.h[0] - 0.5, y = (Y[p] - d.lo(1)) / d.h[1];
                    const int i0 = int(std::floor(x)), j0 = int(std::floor(y));
                    const double fx = x - i0, fy = y - j0;
                    double su = 0, sa = 0;
                    for (int b = 0; b < 2; ++b)
                        for (int k = 0; k < 2; ++k) {
                            const double w = (k ? fx : 1 - fx) * (b ? fy : 1 - fy);
                            const size_t q = size_t(u.idx(i0 + k, j0 + b, 0));
                            su += w * uh[q]; sa += w * ah[q];
                        }
                    if (sa > 0) { U[p] += su / sa; kick = std::max(kick, std::abs(su / sa)); }
                }
                sp.set(Species::UZ, U);
            }
            if (s.sort_every > 0) sort_by_tile(sp, s.dom, s.tiles);
        }
        plasma_state_finish(s);
        kick = s.comm.allreduce_max(kick);
        const double r0 = (heat_[1] - heat_[0]) / (at_[1] - at_[0]), r1 = (heat_[2] - heat_[1]) / (at_[2] - at_[1]);
        const double dr = r1 > 0 ? r1 / r0 - 1 : 0;
        if (s.comm.rank == 0) {
            std::printf("  held start: released at step %ld, t = %g; heat of the held time (not given to the plasma) %.6e, change of "
                        "its rate over one laser period %.2e; largest quiver velocity of the loaded electrons %.4g c\n", s.istep, s.t, heat, dr, kick);
            if (std::abs(dr) > 0.02)
                std::fprintf(stderr, "warning: plasma_state.hold: the wave is not stationary at the release (its heating changes by %.1f %% "
                                     "per laser period): a longer hold is needed\n", 100 * dr);
        }
    }
};
}  // namespace

std::unique_ptr<Operator> make_held_start_operator() { return std::make_unique<HeldStart>(); }
