// docs/specs/safety.md (decision 148)
#include "safety.hpp"
#include <algorithm>
#include <cmath>
#include "sim.hpp"

namespace {
std::string text(const char* f, double a = 0, double b = 0, double c = 0, double d = 0) {
    char s[900];
    std::snprintf(s, sizeof s, f, a, b, c, d);
    return s;
}
// the largest 1/e field radius of the beam in the run: from the entrance plane to the end of the box (window: to t_end)
double beam_radius_max(const Config& c, double w0, double focus) {
    const double zr = 0.5 * w0 * w0, L = c.window.enabled ? c.N[0] * c.h[0] + c.t_end : std::min(c.t_end, c.N[0] * c.h[0]);
    const double d = std::max(std::abs(focus), std::abs(L - focus));
    return w0 * std::sqrt(1 + (d / zr) * (d / zr));
}
}  // namespace

std::vector<std::string> safety_messages(const Config& c) {
    std::vector<std::string> m;
    // the hybrid medium without resistivity
    if (c.hybrid.on && !c.hybrid.nu_given && c.hybrid.nu == 0 && !c.hybrid.spitzer)
        m.push_back("hybrid.collision_frequency is not given: 0, a dense plasma without resistivity (no collisional absorption, no "
                    "Ohmic heat); set spitzer, lee_more or a number (0 to confirm)");
    if (c.hybrid.on && c.hybrid.motional_off)
        m.push_back("hybrid.motional is off (not yet with the filtered implicit mover or numerics.medium_theta): the field does not pay the "
                    "work of the medium force on the markers and the total energy grows by it (force_work in hybrid.txt)");
    // plasma density of the deck (n q^2 / m, the electrons) and the coldest dense species
    double ne = 0;
    bool hydro = false;
    for (const SpeciesConfig& s : c.species) {
        if (s.photon || !s.mobile || s.self_field) continue;
        if (!s.pstate.empty()) { hydro = true; continue; }     // density and temperature come from the file
        if (s.q < 0) ne += s.density * std::abs(s.q);
    }
    if (c.collisions.empty() && !c.hybrid.on && (ne >= 10 || hydro))
        m.push_back((hydro ? std::string("the plasma of a hydro file") : text("a plasma of %.3g n_c", ne)) +
                    " runs without binary collisions (no collisions block): no collisional absorption, heat conduction or "
                    "electron-ion heating");
    // numerical (grid) heating of the explicit mover: cells much larger than the Debye length in a dense plasma
    if (!c.mover_implicit && !c.boost.on) {
        const int nt = c.rz || c.flat ? 1 : 2;
        double h = c.h[0];
        for (int a = 1; a <= nt; ++a) h = std::max(h, c.h[a]);
        const double lim = c.order == 1 ? 5 : (c.filter_passes > 0 ? 1e300 : (c.order == 2 ? 10 : 20));
        for (const SpeciesConfig& s : c.species) {
            if (s.photon || !s.mobile || s.self_field || !s.pstate.empty() || !(s.density > 0) || s.q == 0) continue;
            const double kp = std::sqrt(s.density * s.q * s.q / s.m);
            if (kp * h < 0.5) continue;                       // dilute: slow
            const double ut = std::max(s.uth[0], std::max(s.uth[1], s.uth[2])), ld = ut / kp;
            if (ld > 0 && h <= lim * ld) continue;
            if (lim > 1e299) continue;
            m.push_back("species " + s.name + text(": the largest cell is %.3g / omega_p", kp * h) +
                        (ld > 0 ? text(" and %.3g Debye lengths", h / ld) : std::string(", the plasma starts cold")) +
                        text(" with numerics.shape = %.0f: the grid heats it (docs/specs/safety.md); use shape 2 or 3 with "
                             "filter_passes = 1, more particles per cell, finer cells, or numerics.mover = implicit", c.order));
        }
    }
    // the laser against reflecting (RZ wall) or periodic sides
    for (const LaserConfig& L : c.all_lasers()) {
        if (!L.enabled || !(L.w0 > 0)) continue;
        if (c.rz) {
            if (c.rz_abs_cells > 0) continue;
            const double R = c.radial_grid().R(), w = beam_radius_max(c, L.w0, L.xf);
            if (w > 2 * R / 3 || ne >= 1 || c.hybrid.on || !c.media.empty())
                m.push_back(text("grid.boundary_r = wall reflects the laser light that reaches r = %.3g (1/k0; beam radius up to %.3g): "
                                 "set boundary_r = absorbing", R, w));
            break;
        }
        std::string sides;
        for (int a = 1; a < (c.flat ? 2 : 3); ++a) {
            const double w0 = a == 1 ? L.w0 : L.w0z;
            if (!(w0 > 0) || !c.periodic[a]) continue;        // uniform along z, or CPML
            if (beam_radius_max(c, w0, L.xf) > c.N[a] * c.h[a] / 3) sides += a == 1 ? " y" : " z";
        }
        if (!sides.empty()) {
            m.push_back("the laser beam grows to more than a third of the box along" + sides + " and that direction is periodic: the light "
                        "that leaves on one side comes back on the other; set grid.boundary_y, boundary_z = pml or widen the box");
            break;
        }
    }
    return m;
}

bool energy_check_possible(const Config& c, bool& flux, std::string& why) {
    flux = false;
    bool open = !c.periodic[0], lasers = !c.file_lasers.empty() || !c.analytic.empty(), special = false;
    for (const LaserConfig& L : c.all_lasers()) { lasers = lasers || L.enabled; special = special || (L.enabled && L.tfsf_x >= 0); }
    for (const SpeciesConfig& s : c.species)
        special = special || s.ion.on || s.lifetime > 0 || s.t_start > 0 || s.rigid_until > 0 || s.photon;
    for (const CollisionConfig& k : c.collisions) special = special || k.ionizing;
    for (const MediumConfig& k : c.media) special = special || k.bound;
    if (c.window.enabled || c.boost.on || c.side.on || c.qed.on || !c.analytic.empty() || !c.quads.empty() || c.metal.on || c.rings.on ||
        c.metal_rz.on || !c.dielectrics.empty() || !c.dielectrics3.empty() || c.beam_split || c.free_space || c.slice_neutral || special) {
        why = "the run has energy sources or sinks that are not counted";
        return false;
    }
    if (c.rz) { why = "geometry = rz"; return false; }
    if (!c.periodic[1] || (!c.flat && !c.periodic[2])) { why = "energy leaves through the CPML"; return false; }
    if (open && (!c.xflux.on || c.x_abs_cells > 0)) {
        why = c.x_abs_cells > 0 ? "absorbing x layers" : "open x edges; output.xflux = true counts the energy through them";
        return false;
    }
    (void)lasers;
    flux = open;
    return true;
}

void safety_warnings(FILE* out, FILE* err, const Config& c) {
    for (const std::string& s : safety_messages(c)) std::fprintf(err, "warning: %s\n", s.c_str());
    if (c.checkpoint.every <= 0 && c.checkpoint.stop_hours <= 0)
        std::fprintf(out, "  no checkpoints: a run stopped by a time limit cannot be continued (checkpoint.every, stop_after_hours)\n");
}

void energy_record(Simulation& s) {
    if (!s.energy_check) {
        s.energy_check = std::make_shared<EnergyCheck>();
        std::string why;
        s.energy_check->on = energy_check_possible(s.cfg, s.energy_check->flux, why);
    }
    EnergyCheck& E = *s.energy_check;
    if (!E.on || s.comm.rank != 0) return;
    if (E.flux && E.have0 && s.flux_step != s.istep) return;   // the flux is summed at the cadence of output.every
    if (!E.have0) { E.e0 = s.energy_all; E.f0 = s.flux_net; E.have0 = true; }
    E.e1 = s.energy_all; E.f1 = s.flux_net; E.in1 = s.flux_in;
}

void energy_report(Simulation& s, FILE* out, FILE* err) {
    std::string why;
    bool flux = false;
    if (!energy_check_possible(s.cfg, flux, why)) {
        std::fprintf(out, "energy balance: not checked (%s)\n", why.c_str());
        return;
    }
    if (!s.energy_check || !s.energy_check->have0 || !(s.energy_check->scale() > 0)) return;
    const EnergyCheck& E = *s.energy_check;
    const double r = E.excess() / E.scale();
    std::fprintf(out, "energy balance: %+.3g %% of %s\n", 100 * r, E.scale() > E.e0 ? "the injected laser energy" : "the initial energy");
    if (!(std::abs(r) <= ENERGY_WARN))
        std::fprintf(err, "warning: the total energy changed by %+.3g %% of %s that no source explains: the results are not "
                          "reliable (numerical heating: docs/specs/safety.md)\n", 100 * r,
                     E.scale() > E.e0 ? "the injected laser energy" : "the initial energy");
}
