// Plasma state from a file (docs/specs/plasma_state.md, decision 130): the hand-over hydro -> PIC. An openPMD file (one
// iteration, meshes on one common grid, uniform or rectilinear) holds per ion species the number density
// <sp>_density and the mean charge state <sp>_charge_state, the temperatures T_e, T_i and the fluid velocity
// velocity/{z, r} (RZ), {z, x} (2D), {z, x, y} (3D); z is the laser axis of the file (x of the Cartesian run).
//
// Block `plasma_state` (file, iteration, charge_states = mix | round, min_density, x_origin / y_origin / z_origin);
// species with `plasma_state = <sp>` (ions, with element) or `plasma_state = electrons`. All plasma-state species are
// sampled at the same points (same ppc and bounds: checked). At each point:
//   ions of <sp>:  density n_sp, charge state from Zbar: mix (default) two macro-ions of weights (1 - f) w and f w with
//                  floor(Zbar) and floor(Zbar) + 1 (f = Zbar - floor(Zbar)); round: one with round(Zbar);
//   electrons:     n_e = sum over the deck's ion species of Z n_sp with the loaded charge states: the point is neutral;
//   momenta:       u = u_fluid + u_th g per component (g standard normal), u_th = sqrt(T / m c^2), T_e for the
//                  electrons, T_i for the ions, the same fluid velocity for all.
// Points with n_e < min_density are skipped for every species (the removed electrons and ions are reported). Outside
// the file grid the density is zero; inside the first radius of an RZ file the values at that radius.
// Every rank reads only the hyperslab of the file that covers its box (plus one point), and frees it after the load.
#pragma once
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

class Deck;
struct Config;
struct SpeciesConfig;
class Simulation;

struct PlasmaStateConfig {
    bool on = false;
    std::string path;
    long iteration = -1;               // -1: the only iteration of the file (several: the first, with a note)
    bool round = false;                // charge_states = round (default: mix)
    double min_density = 0;            // n_c: points with n_e = sum Z n_i below are not loaded
    double hold = 0;                   // code units: the laser wave is set up in the held plasma for this time (held_start.cpp)
    double origin[3] = {0, 0, 0};      // code units, the run's axes: where the file point z = x = y = 0 lies
};

// The block plasma_state and the key plasma_state of the species blocks (called after the species are read): checks.
void plasma_state_from_deck(const Deck& d, Config& c, double k0);
// laser.envelope = plasma_state: the group laserHistory of the file sets the envelope table of L (registered), and the
// defaults of a0 (from peakIntensity, linear polarization), waist and focus (+ the origin of the laser axis); checks.
struct LaserConfig;
void plasma_state_laser(const Deck& d, const Config& c, LaserConfig& L, const std::string& block, double k0);
void plasma_state_summary(FILE* f, const Config& c);
// The ion keys of a species with plasma_state = <sp> (species_charge in sim.cpp calls it instead of charge / charge_state)
bool plasma_state_ion(const SpeciesConfig& s);

// The file block of this rank (records on the hyperslab around its box) and the load statistics.
struct PlasmaStateData;
// Loads species `index` on the cells gi0 .. gi0 + nx - 1 along x (RZ: z) and the owned cells across; returns the largest
// density factor n / n_c of a loaded macro-particle point (the omega_p dt check). Reads the block at the first call.
double plasma_state_load(Simulation& s, size_t index, long gi0, int nx);
// Collective, after the initial load: the report (loaded and removed particles per species, the removed areal density
// on the axis) and the block freed.
void plasma_state_finish(Simulation& s);
// plasma_state.hold (docs/specs/plasma_state.md "Held start", src/held_start.cpp): for the first `hold` of the run the whole plasma
// above min_density is a Drude medium at rest (fluid markers at every density, no particles, no marker steps), in which the
// laser builds up its standing wave; then the plasma of the file is loaded as always, and the electrons get the velocity
// -J / wp^2 of the medium's current. checks (after the lasers, species and markers are read); the operator (stage Inject).
constexpr double HOLD_RAMP = 10 * 2 * 3.14159265358979323846;    // rise time of the laser at the start of the hold: 10 periods
void plasma_state_check_hold(const Config& c);
class Operator;
std::unique_ptr<Operator> make_held_start_operator();
// Hybrid fluid markers from the file (hybrid.plasma_state = <sp>, switch_density; decision 132): the state at the run point
// p (Cartesian, code units) where n_e = sum_s clamp(Zbar_s) n_s >= hybrid.switch_density; false below or outside the file.
// The particle loader skips exactly these points (the same n_e at the same point), so markers and particles split the
// plasma at the switch. Reads the block at the first call (freed by plasma_state_finish).
struct HybridPoint;
bool plasma_state_hybrid_point(Simulation& s, const double* p, HybridPoint& o);

// Pieces of the loader, for the unit tests: the charge states of mix (values z0, z0 + 1 and their fractions; one entry
// with fraction 1 for an integer Zbar or for round), Zbar clamped to [0, zmax].
int plasma_state_charges(double zbar, int zmax, bool round, int z[2], double frac[2]);
