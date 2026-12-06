// Hybrid fluid markers (docs/specs/hybrid.md, decision 132): the dense plasma as movable neutral fluid elements that carry the
// Drude medium of iRIP (medium.hpp, decision 84). Each marker is a group of w ions (charge state Z, mass M per ion) with their
// Z w electrons, a velocity v (non-relativistic) and the temperatures T_e, T_i. Between the marker steps (every `every` field
// steps, dt_h = every dt) the grid accumulates, at the positions of the three medium current components:
//   the impulse density   f = dt sum (rho_m E + u x B),  rho_m = -div P (the medium charge), u the medium current,
//   the heat density      q = dt sum nu u^2 / wp^2  (the energy the medium dissipates, decision 84),
// and a marker step then
//   1. shares f and q among the markers by their deposit weights (impulse by mass, heat by electrons: both totals exact),
//   2. adds the pressure impulse -dt_h grad p in the material-point form (quadratic weights on the Jx nodes, momentum exact),
//   3. moves the markers x += dt_h v, migrates them, updates T_e, T_i adiabatically, T ~ n^(gamma - 1),
//   4. deposits wp^2 = sum Z w S / dV (linear weights) and nu on every current component: the medium moves with the fluid.
// J and P of the medium stay on the grid (the Gauss law stays exact: -div P is not touched); where wp^2 changes, the medium
// energy J^2 / (2 wp^2) changes: its change is booked as `rebuild` (dir/hybrid.txt), J is zeroed where wp^2 becomes 0.
// Cartesian (3D, cartesian2d), host loops over the markers (the grid parts on the device). Not yet: RZ, Z from an EOS, heat
// conduction, artificial viscosity, conversion to kinetic particles (stage 2), restarts, moving window.
#pragma once
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include "expr.hpp"
#include "grid.hpp"
#include "species.hpp"

class Deck;
class Comm;
class Medium;
class Fields;

struct HybridConfig {
    bool on = false;
    double ne = 0;               // electron density Z n_i / n_c of the profile 1
    Expr profile;                // factor f(x, y, z) (absolute code units); empty: 1
    double Z = 1;                // charge state of the ions
    double M = 1836.15267;       // mass per ion [m_e] (element or mass)
    double Te = 0, Ti = 0;       // temperatures [m_e c^2]
    double nu = 0;               // collision frequency of the Drude electrons / omega0
    bool spitzer = false;        // collision_frequency = spitzer: nu per marker, Spitzer e-i with the cap v_e / r_a (deposited by electrons)
    double gamma = 5.0 / 3.0;    // adiabatic index (gamma = 1: isothermal)
    int ppc[3] = {2, 2, 2};      // markers per cell along x, y, z (z ignored in cartesian2d)
    int every = 10;              // field steps per marker step
    bool force = true;           // the medium force on the fluid (rho_m E + u x B)
    bool pressure = true;        // the pressure force -grad p
    std::string pstate;          // plasma_state = <ion species of the file>: the markers from the plasma state file
    double switch_density = 0;   // with pstate: markers where n_e = sum Zbar n_i >= switch_density (n_c), particles below
    std::string element;         // element of the ions (empty: mass)
    long profile_every = 0;      // dir/hybrid_profile.txt every so many field steps (0: none): the markers along x
    bool collisions = true;      // binary collisions of the PIC particles with the markers' ions and electrons (decision 132)
    double coulomb_log = 0;      // > 0: fixed Coulomb logarithm of those collisions; 0: automatic
    double return_density = 0;   // with pstate: a marker whose n_e (Z times its ion density) falls below this becomes PIC particles
                                 // (default switch_density; 0: never)
};
HybridConfig hybrid_block(const Deck& d, double k0, bool rz, bool flat);

// The state at a marker point (from the plasma state file): ion density [n_c], charge state, T_e, T_i [m_e c^2], fluid v [c]
struct HybridPoint {
    double ni = 0, z = 0, te = 0, ti = 0, v[3] = {0, 0, 0};
};
// the sampler of the plasma state at a run point (code units); false: no marker there (below the switch, outside the file)
using HybridSampler = std::function<bool(const double* p, HybridPoint& o)>;

class Hybrid {
public:
    HybridConfig cfg;
    Species mk;                  // the markers: X..Z, UX..UZ = v, W = ions; te, ti [m_e c^2], nl (n_i at the last step), zb (Z)
    int ste = -1, sti = -1, snl = -1, szb = -1;
    Field f[9], q[3];            // impulse density f[3 b + a] (component a at the position of current b), heat density at b
    Field rm, sa, sb;            // scratch: the medium charge, deposits
    Field ep[3], bp[3];          // E, B of the previous field step (the force uses (F^n + F^{n+1}) / 2)
    Field sc[9];                 // scratch: the force products at the current / charge positions
    bool prev = false;           // ep, bp hold the previous step
    long nacc = 0;               // field steps accumulated since the last marker step
    long msteps = 0;             // marker steps
    double heat = 0;             // heat given to the markers since the start (summed over the ranks)
    double impulse[3] = {0, 0, 0};  // grid impulse of the medium force since the start (summed over the ranks; no pressure)
    double lost[3] = {0, 0, 0};     // the part of it at nodes without marker mass (not given to any marker)
    double coll_impulse[3] = {0, 0, 0};  // momentum given to the markers by the collisions with PIC particles (summed over the ranks)
    double coll_energy = 0;      // energy given to the markers by those collisions (summed over the ranks)
    double coll_deficit = 0;     // energy that would have made a marker temperature negative (kept in the kinetic energy; diagnostics)
    double lambda0 = 0;          // laser wavelength [m] (the Coulomb logarithm); set before setup
    unsigned long seed = 1;      // random numbers of the collisions
    double rebuild = 0;          // medium energy lost when wp^2 was rebuilt (summed over the ranks)
    int pic_e = -1, pic_i = -1;  // return_density: the PIC species (indices of the simulation) that take the electrons and ions
    int zmax = 0;                // the nuclear charge of the element (largest charge state of the ions)
    double conv_count = 0, conv_weight = 0;   // markers turned into particles and their ions (sum w) since the start (summed over the ranks)
    double conv_energy = 0;      // energy of those markers (kinetic + thermal) given to the particles (summed over the ranks)
    double conv_error = 0;       // energy of the new particles minus that of the markers (relativistic remainder; summed over the ranks)
    double dt = 0;               // field step
    double wp2max = 0;           // the largest wp^2 at the setup (local)
    FILE* prof = nullptr;        // dir/hybrid_profile.txt (rank 0)
    ~Hybrid() { if (prof) std::fclose(prof); }

    // the markers from the profile (or from the sampler: cfg.pstate), wp^2 and nu of M from them (M sized by medium_build before)
    void setup(const Domain& d, Comm& comm, Medium& M, const HybridConfig& c, const HybridSampler& sample = nullptr);
    // after every field step (the medium current u of the step, the fields at n+1)
    void accumulate(const Domain& d, Comm& comm, Medium& M, Fields& F);
    // the marker step (collective)
    void advance(const Domain& d, Comm& comm, Medium& M, const std::vector<Species*>* pic = nullptr, long step = 0);   // pic: the PIC species
    // local sums: kinetic sum m v^2 / 2, thermal sum 3/2 w (Z T_e + T_i), momentum sum m v
    void sums(double& kin, double& th, double p[3]) const;
    // wp^2 and nu of M from the markers (collective); returns the largest wp^2 (local)
    double deposit_medium(const Domain& d, Comm& comm, Medium& M);
    // the ion density [n_c] at each marker (quadratic weights; collective)
    std::vector<double> densities(const Domain& d, Comm& comm);
    // return_density: every marker with Z ns < threshold (ns: its ion density, as densities()) becomes PIC particles at its
    // position: two electrons of weight Z w / 2 with u = v +- s n and, per charge state of the mix of Z (floor / ceil, mean Z),
    // two ions of weight f w / 2, u = v +- s' n' (n, n' random directions; s, s' such that the pair has the marker's kinetic
    // energy plus 3/2 T_e Z w resp. 3/2 T_i f w). Charge (neutral, at one point), momentum (m u = m v) and energy are those of
    // the marker; the remainder of the relativistic pair energy goes to conv_error. Returns the local count (collective sums).
    size_t to_particles(const Domain& d, Comm& comm, Species& e, Species& ion, const std::vector<double>& ns, double threshold, long step);
};

class Operator;
std::unique_ptr<Operator> make_hybrid_operator();
class Simulation;
void hybrid_diagnostics(Simulation& s, bool root, double wtot);   // dir/hybrid.txt (collective)
void hybrid_profile(Simulation& s);   // dir/hybrid_profile.txt: n_e, n_i, T_e, T_i, v_x of the markers per cell along x (collective)

// Collisions of PIC particles with the markers of one cell (hybrid.collisions): the markers' ions (density ni, charge zb, mass
// M, temperature ti) and their electrons (ne = zb ni, te) form a drifting Maxwellian background (drift v, non-relativistic).
// Every particle collides once with a partner drawn from each background population (Perez et al. 2012 binary collision,
// the partner's density times dt as the collision parameter, only the particle updated); dP[s], dE[s] receive minus the
// change of w m u and w m gamma of the particles (s = 0: with the electrons, 1: with the ions): momentum and energy of the
// pair particle + background are conserved exactly once the background takes them.
struct HybridBg {
    double ne = 0, ni = 0, zb = 0, M = 0, te = 0, ti = 0, v[3] = {0, 0, 0}, npic = 0;   // densities n_c; T m_e c^2; v / c
};
void hybrid_collide(const HybridBg& b, size_t n, double* ux, double* uy, double* uz, const double* w, const double* q, double m,
                    double dt, double coulomb_log, double lambda0, unsigned long long seed, double dP[2][3], double dE[2]);
// collision_frequency = spitzer: the electron-ion collision frequency nu / omega0 of a marker (Braginskii 1 / tau_e,
// (4 sqrt(2 pi) / 3) Z n_e e^4 lnL / (m^1/2 T_e^3/2)) from its n_e, n_i [n_c], Z and T_e [m_e c^2]; lnL fixed (> 0) or the NRL
// electron-ion form (>= 2); not above v_e / r_a (v_e^2 = 3 T_e / m + v_F^2, r_a the ion sphere radius: the mean free path
// cannot fall below the interatomic distance; cold dense matter).
double hybrid_spitzer_nu(double ne, double ni, double z, double te, double lambda0, double coulomb_log);
