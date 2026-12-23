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

// One ion kind of the markers (decision 140): the ions of the block `hybrid` are kind 0, each block `hybrid_ions <name>` adds
// one. All kinds form one fluid (the same nodal accelerations, the same medium); a marker carries ions of one kind.
struct HybridKindConfig {
    std::string name;            // "hybrid" for kind 0, else the name of the block hybrid_ions <name>
    std::string pstate;          // plasma_state = <ion species of the file> (with the plasma state: every kind has one)
    std::string element;         // element of the ions (empty: mass)
    double ne = 0, ni = 0;       // density (n_e = Z n_i) or ion_density of the profile [n_c]
    Expr profile;                // factor f(x, y, z); empty: 1
    double Z = 1;                // charge state
    double M = 1836.15267;       // mass per ion [m_e]
    double Te = 0, Ti = 0;       // temperatures [m_e c^2]
};

struct HybridConfig {
    bool on = false;
    std::vector<HybridKindConfig> kinds;   // kind 0 = the block hybrid (the fields below), then the blocks hybrid_ions <name>
    bool equilibrate = true;     // several kinds: the markers of a cell share one T_e and one T_i after every marker step
    double ne = 0;               // electron density Z n_i / n_c of the profile 1
    double ni = 0;               // ion_density: n_i / n_c of the profile 1 (then ne = Z ni; charge_state = 0 allowed); 0: ne / Z
    Expr profile;                // factor f(x, y, z) (absolute code units); empty: 1
    double Z = 1;                // charge state of the ions
    double M = 1836.15267;       // mass per ion [m_e] (element or mass)
    double Te = 0, Ti = 0;       // temperatures [m_e c^2]
    double nu = 0;               // collision frequency of the Drude electrons / omega0
    bool spitzer = false;        // collision_frequency = spitzer: nu per marker, Spitzer e-i with the cap v_e / r_a (deposited by electrons)
    bool nu_given = true;        // false: collision_frequency not in the deck and 0 (safety.cpp warns)
    bool lee_more = false;       // collision_frequency = lee_more: the Spitzer rate with degeneracy and the Lee-More logarithm (src/lee_more.hpp)
    double gamma = 5.0 / 3.0;    // adiabatic index (gamma = 1: isothermal)
    int ppc[3] = {2, 2, 2};      // markers per cell along x, y, z (z ignored in cartesian2d)
    int every = 10;              // field steps per marker step
    bool force = true;           // the medium force on the fluid (rho_m E + u x B)
    bool pressure = true;        // the pressure force -grad p
    int motional_form = 1;       // decision 138: 1 = charge (-div P glued to the fluid, force rho E), 0 = dipole ((P . grad) E)
    bool motional = false;       // decision 138: the medium moves with the markers (drive E + V x B, convective current), so the
                                 // field pays the work of the medium force
    bool motional_off = false;   // not given in the deck and off, because the run does not allow it (safety.cpp warns)
    bool carry = true;           // with motional: the markers carry the Drude electron velocity J / wp^2 (motional_current = markers;
                                 // grid: J stays on the grid while wp^2 moves)
    int sweeps = 10;             // motional_sweeps: Jacobi sweeps that hand J to the markers per marker step (0: what they carried before)
    std::string pstate;          // plasma_state = <ion species of the file>: the markers from the plasma state file
    double switch_density = 0;   // with pstate: markers where n_e = sum Zbar n_i >= switch_density (n_c), particles below
    std::string element;         // element of the ions (empty: mass)
    long profile_every = 0;      // dir/hybrid_profile.txt every so many field steps (0: none): the markers along x
    bool collisions = true;      // binary collisions of the PIC particles with the markers' ions and electrons (decision 132)
    double coulomb_log = 0;      // > 0: fixed Coulomb logarithm of those collisions; 0: automatic
    double return_density = 0;   // with pstate: a marker whose n_e (Z times its ion density) falls below this becomes PIC particles
                                 // (default switch_density; 0: never)
    bool return_all = true;      // return_density_from = all (default): the threshold is on the full n_e at the marker, Z ns + the PIC electrons
                                 // (quadratic weights); markers: Z ns of the markers alone
    double switch_atoms = 0;     // with pstate: markers also where n_i >= switch_atoms (n_c), whatever Z (0: off): cold or neutral
                                 // dense matter (Z = 0 included) becomes markers, not PIC particles
    double return_atoms = 0;     // a marker with n_i >= return_atoms stays a marker even below return_density (default switch_atoms)
    bool ionization = false;     // impact ionization of the markers' ions: by their own thermal electrons (Maxwell-Juettner average
                                 // of the RBEB cross-sections, energy from T_e) and, with collisions, by the PIC electrons
                                 // (the electron pays); needs element
    bool recombination = false;  // with ionization: three-body recombination of the markers by detailed balance (Saha), not below
                                 // the Z each marker had at load (accepted on 2026-12-18)
};
HybridConfig hybrid_block(const Deck& d, double k0, bool rz, bool flat);

// The state at a marker point (from the plasma state file): ion density [n_c], charge state, T_e, T_i [m_e c^2], fluid v [c]
struct HybridPoint {
    double ni = 0, z = 0, te = 0, ti = 0, v[3] = {0, 0, 0};
    int kind = 0;                // in: the kind of markers asked for (its ion species of the file; decision 140)
};
// the sampler of the plasma state at a run point (code units); false: no marker there (below the switch, outside the file)
using HybridSampler = std::function<bool(const double* p, HybridPoint& o)>;

// The per-kind data of a run: mass, ionization tables, the PIC ion species that takes its converted markers
struct HybridKind {
    double M = 0;
    std::string element;
    int zmax = 0;                // nuclear charge (largest charge state)
    std::vector<double> rate_tab, imp_cs, imp_te, imp_le, ip, ipc;   // ionization: as Hybrid::rate_tab ... for kind 0
    int pic_i = -1;              // return_density: the PIC ion species of this kind
};

class Hybrid {
public:
    HybridConfig cfg;
    std::vector<HybridKind> kinds;   // decision 140: per ion kind; kinds[0] mirrors zmax, rate_tab ... below
    int skd = -1;                // the kind of each marker (attribute "kd"; only with several kinds)
    double equil_energy = 0;     // energy moved between markers by the temperature equilibration of a cell (0 to round-off)
    Species mk;                  // the markers: X..Z, UX..UZ = v, W = ions; te, ti [m_e c^2], nl (n_i at the last step), zb (Z)
    int ste = -1, sti = -1, snl = -1, szb = -1;
    int szf = -1;                // recombination: the floor of Z of each marker (its Z at load)
    double kdeg = 0;             // recombination: n_c lambda_C^3 / (2 pi)^3/2
    int sje[3] = {-1, -1, -1};   // motional_current = markers: the electron velocity J_c / wp^2_c of each marker (component c)
    Field jr[3];                 // the part of J the markers do not carry (set before the move, used by deposit_medium)
    bool jpend = false;          // jr holds the remainder of this marker step
    Field f[9], q[3];            // impulse density f[3 b + a] (component a at the position of current b), heat density at b
    Field rm, sa, sb;            // scratch: the medium charge, deposits
    Field ep[3], bp[3];          // E, B of the previous field step (the force uses (F^n + F^{n+1}) / 2)
    Field sc[9];                 // scratch: the force products at the current / charge positions
    bool prev = false;           // ep, bp hold the previous step
    int fpass = 0;               // numerics.filter_passes with the implicit mover: the force uses T^t E, the field the particles
                                 // feel (decision 137); 0: E itself
    long nacc = 0;               // field steps accumulated since the last marker step
    long msteps = 0;             // marker steps
    double heat = 0;             // heat given to the markers since the start (summed over the ranks)
    double impulse[3] = {0, 0, 0};  // grid impulse of the medium force since the start (summed over the ranks; no pressure)
    double lost[3] = {0, 0, 0};     // the part of it at nodes without marker mass (not given to any marker)
    double work_force = 0;       // kinetic energy given to the markers by the medium force (summed over the ranks; diagnostics)
    double work_pressure = 0;    // the same by the pressure force
    double coll_impulse[3] = {0, 0, 0};  // momentum given to the markers by the collisions with PIC particles (summed over the ranks)
    double coll_energy = 0;      // energy given to the markers by those collisions (summed over the ranks)
    double coll_deficit = 0;     // energy that would have made a marker temperature negative (kept in the kinetic energy; diagnostics)
    double lambda0 = 0;          // laser wavelength [m] (the Coulomb logarithm); set before setup
    unsigned long seed = 1;      // random numbers of the collisions
    double rebuild = 0;          // medium energy lost when wp^2 was rebuilt (summed over the ranks)
    int regime_warned = 0;       // hybrid_regime: the warnings given (bits: v_d > c_s, v_d > v_te, Hall > 1)
    int pic_e = -1, pic_i = -1;  // return_density: the PIC species (indices of the simulation) that take the electrons and ions
    int zmax = 0;                // the nuclear charge of the element (largest charge state of the ions)
    double conv_count = 0, conv_weight = 0;   // markers turned into particles and their ions (sum w) since the start (summed over the ranks)
    double conv_energy = 0;      // energy of those markers (kinetic + thermal) given to the particles (summed over the ranks)
    double conv_error = 0;       // energy of the new particles minus that of the markers (relativistic remainder; summed over the ranks)
    double dt = 0;               // field step
    double wp2max = 0;           // the largest wp^2 at the setup (local)
    // ionization (cfg.ionization): rate tables <sigma v>_k(T_e) of the thermal electrons, the impact tables of the PIC electrons,
    // the ionization energies I_k and their cumulative sums C(k) (m c^2)
    std::vector<double> rate_tab, imp_cs, imp_te, imp_le, ip, ipc;
    double ion_count = 0;        // ionizations sum w dZ since the start, net of recombination (summed over the ranks)
    double rec_count = 0;        // recombinations: sum w (-dZ) of the markers whose Z fell in a step (summed over the ranks)
    double ion_count_pic = 0;    // the part by PIC electrons
    double ion_energy = 0;       // ionization energy sum w (C(Z') - C(Z)) since the start (summed over the ranks): in the total
    double ion_deficit = 0;      // heat that would have made T_e negative after an impact ionization (diagnostics; 0 normally)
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
    // ni (optional): the ion density at each marker; markers with ni >= return_atoms stay (switch_atoms)
    size_t to_particles(const Domain& d, Comm& comm, Species& e, Species& ion, const std::vector<double>& ns, double threshold, long step,
                        const std::vector<double>* ni = nullptr);
    // the same with one PIC ion species per kind (ions[k] takes the ions of the markers of kind k)
    size_t to_particles(const Domain& d, Comm& comm, Species& e, const std::vector<Species*>& ions, const std::vector<double>& ns,
                        double threshold, long step, const std::vector<double>* ni = nullptr);
    // the kind of each marker (all 0 with one kind)
    std::vector<int> marker_kinds() const;
    // the number density [n_c] of the ions of kind k at each marker (quadratic weights; collective)
    std::vector<double> kind_density(const Domain& d, Comm& comm, int k);
};

class Operator;
std::unique_ptr<Operator> make_hybrid_operator();
class Simulation;
void hybrid_diagnostics(Simulation& s, bool root, double wtot);   // dir/hybrid.txt (collective)
void hybrid_profile(Simulation& s);   // dir/hybrid_profile.txt: n_e, n_i, T_e, T_i, v_x of the markers per cell along x (collective)
// the validity of the Drude medium at the markers (src/hybrid_regime.cpp, decision 143): out = max v_d / c_s, max v_d / v_te, max
// omega_ce / nu, then the fractions of the marker ions where each exceeds 1, and the marker ions (collective; warns once per kind)
void hybrid_regime(Simulation& s, double out[7]);

// Collisions of PIC particles with the markers of one cell (hybrid.collisions): the markers' ions (density ni, charge zb, mass
// M, temperature ti) and their electrons (ne = zb ni, te) form a drifting Maxwellian background (drift v, non-relativistic).
// Every particle collides once with a partner drawn from each background population (Perez et al. 2012 binary collision,
// the partner's density times dt as the collision parameter, only the particle updated); dP[s], dE[s] receive minus the
// change of w m u and w m gamma of the particles (s = 0: with the electrons, 1: with the ions): momentum and energy of the
// pair particle + background are conserved exactly once the background takes them.
struct HybridBg {
    double ne = 0, ni = 0, zb = 0, M = 0, te = 0, ti = 0, v[3] = {0, 0, 0}, npic = 0;   // densities n_c; T m_e c^2; v / c
};
// Impact ionization of the background ions by the particles (electrons: q = -1, m = 1) in hybrid_collide: the RBEB tables
// (impact.hpp) of the element, I_k (m c^2), the nuclear charge. Out: dN the ionizations (sum w of the events), dE the energy the
// electrons lost by them, dP their momentum change (sum w m du; all minus what the background gains).
struct HybridImpact {
    const double *cs = nullptr, *te = nullptr, *le = nullptr, *ip = nullptr;
    int zmax = 0;
    double dN = 0, dE = 0, dP[3] = {0, 0, 0};
};
void hybrid_collide(const HybridBg& b, size_t n, double* ux, double* uy, double* uz, const double* w, const double* q, double m,
                    double dt, double coulomb_log, double lambda0, unsigned long long seed, double dP[2][3], double dE[2],
                    HybridImpact* imp = nullptr);
// The thermal rates of impact ionization: <sigma_k v> over a Maxwell-Juettner distribution at T_i = HYB_T0 exp(i / HYB_TA)
// (m c^2), stored as the smooth S[k * HYB_NT + i] = <sigma_k v> exp(I_k / T_i) and I_k at S[Z * HYB_NT + k]; sigma_k the RBEB
// cross-section of the ion k -> k + 1 (impact.hpp; the same as the PIC impact ionization), in the units of
// impact_cross_section times c: the rate per ion is n_e [n_c] hybrid_rate(S, k, zmax, T_e).
constexpr int HYB_NT = 160;
constexpr double HYB_T0 = 1e-7, HYB_TA = 10.0;       // 0.051 eV .. 4.3 MeV
void hybrid_rate_table(int Z, const std::vector<double>& ip_eV, double kre, std::vector<double>& S);
double hybrid_rate(const std::vector<double>& S, int k, int zmax, double te);
// the same without exp(-I_k / T): <sigma_k v> exp(I_k / T), the three-body recombination k + 1 -> k by detailed balance is
// n_e^2 hybrid_rate_tilde Lambda^3 / 2 per ion (Lambda = h / sqrt(2 pi m T), statistical weights g_k = g_k+1)
double hybrid_rate_tilde(const std::vector<double>& S, int k, int zmax, double te);
constexpr double HYB_ZREC = 0.05;                     // recombination never takes z below this (the T_e of z -> 0 electrons)
// the cumulative ionization energy of the mean charge z (the mix of floor(z), floor(z) + 1): C(z) = sum_{k < fl} I_k + (z - fl) I_fl
double hybrid_ion_cum(const std::vector<double>& ipc, const std::vector<double>& ip, double z);
// Thermal impact ionization of one marker over dt (the marker's own electrons n_e = z ni at T_e): dz/dt = n_e [(1 - f) S_fl +
// f S_fl+1] (the mix of floor / ceil of z), midpoint sub-steps with dz <= 0.02 and |dT_e| <= 2 % each; the energy
// C(z') - C(z) comes from the electrons, 3/2 z' T_e' = 3/2 z T_e - (C(z') - C(z)). Returns C(z') - C(z) per ion.
// kdeg > 0 (= n_c lambda_C^3 / (2 pi)^3/2, so n_e Lambda^3 = n_e [n_c] kdeg T^-3/2): three-body recombination too, minus
// n_e^2 kdeg T^-3/2 / 2 [f S~_fl + (1 - f) S~_fl-1], not below zfloor (the marker's Z at load: the equation of state of the
// hydro code, with pressure ionization) nor below HYB_ZREC; where the net rate changes sign within a sub-step the marker
// goes to that equilibrium on its energy curve (bisection) and stays there for the rest of dt.
double hybrid_thermal_ionize(const std::vector<double>& S, const std::vector<double>& ip, const std::vector<double>& ipc, int zmax,
                             double ni, double& z, double& te, double dt, double kdeg = 0, double zfloor = 0);
// collision_frequency = spitzer: the electron-ion collision frequency nu / omega0 of a marker (Braginskii 1 / tau_e,
// (4 sqrt(2 pi) / 3) Z n_e e^4 lnL / (m^1/2 T_e^3/2)) from its n_e, n_i [n_c], Z and T_e [m_e c^2]; lnL fixed (> 0) or the NRL
// electron-ion form (>= 2); not above v_e / r_a (v_e^2 = 3 T_e / m + v_F^2, r_a the ion sphere radius: the mean free path
// cannot fall below the interatomic distance; cold dense matter).
double hybrid_spitzer_nu(double ne, double ni, double z, double te, double lambda0, double coulomb_log);
