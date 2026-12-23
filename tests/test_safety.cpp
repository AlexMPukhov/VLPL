// Safe defaults, warnings and the energy balance (docs/specs/safety.md, decision 148). References: the values written in the
// deck, the exact energy of a closed box (constant) and the energy of a pulse in vacuum (what was injected is in the box).
#include <cmath>
#include <fstream>
#include <string>
#include <vector>
#include "common.hpp"
#include "safety.hpp"
#include "sim.hpp"

namespace {
Config from(const std::string& text) {
    const std::string f = tmp_deck("safety_tmp.deck");
    { std::ofstream o(f); o << text; }
    Deck d = Deck::read(f);
    std::remove(f.c_str());
    d.apply_standard_names();
    return Config::from_deck(d);
}
std::string refused(const std::string& text) {
    try { from(text); } catch (const std::exception& e) { return e.what(); }
    return "";
}
bool warns(const std::string& text, const std::string& what) {
    for (const std::string& s : safety_messages(from(text)))
        if (s.find(what) != std::string::npos) return true;
    return false;
}
std::string info(double v) { char s[64]; std::snprintf(s, sizeof s, "%.3g", v); return s; }

const std::string rz = "grid { geometry = rz; lambda0 = 0.8 um; nz = 64; nr = 32; dz = 0.04 um; dr = 0.3 um; t_end = 1 fs; boundary_z = open";
const std::string plasma2 = "species e { charge = -1; mass = 1; density = 0.002 }\n";
const std::string g2 = "grid { geometry = cartesian2d; lambda0 = 0.8 um; nx = 64; ny = 32; dx = 0.025 um; dy = 0.05 um; t_end = 1 fs; boundary_x = open }\n";
std::string hot(const std::string& num, int ppc) {
    const std::string p = "ppc_x = " + std::to_string(ppc) + "; ppc_y = " + std::to_string(ppc) + " }\n";
    return "grid { geometry = cartesian2d; lambda0 = 0.8 um; nx = 32; ny = 32; dx = 0.025 um; dy = 0.05 um; t_end = 20 fs }\n"
           "numerics { " + num + " }\noutput { dir = safety_tmp_out }\n"
           "species e { charge = -1; mass = 1; density = 10; uth_x = 0.0442; uth_y = 0.0442; uth_z = 0.0442; " + p +
           "species i { charge = 1; mass = 1836; density = 10; " + p;
}
double balance(const Config& c, Comm& comm) {
    Simulation s(c, comm);
    s.init("");
    s.diagnostics(nullptr, false);
    while (!s.finished()) {
        s.step();
        if (s.istep % c.every == 0) s.diagnostics(nullptr, false);
    }
    double r = s.energy_check ? s.energy_check->excess() / s.energy_check->scale() : 1e300;
    if (comm.rank != 0) r = 0;
    comm.allreduce_sum(&r, 1);
    return r;
}
}  // namespace

void test_safety(Comm& comm) {
    // D1: the defaults, and that a value in the deck wins
    const Config a = from(rz + "; modes = 2 }\n" + plasma2), b = from(rz + "; modes = 3 }\n" + plasma2), m1 = from(rz + " }\n" + plasma2),
                 x = from(rz + "; modes = 3 }\nnumerics { shape = 1 }\nspecies e { charge = -1; mass = 1; density = 0.002; ppc_theta = 7 }\n");
    check("safety D1 shape 2, ppc_theta 2 (2M - 1), deck values win", a.order == 2 && a.species[0].ppc[2] == 6 && b.species[0].ppc[2] == 10 &&
          m1.species[0].ppc[2] == 4 && x.order == 1 && x.species[0].ppc[2] == 7, "");
    const std::string bo = "grid { geometry = cartesian2d; lambda0 = 0.8 um; nx = 64; ny = 32; dx = 0.05 um; dy = 0.8 um; t_end = 100 fs; boundary_x = open }\n"
                           "window { }\nboost { gamma = 2 }\n";
    check("safety D2 boosted frame: one filter pass by default", from(bo).filter_passes == 1 && from(bo + "numerics { filter_passes = 0 }\n").filter_passes == 0 &&
          a.filter_passes == 0, "");
    // D3: missing input is an error
    {   // D5 (decision 152): closure = o5 by default in a boosted iRZ run only
        const std::string z = rz + "; modes = 2 }\n", b = "boost { gamma = 2 }\nwindow { start = 0 fs }\n", i = "numerics { solver = irip }\n";
        const std::string bx = "numerics { solver = irip; closure = box }\n", g2w = g2 + "window { start = 0 fs }\nboost { gamma = 2 }\n";
        check("safety D5 closure = o5 with boost in RZ iRIP", from(z + i + b).o5 && !from(z + i).o5 && !from(z + bx + b).o5 && !from(z + b).o5 &&
              !from(g2w + i).o5, "");
    }
    const std::string las = "laser { a0 = 1; duration = 2 fs; waist = 0.3 um", hy = "numerics { solver = irip }\nhybrid { density = 100";
    const std::string e1 = refused(g2 + las + " }\n"), e2 = refused(g2 + hy + " }\n");
    check("safety D3 2D laser without polarization, markers without ions", e1.find("polarization") != std::string::npos &&
          e2.find("element") != std::string::npos && refused(g2 + las + "; polarization = y }\n").empty() && refused(g2 + hy + "; element = Al }\n").empty(), "");
    // D4: the field pays the work of the medium force on the markers wherever that is implemented; else a warning
    const std::string al = hy.substr(hy.find("hybrid")) + "; element = Al }\n", im = "numerics { solver = irip; mover = implicit; filter_passes = 1 }\n",
                      th = "numerics { solver = irip; medium_theta = auto }\n", ir = "numerics { solver = irip }\n";
    check("safety D4 hybrid.motional on by default, off with a warning where it does not work", from(g2 + ir + al).hybrid.motional &&
          !warns(g2 + ir + al, "hybrid.motional") && !from(g2 + im + al).hybrid.motional && warns(g2 + im + al, "hybrid.motional") &&
          !from(g2 + th + al).hybrid.motional && warns(g2 + th + al, "hybrid.motional") &&
          !from(g2 + ir + al.substr(0, al.size() - 2) + "; motional = false }\n").hybrid.motional, "");
    // W: each warning appears, and disappears with the setting it asks for
    const std::string solid = "species e { charge = -1; mass = 1; density = 30; uth_x = 0.04 }\n";
    const std::string g2n = "grid { geometry = cartesian2d; lambda0 = 0.8 um; nx = 64; ny = 32; dx = 0.02 um; dy = 0.05 um; t_end = 1 fs }\n";
    check("safety W1 no resistivity", warns(g2 + hy + "; element = Al }\n", "collision_frequency") &&
          !warns(g2 + hy + "; element = Al; collision_frequency = 0 }\n", "collision_frequency") &&
          !warns(g2 + hy + "; element = Al; collision_frequency = spitzer }\n", "collision_frequency"), "");
    check("safety W2 dense plasma without collisions", warns(g2n + solid, "binary collisions") && !warns(g2n + solid + "collisions c { species1 = e }\n", "binary collisions") &&
          !warns(g2n + plasma2, "binary collisions"), "");
    check("safety W3 grid heating", warns(g2n + solid, "grid heats") && !warns(g2n + solid + "numerics { filter_passes = 1 }\n", "grid heats") &&
          warns(g2n + solid + "numerics { filter_passes = 1; shape = 1 }\n", "grid heats") && !warns(g2n + plasma2, "grid heats"), "");
    const std::string rl = "; modes = 2", wl = "laser { a0 = 1; duration = 2 fs; waist = 8 um }\n";
    check("safety W4 laser at the RZ wall, at periodic sides", warns(rz + rl + " }\n" + wl, "boundary_r") &&
          !warns(rz + rl + "; boundary_r = absorbing; r_absorber_cells = 8 }\n" + wl, "boundary_r") &&
          warns(g2 + "laser { a0 = 1; duration = 2 fs; waist = 0.6 um; polarization = y }\n", "periodic") && !warns(g2 + las + "; polarization = y }\n", "periodic"), "");
    // E1: a closed box conserves energy; shape 1 with one particle per cell does not, and is found
    const double bad = balance(from(hot("shape = 1", 1)), comm), good = balance(from(hot("shape = 3; filter_passes = 1", 4)), comm);
    check("safety E1 energy balance finds the grid heating", bad > ENERGY_WARN && std::abs(good) < 0.01, "shape 1: " + info(bad) + ", shape 3, filter: " + info(good));
    // E2: a pulse in vacuum through the open edges: what came in is in the box or has left it
    const std::string v = "grid { geometry = cartesian2d; lambda0 = 0.8 um; nx = 200; ny = 32; dx = 0.025 um; dy = 0.1 um; boundary_x = open; t_end = ";
    const std::string w = " fs }\nlaser { a0 = 1; duration = 3 fs; waist = 0.8 um; polarization = y }\noutput { dir = safety_tmp_out; xflux = true }\n";
    const double in = balance(from(v + "14" + w), comm), gone = balance(from(v + "40" + w), comm);
    check("safety E2 pulse in vacuum, inside and gone", std::abs(in) < 0.01 && std::abs(gone) < 0.01, info(in) + ", " + info(gone));
    // E3: runs whose balance is not closed are not judged
    bool fl;
    std::string why;
    check("safety E3 open box without xflux: not checked", !energy_check_possible(from(g2 + plasma2), fl, why) && why.find("xflux") != std::string::npos, "");
}
