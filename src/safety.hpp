// Warnings against deck settings (often defaults) that give wrong physics without an error, and the energy balance of the
// run (decision 148, docs/specs/safety.md).
#pragma once
#include <cstdio>
#include <string>
#include <vector>

struct Config;
class Simulation;

struct EnergyCheck {
    bool on = false;             // the balance of this run is closed (energy_check_possible)
    bool flux = false;           // with output.xflux: open x edges, the laser and the outgoing energy are counted
    bool have0 = false;
    double e0 = 0, f0 = 0;       // energy and net flux at the first record
    double e1 = 0, f1 = 0, in1 = 0;   // at the last record
    double excess() const { return (e1 - e0) - (f1 - f0); }
    double scale() const { return e0 > in1 ? e0 : in1; }
};

// The warnings of a deck (one string each); empty: none.
std::vector<std::string> safety_messages(const Config& c);
void safety_warnings(FILE* out, FILE* err, const Config& c);
// Is the energy balance of this run closed with what the code counts? why: the reason if not.
bool energy_check_possible(const Config& c, bool& flux, std::string& why);
void energy_record(Simulation& s);               // called by diagnostics (collective data already reduced)
void energy_report(Simulation& s, FILE* out, FILE* err);   // at the end of the run (rank 0)
constexpr double ENERGY_WARN = 0.05;             // relative change of the total energy that is warned about
