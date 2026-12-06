// Bunching diagnostic (blocks `bunching [<name>]`, docs/specs/analytic_laser.md): the bunching factor
//   b(lambda) = | sum_p w_p exp(i k zeta_p) | / sum_p w_p,   k = 2 pi / lambda,
// of the particles of one species with gamma >= gamma_min, zeta the position along the transport axis (x in Cart3D / 2D,
// z in RZ), at the time of the step, for a list or a scan of wavelengths; with spots = true also per spot tag (the attribute
// `spot` of electrons born by an analytic laser, analytic_laser.hpp; tag 0: born otherwise or loaded). Each rank sums its
// particles on the host (no rank holds the whole species), the sums are reduced over the ranks; the phases are taken about
// the group mean of zeta (two passes). Output dir/bunching[_name].txt: per group count, sum w, <gamma>, <zeta>, rms zeta, b.
#pragma once
#include <memory>
#include <string>
#include <vector>

struct BunchingConfig {
    std::string name, species;
    long every = 10;
    double gamma_min = 1;
    std::vector<double> k;           // wavenumbers (code units, 1/k0 lengths)
    std::vector<double> lambda_m;    // the same as wavelengths [m] (header)
    bool spots = true;
    int nspot = 0;                   // the largest spot tag of the analytic lasers (columns 1 .. nspot)
};
class Deck;
struct Config;
class Operator;
std::vector<BunchingConfig> bunching_from_deck(const Deck& d, const Config& c);
std::unique_ptr<Operator> make_bunching_operator(const BunchingConfig& b);
