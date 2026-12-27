#!/bin/sh
# Plasma state from a file (docs/specs/plasma_state.md, decision 130), end to end: tests/plasma_state_file.py writes the
# state of a pre-expanded Al foil with a partly ionized hydrogen contaminant (RZ and Cartesian 2D, openPMD layout of the
# hydro -> PIC contract); VLPL loads it (RZ: charge_states = mix with min_density, and round; 2D: mix) and writes its
# first openPMD output; tools/plasma_state_check.py compares that output with the file (independent reference: the file):
# areal ion and electron densities on the axis and integrated (< 1 %), n_c and the scale length there, neutrality, energy
# and flow per species (< 4 sigma of the sampling), the mean charge state per cell (mix) and the n_e deviation (round).
# With an MPI command and a rank count the RZ and 2D cases also run on NP ranks: the check again, and plasma_state.txt
# and diag.txt equal to the 1-rank run.
#   sh tests/plasma_state.sh build/vlpl                         (make plasma_state)
#   sh tests/plasma_state.sh build-mpi/vlpl "mpirun --oversubscribe" 4
# Needs python3 with numpy and h5py (PYTHON=... to choose one) and a build with HDF5; skipped otherwise.
EXE=${1:-build/vlpl}
MPIRUN=${2:-}
NP=${3:-1}
PY=${PYTHON:-python3}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
case "$EXE" in /*) ;; *) EXE=$(pwd)/$EXE ;; esac
if ! $PY -c "import numpy, h5py" 2>/dev/null; then echo "plasma_state: skipped (needs python3 with numpy and h5py; PYTHON=...)"; exit 0; fi
W=${PLASMA_STATE_DIR:-plasma_state_test}
rm -rf "$W" && mkdir -p "$W" && cd "$W" || exit 1
$PY "$ROOT/tests/plasma_state_file.py" . > /dev/null || { echo "plasma_state: FAILED to write the state files"; exit 1; }
fail=0
cat > rz.deck <<'DECK'
grid {
  geometry   = rz
  lambda0    = 0.8 um
  nz         = 300
  nr         = 50
  dz         = 0.02 um
  dr         = 0.1 um
  boundary_z = open
  t_end      = 0.2 fs
}
numerics {
  shape = 2
}
plasma_state {
  file        = state_rz.h5
  z_origin    = 4.5 um
  min_density = 0.01
}
species Al {
  element      = Al
  plasma_state = Al
  ppc_z = 2
  ppc_r = 2
  ppc_theta = 4
}
species H {
  element      = H
  plasma_state = H
  ppc_z = 2
  ppc_r = 2
  ppc_theta = 4
}
species electrons {
  charge = -1
  mass   = 1
  plasma_state = electrons
  ppc_z = 2
  ppc_r = 2
  ppc_theta = 4
}
output {
  every              = 1
  openpmd_every      = 100
  openpmd_fields     = rho
  openpmd_species    = all
  openpmd_precision  = double
}
DECK
sed -e 's/^  shape = 2$/  shape = 2/' -e 's/geometry   = rz/geometry   = cartesian2d/' -e 's/^  nz         = 300$/  nx         = 300/' \
    -e 's/^  nr         = 50$/  ny         = 120/' -e 's/^  dz         = 0.02 um$/  dx         = 0.02 um/' \
    -e 's/^  dr         = 0.1 um$/  dy         = 0.1 um/' -e 's/boundary_z = open/boundary_x = open/' \
    -e 's/file        = state_rz.h5/file        = state_2d.h5/' -e 's/z_origin    = 4.5 um/x_origin    = 4.5 um\n  y_origin    = 6 um/' \
    -e 's/ppc_z = 2/ppc_x = 2/' -e 's/ppc_r = 2/ppc_y = 2/' -e '/ppc_theta/d' rz.deck > 2d.deck
run() {     # label, ranks, deck, extra deck overrides ...
    l=$1; n=$2; d=$3; shift 3
    if [ "$n" = 1 ] && [ -z "$MPIRUN" ]; then "$EXE" "$d" output.dir=out_$l "$@" > $l.log 2>&1
    else $MPIRUN -np $n "$EXE" "$d" output.dir=out_$l "$@" > $l.log 2>&1; fi || { echo "plasma_state: FAILED, the run $l stopped:"; tail -5 $l.log; fail=1; return 1; }
}
chk() {     # label, check options ...
    l=$1; shift
    $PY "$ROOT/tools/plasma_state_check.py" "$@" out_$l/openpmd/data_000000.h5 --strict > check_$l.txt 2>&1
    r=$?
    sed 's/^/  /' check_$l.txt
    [ $r = 0 ] || { echo "plasma_state: FAILED, the checks of $l"; fail=1; }
}
echo "plasma_state: RZ, charge_states = mix, min_density = 0.01 n_c"
run rz_mix 1 rz.deck && chk rz_mix state_rz.h5 --origin 4.5 --species Al=Al,H=H --min-density 0.01
sed 's/^/  /' out_rz_mix/plasma_state.txt
echo "plasma_state: RZ, charge_states = round"
run rz_round 1 rz.deck plasma_state.charge_states=round plasma_state.min_density=0 && \
    chk rz_round state_rz.h5 --origin 4.5 --species Al=Al,H=H --round
echo "plasma_state: cartesian2d, mix"
run 2d_mix 1 2d.deck && chk 2d_mix state_2d.h5 --origin 4.5 6 --species Al=Al,H=H --min-density 0.01
# The implicit mover (numerics.mover = implicit) with the per-particle charge states of charge_states = mix: the ion current
# must carry q Z of every macro-ion, so Gauss's law stays exact (diag.txt max|dGauss|; with the species charge q alone the
# error grows with the ion flow).
for c in rz 2d; do
    echo "plasma_state: $c, mix, numerics.mover = implicit (Gauss's law with charge states per particle)"
    run ${c}_imp 1 $c.deck numerics.solver=irip numerics.mover=implicit numerics.shape=2 grid.t_end=2fs output.openpmd_every=0 && \
        $PY - out_${c}_imp/diag.txt <<'PY' || fail=1
import sys
a = [l.split() for l in open(sys.argv[1]) if not l.startswith('#')]
g = max(float(x[5]) for x in a)
r = max(float(x[6]) for x in a)
print("  max|dGauss| over %d steps %.1e (max|rho| %.1e)" % (int(a[-1][0]), g, r))
sys.exit(0 if len(a) > 10 and g < 1e-9 * max(r, 1.0) else 1)
PY
done
# Laser from the cut (laser.envelope = plasma_state): the file's history is a 20 fs Gaussian (tests/plasma_state_file.py);
# the same pulse through the built-in Gaussian laser (a0 from the peak intensity, delay = the peak time at the focus minus
# the focus distance) is the reference: W_field(t) of the two vacuum runs (min_density removes the plasma) must agree.
A0=$($PY -c "
import math
e, m, c, eps0, lam, I = 1.602176634e-19, 9.1093837015e-31, 299792458.0, 8.8541878128e-12, 0.8e-6, 1e22
print('%.12g' % (e * math.sqrt(2 * I / (eps0 * c)) / (m * c * 2 * math.pi * c / lam)))")
for c in rz 2d; do
    sed -e 's/t_end      = 0.2 fs/t_end      = 150 fs/' -e 's/min_density = 0.01/min_density = 1e30/' \
        -e 's/openpmd_every      = 100/openpmd_every      = 0/' -e 's/^  geometry   = rz$/  geometry   = rz\
  modes      = 2/' $c.deck > ${c}_lt.deck
    cp ${c}_lt.deck ${c}_lg.deck
    pol=''; [ $c = 2d ] && pol='  polarization = y\n'        # must be given in cartesian2d (decision 148)
    printf "laser {\n${pol}  envelope = plasma_state\n}\n" >> ${c}_lt.deck
    # focus: file z = 1 um + origin 4.5 um; delay 60 fs - 5.5 um / c; phase: the table's carrier counts from the cut,
    # the Gaussian's from its peak (omega0 60 fs)
    printf "laser {\n$pol" >> ${c}_lg.deck
    printf '  a0 = %s\n  duration = 20 fs\n  delay = %s fs\n  waist = 2 um\n  focus = 5.5 um\n  phase = %s\n' $A0 \
        $($PY -c "print('%.12g' % (60 - 5.5 / 0.299792458))") \
        $($PY -c "import math; print('%.15g' % math.fmod(60e-15 * 2 * math.pi * 299792458.0 / 0.8e-6, 2 * math.pi))") >> ${c}_lg.deck
    printf '}\n' >> ${c}_lg.deck
    echo "plasma_state: laser from the cut, $c: table of the file vs the built-in Gaussian laser"
    run ${c}_lt 1 ${c}_lt.deck && run ${c}_lg 1 ${c}_lg.deck && $PY - out_${c}_lt/diag.txt out_${c}_lg/diag.txt <<'PY' || fail=1
import sys
a = [l.split() for l in open(sys.argv[1]) if not l.startswith('#')]
b = [l.split() for l in open(sys.argv[2]) if not l.startswith('#')]
assert len(a) == len(b) and len(a) > 100, "different number of lines"
wa = [float(x[2]) for x in a]
wb = [float(x[2]) for x in b]
top = max(wb)
worst = max(abs(x - y) for x, y in zip(wa, wb)) / top
k = wb.index(top)
print("  W_field: table vs Gaussian laser, largest difference %.1e of the peak %.6e (step %d); peak energy ratio %.6f"
      % (worst, top, k, max(wa) / top))
sys.exit(0 if worst < 2e-4 else 1)
PY
    grep -h "envelope from the plasma state" ${c}_lt.log 2>/dev/null | head -1 | sed 's/^/ /'
done
if [ -n "$MPIRUN" ] && [ "$NP" -gt 1 ]; then
    echo "plasma_state: laser from the cut, rz, $NP ranks"
    if run rz_lt_np $NP rz_lt.deck; then
        if cmp -s out_rz_lt/diag.txt out_rz_lt_np/diag.txt; then echo "  diag.txt: 1 rank = $NP ranks (identical)"
        else $PY - out_rz_lt/diag.txt out_rz_lt_np/diag.txt <<'PY' || fail=1
import sys
a = [float(l.split()[2]) for l in open(sys.argv[1]) if not l.startswith('#')]
b = [float(l.split()[2]) for l in open(sys.argv[2]) if not l.startswith('#')]
w = max(abs(x - y) for x, y in zip(a, b)) / max(a)
print("  diag.txt W_field: 1 vs N ranks %.1e of the peak" % w)
sys.exit(0 if len(a) == len(b) and w < 1e-10 else 1)
PY
        fi
    fi
    for c in rz 2d; do
        echo "plasma_state: $c, mix, $NP ranks"
        run ${c}_np $NP $c.deck || continue
        if [ $c = rz ]; then chk ${c}_np state_rz.h5 --origin 4.5 --species Al=Al,H=H --min-density 0.01
        else chk ${c}_np state_2d.h5 --origin 4.5 6 --species Al=Al,H=H --min-density 0.01; fi
        if cmp -s out_${c}_mix/plasma_state.txt out_${c}_np/plasma_state.txt; then echo "  plasma_state.txt: 1 rank = $NP ranks"
        else echo "plasma_state: FAILED, plasma_state.txt differs on $NP ranks"; diff out_${c}_mix/plasma_state.txt out_${c}_np/plasma_state.txt; fail=1; fi
        $PY - out_${c}_mix/diag.txt out_${c}_np/diag.txt <<'PY' || fail=1
import sys
a = [l.split() for l in open(sys.argv[1]) if not l.startswith('#')]
b = [l.split() for l in open(sys.argv[2]) if not l.startswith('#')]
assert len(a) == len(b), "different number of lines"
worst = max(abs(float(x[c]) - float(y[c])) / max(abs(float(x[4])), 1e-300) for x, y in zip(a, b) for c in (2, 3, 4))
same = all(x[8:] == y[8:] for x, y in zip(a, b))
print("  diag.txt: 1 vs N ranks, energies %.1e of W_total, particle numbers %s" % (worst, "equal" if same else "DIFFER"))
sys.exit(0 if worst < 1e-10 and same else 1)
PY
    done
fi
[ $fail = 0 ] && echo "plasma_state: all passed" || echo "plasma_state: FAILED"
exit $fail
