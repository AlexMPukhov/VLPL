#!/bin/sh
# An error found on one rank only must end the whole run, not hang it (Comm::error_exit, main.cpp): a vacuum RZ box
# 12.8 um x 4.8 um (rip_cc, dz = 0.05 um < dr = 0.1 um, below the rip_cc stability limit) with a dielectric whose eps
# function falls below 1 only at z > 10 um. On 2 ranks along z only the rank holding z > 6.4 um throws ("eps < 1 from
# an eps function") while the other waits in a collective. Before, the run hung until the job's time limit; now it
# stops within the 30 s grace time with a non-zero exit code. On 1 rank the same deck stops with exit code 2 at once
# (reference: the refusal itself).
#   make MPI=1 BUILD=build-mpi && sh tests/mpi_error.sh build-mpi/vlpl
EXE=${1:-build-mpi/vlpl}
MPIRUN=${MPIRUN:-mpirun --oversubscribe}
export OMP_NUM_THREADS=1
fail=0
cat > mpi_err.deck <<'DECK'
grid {
  geometry   = rz
  modes      = 1
  lambda0    = 0.8 um
  nz         = 256
  nr         = 48
  dz         = 0.05 um
  dr         = 0.1 um
  boundary_z = open
  boundary_r = absorbing
  r_absorber_cells = 8
  t_end      = 5 fs
}
numerics {
  solver = rip_cc
}
dielectric a {
  r_in    = 0.4 um
  r_out   = 1.7 um
  z_start = 0.3 um
  z_end   = 12.5 um
  eps     = z > 10um ? 0.5 : 1.5
}
DECK
for np in 1 2; do
    s=$(date +%s)
    timeout 300 $MPIRUN -np $np $EXE mpi_err.deck output.dir=mpi_err_$np > mpi_err_$np.log 2>&1
    e=$?
    t=$(( $(date +%s) - s ))
    if [ $e -ne 0 ] && [ $e -ne 124 ] && grep -q "eps < 1 from an eps function" mpi_err_$np.log; then
        echo "mpi_error ($np ranks, eps < 1 on one rank only): stopped with exit code $e after $t s ok"
    else
        echo "mpi_error ($np ranks): exit code $e after $t s (124 = hung until the timeout) FAIL"
        tail -5 mpi_err_$np.log
        fail=1
    fi
done
exit $fail
