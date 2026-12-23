#!/bin/bash
# iRIP with ranks along x, x + y and x + y + z at 64 and 128 ranks (decision 147, bench/irip_xy/README.md); from the checkout,
# after make MPI=1 BUILD=build-mpi on the head node:  sbatch bench/irip_xy/run_xyz.sbatch
#SBATCH -p epyc
#SBATCH -N 1
#SBATCH -n 128
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -o speed_%j.log
module load openmpi 2>/dev/null; ROOT=$PWD; mkdir -p perf; cd perf; export OMP_NUM_THREADS=1 VLPL_PROFILE=1 VLPL_PROFILE_FROM=3
echo "binary $(stat -Lc %y $ROOT/build-mpi/vlpl)"
for c in cube:64x1x1 cube:16x4x1 cube:8x8x1 cube:16x2x2 cube:8x4x2 cube:4x4x4 cube:32x4x1 cube:16x8x1 cube:32x2x2 cube:16x4x2 cube:8x4x4 cube:8x8x2 \
         long:64x1x1 long:32x2x1 long:16x4x1 long:16x2x2 long:32x4x1 long:32x2x2 long:16x8x1 long:16x4x2; do
    b=${c%%:*}; g=${c#*:}; px=${g%%x*}; r=${g#*x}; py=${r%%x*}; pz=${r#*x}; P=$((px * py * pz))
    B=""; [ $b = long ] && B="grid.nx=2048 grid.ny=128 grid.nz=128"; W=core; [ $P = 128 ] && W=hwthread; SECONDS=0
    mpirun -np $P --bind-to $W --map-by $W $ROOT/build-mpi/vlpl $ROOT/bench/irip_xy/perf.deck $B grid.mpi_x=$px grid.mpi_y=$py grid.mpi_z=$pz output.dir=o_${b}_$g > p_${b}_$g.txt 2>&1
    echo "$b $g exit=$? t=$SECONDS"
done; cd ..; sh bench/irip_xy/table.sh perf
