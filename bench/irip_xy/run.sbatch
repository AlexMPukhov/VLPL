#!/bin/bash
# Timing of iRIP with ranks along x only and along x and y (decision 144, bench/irip_xy/README.md) on the 128-core node epyc:
# pure MPI (one thread per rank, bound to cores), 8 .. 128 ranks, every split P = px x py with ny / py >= the guard width.
# Built on the head node first (make MPI=1 BUILD=build-mpi); this script only runs the binary.
#   sbatch bench/irip_xy/run.sbatch            (from the checkout; output in perf/)
#SBATCH -p epyc
#SBATCH -N 1
#SBATCH -n 128
#SBATCH -c 1
#SBATCH -t 05:00:00
#SBATCH -o perf_%j.log
module load openmpi 2>/dev/null
ROOT=$PWD
EXE=$ROOT/build-mpi/vlpl
mkdir -p perf && cd perf
export OMP_NUM_THREADS=1 VLPL_PROFILE=1 VLPL_PROFILE_FROM=3
lscpu | grep -E "^(CPU\(s\)|Thread|Core|Socket|Model name)"
BIND=${BIND:-core}                                     # epyc: 64 cores, 2 hardware threads each; P = 128: BIND=hwthread
echo "binary: $(stat -c %y $EXE)"
for box in ${BOXES:-cube long}; do
    case $box in
        cube) B=""; NY=256 ;;
        long) B="grid.nx=2048 grid.ny=128 grid.nz=128"; NY=128 ;;
    esac
    for P in ${RANKS:-8 16 32 64 128}; do
        for py in 1 2 4 8 16 32; do
            [ $py -gt $P ] && continue
            [ $((NY / py)) -lt 4 ] && continue           # the guard width of the deck: 2 + ceil(dx / dy) = 4
            px=$((P / py))
            o=${box}_${px}x$py
            SECONDS=0
            mpirun -np $P --bind-to $BIND --map-by $BIND $EXE $ROOT/bench/irip_xy/perf.deck $B grid.mpi_x=$px grid.mpi_y=$py \
                output.dir=o_$o > p_$o.txt 2>&1
            echo "$o exit=$? wall=${SECONDS}s"
        done
    done
done
