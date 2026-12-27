#!/bin/sh
# Rank grids along x, y and z of the iRIP solver against one rank, for options whose state crosses the rank boundaries:
#   sh tests/mpi_grid.sh [exe] [mpirun]          (from the repository root; up to MAXR = 8 ranks at a time)
#   CASES="wmed hcoll" sh tests/mpi_grid.sh ...   only these cases (one cluster job per case)
#   GRIDS="4x1x1 2x2x1"                           other rank grids
# Every table of a run is compared with the one-rank run column by column, each column relative to its own largest value (a
# small energy is not hidden behind a large one). Exit 1 if a comparison fails.
EXE=${1:-build-mpi/vlpl}; MPIRUN=${2:-mpirun --oversubscribe --bind-to none}
OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}; export OMP_NUM_THREADS
GRIDS=${GRIDS:-"4x1x1 2x2x1 1x4x1 2x4x1 2x1x2 1x1x4 1x2x4 2x2x2"}
MAXR=${MAXR:-8}                 # ranks running at the same time (the cores of the job)
OUT=${OUT:-mpi_grid_out}; mkdir -p "$OUT"
BAD=$OUT/failed.$$; rm -f "$BAD"

# tcmp <ref> <run> <columns, 1-based, comma separated> <limit> <label>
tcmp() {
    awk -v cols="$3" -v lim="$4" -v lab="$5" '
        /^#/ || NF == 0 { next }
        FNR == NR { for (c = 1; c <= NF; ++c) A[FNR, c] = $c; na++; next }
        { for (c = 1; c <= NF; ++c) B[FNR, c] = $c; nb++; r[nb] = FNR }
        END {
            n = split(cols, C, ","); w = 0; wc = 0
            for (q = 1; q <= n; ++q) {
                c = C[q]; m = 0; e = 0
                for (l = 1; l <= nb; ++l) {
                    x = A[r[l], c]; y = B[r[l], c]
                    if (x != x + 0 || y != y + 0) e = 1e300
                    if (x < 0) ax = -x; else ax = x
                    d = x - y; if (d < 0) d = -d
                    if (ax > m) m = ax
                    if (d > e) e = d
                }
                v = m > 0 ? e / m : e
                if (v > w) { w = v; wc = c }
            }
            ok = na == nb && nb > 1 && w <= lim
            printf "%-92s %s  %.1e (column %d, limit %.0e, %d lines)\n", lab, ok ? "ok  " : "FAIL", w, wc, lim, nb
            exit !ok
        }' "$1" "$2" || echo "$5" >> "$BAD"
}
# the largest value of column 6 of diag.txt (max |change of the Gauss residual|)
gauss() {
    awk -v lim="$2" -v lab="$3" '/^#/ || NF == 0 { next } { if ($6 + 0 > m) m = $6 + 0; n++ }
        END { ok = n > 1 && m <= lim; printf "%-92s %s  Gauss law %.1e (limit %.0e)\n", lab, ok ? "ok  " : "FAIL", m, lim; exit !ok }' \
        "$1/diag.txt" || echo "$3" >> "$BAD"
}
run() {       # ranks, output directory, arguments
    n=$1; o=$2; shift 2
    case "$*" in *--restart*) ;; *) rm -f "$o/diag.txt" ;; esac    # no comparison with the tables of an earlier run
    $MPIRUN -np "$n" "$EXE" "$@" output.dir="$o" > "$o.log" 2>&1 || { echo "FAIL: run $o: $(grep -i error "$o.log" | head -1)"; echo "run $o" >> "$BAD"; return 1; }
}
# grid_case <name> <label> <Gauss limit> <"file:columns:limit ..."> arguments
grid_case() {
    nm=$1; lab=$2; gl=$3; tabs=$4; shift 4
    case " ${CASES:-$nm} " in *" $nm "*) ;; *) return ;; esac
    run 1 "$OUT/${nm}_1" "$@" &
    used=1
    for g in $GRIDS; do
        px=${g%%x*}; r=${g#*x}; py=${r%%x*}; pz=${r#*x}; n=$((px * py * pz))
        [ $((used + n)) -gt "$MAXR" ] && { wait; used=0; }
        run "$n" "$OUT/${nm}_$g" "$@" grid.mpi_x="$px" grid.mpi_y="$py" grid.mpi_z="$pz" &
        used=$((used + n))
    done
    wait
    gauss "$OUT/${nm}_1" "$gl" "$lab, 1 rank"
    for g in $GRIDS; do
        o=$OUT/${nm}_$g
        gauss "$o" "$gl" "$lab, $g ranks"
        tcmp "$OUT/${nm}_1/diag.txt" "$o/diag.txt" 9,10 0 "$lab, $g ranks: particle numbers"
        for t in $tabs; do
            f=${t%%:*}; r=${t#*:}
            tcmp "$OUT/${nm}_1/$f" "$o/$f" "${r%%:*}" "${r#*:}" "$lab, $g ranks: $f"
        done
    done
}

I=numerics.solver=irip; MT=numerics.medium_tol=1e-13
S="examples/streaming_plasma.deck $I numerics.shape=2 grid.dy=0.25um grid.dz=0.25um"
H="hybrid.density=4 hybrid.mass=1836.15267343 hybrid.collision_frequency=0.1 hybrid.every=1"
# a laser in a Drude medium that fills the window: the entering column takes the charge of the polarized medium at its left
# neighbour, -div P, from P(j - 1) and P(k - 1) (window.cpp)
W="examples/lwfa_window.deck $I $MT grid.nx=48 grid.ny=32 grid.nz=32 grid.dy=0.04um grid.dz=0.04um grid.t_end=22fs laser.waist=0.3um
   laser.waist_z=0.3um laser.duration=2.5fs output.slice_every=0 output.every=30 medium.density=0.5 window.start=11fs window.velocity=0.3"

grid_case wmed "Drude medium, window 0.3 c, pml y z" 1e-12 "diag.txt:3,4,5:1e-10 medium.txt:3:1e-10" $W \
    grid.boundary_y=pml grid.boundary_z=pml pml.cells=4 "medium.profile=abs(y - 0.64 um) < 0.24 um && abs(z - 0.64 um) < 0.24 um"
grid_case wmedp "Drude medium, window 0.3 c, periodic y z" 1e-12 "diag.txt:3,4,5:1e-10 medium.txt:3:1e-10" $W
grid_case hcoll "hybrid markers with collisions" 1e-12 "diag.txt:3,4,5:1e-9 hybrid.txt:4,5,6:1e-8" $S $MT $H grid.ny=32 grid.nz=32 \
    grid.nx=64 grid.t_end=30fs output.every=3 "species electrons.uth_y=0.3" "species electrons.uth_z=0.3" "hybrid.T_e=1000 eV" \
    "hybrid.T_i=500 eV" "hybrid.profile=(x > 10 um + 0.5 * y) * (x < 18 um)"
grid_case hheat "hybrid markers: heat exchange, heat conduction" 1e-12 "diag.txt:3,4,5:1e-9 hybrid.txt:4,5,6:1e-8" $S $MT $H \
    hybrid.collision_frequency=spitzer grid.ny=32 grid.nz=32 grid.nx=64 grid.t_end=30fs output.every=3 "species electrons.uth_y=0.3" \
    "species electrons.uth_z=0.3" "hybrid.T_e=1000 eV" "hybrid.T_i=100 eV" "hybrid.profile=(x > 10 um + 0.5 * y) * (x < 18 um)"
grid_case pmlz "periodic y, pml z" 1e-12 "diag.txt:3,4,5:1e-10" $S grid.ny=32 grid.nz=32 grid.nx=128 grid.t_end=60fs output.every=6 \
    grid.boundary_z=pml pml.cells=6 "species electrons.uth_y=0.3" "species electrons.uth_z=0.3"
grid_case pmly "pml y, periodic z" 1e-12 "diag.txt:3,4,5:1e-10" $S grid.ny=32 grid.nz=32 grid.nx=128 grid.t_end=60fs output.every=6 \
    grid.boundary_y=pml pml.cells=6 "species electrons.uth_y=0.3" "species electrons.uth_z=0.3"

U="species electrons.uth_y=0.3"; V="species electrons.uth_z=0.3"
B="$S grid.ny=32 grid.nz=32 grid.nx=128 output.every=6"
MED="medium.profile=(x > 10 um + 0.3 * y + 0.4 * z) * (x < 22 um)"
grid_case o5pml "closure o5, pml y z" 1e-12 "diag.txt:3,4,5:1e-10" $B numerics.closure=o5 grid.boundary_y=pml grid.boundary_z=pml \
    pml.cells=6 grid.t_end=60fs "$U" "$V"
grid_case filt "projection filter, open x" 1e-12 "diag.txt:3,4,5:1e-9" $B numerics.filter_passes=1 grid.boundary_x=open grid.t_end=60fs \
    "$U" "$V"
# small: the medium is solved to 1e-13 in every iteration of the mover (24 s per step on one rank; ppc = 1, 32 cells in x)
P1="species electrons.ppc_x=1"; P2="species electrons.ppc_y=1"; P3="species electrons.ppc_z=1"
Q1="species protons.ppc_x=1"; Q2="species protons.ppc_y=1"; Q3="species protons.ppc_z=1"
grid_case mover "implicit mover, Drude medium with slanted faces" 1e-12 "diag.txt:3,4,5:1e-9 medium.txt:3:1e-9" $S $MT grid.nx=32 \
    grid.ny=32 grid.nz=32 output.every=1 grid.t_end=13fs numerics.mover=implicit numerics.mover_tol=1e-11 medium.density=0.5 "$MED" \
    "$P1" "$P2" "$P3" "$Q1" "$Q2" "$Q3" "$U" "$V"
grid_case metal "metal block with slanted faces" 1e-12 "diag.txt:3,4,5:1e-10" $B "metal.function=(x - 10 um - 0.3 * y - 0.4 * z) * (22 um - x)" \
    grid.t_end=40fs "$U" "$V"
grid_case tfsf "oblique focused laser (TFSF) onto a slab" 1e-10 "diag.txt:3,4,5:1e-9" examples/tfsf_oblique.deck $I grid.nx=240 \
    grid.dx=0.05um grid.ny=48 grid.dy=0.2um grid.nz=32 grid.dz=0.2um laser.waist_z=1.5um grid.t_end=45fs output.every=45 \
    "species electrons.density=0.5" "species protons.density=0.5"
grid_case side "side tube, pml y z, closure o5" 1e-11 "diag.txt:3,4,5:1e-9" examples/side_wave.deck $I numerics.closure=o5 grid.t_end=24fs \
    output.every=24
grid_case fly "flying focus through the side tube, window" 1e-10 "diag.txt:3,4,5:1e-9" examples/side_flying_focus.deck $I grid.t_end=6fs \
    output.every=10
grid_case boost "laser wakefield in the boosted frame" 1e-10 "diag.txt:3,4,5:1e-9" examples/lwfa_boost.deck $I grid.t_end=60fs
grid_case coll "collisions and impact ionization" 1e-12 "diag.txt:3,4,5:1e-10" $B "collisions.species1=electrons" "collisions.species2=electrons" \
    grid.t_end=30fs "$U" "$V"
cat > "$OUT/beams.deck" <<'E'
grid {
  lambda0    = 0.8 um
  nx         = 128
  ny         = 32
  nz         = 32
  dx         = 0.05 um
  dy         = 0.2 um
  dz         = 0.2 um
  boundary_x = open
  t_end      = 8 fs
}
numerics {
  solver        = irip
  slice_neutral = true
  beam_split    = true
  filter_passes = 2
  filter_axes   = x
  free_space    = true
  shape         = 2
}
species eb {
  charge  = -1
  mass    = 1
  density = 0.05
  ux      = 400
  ppc_x   = 2
  ppc_y   = 2
  ppc_z   = 2
  density_function = gauss(x - 1.6 um, 0.3 um) * gauss(sqrt((y - 3.2 um)^2 + (z - 3.2 um)^2), 0.5 um) * (abs(x - 1.6 um) < 1.4 um) * (sqrt((y - 3.2 um)^2 + (z - 3.2 um)^2) < 2 um)
  self_field = true
}
species pb {
  charge  = 1
  mass    = 1
  density = 0.05
  ux      = -400
  ppc_x   = 2
  ppc_y   = 2
  ppc_z   = 2
  density_function = gauss(x - 4.8 um, 0.3 um) * gauss(sqrt((y - 3.2 um)^2 + (z - 3.2 um)^2), 0.5 um) * (abs(x - 4.8 um) < 1.4 um) * (sqrt((y - 3.2 um)^2 + (z - 3.2 um)^2) < 2 um)
  self_field = true
}
luminosity {
  species1 = eb
  species2 = pb
}
output {
  every = 10
}
E
grid_case beams "colliding beams, free-space boundaries, luminosity" 1e-1 "diag.txt:3,4,5:1e-9 lumi_lumi.txt:3,4,5:1e-8" "$OUT/beams.deck"

# a checkpoint of one rank grid continued on others, against the uninterrupted run (needs HDF5)
case " ${CASES:-restart} " in *" restart "*)
    R="$B medium.density=0.5 $MT grid.t_end=40fs output.every=3"
    run 1 "$OUT/restart_1" $R "$MED" "$U" "$V"
    run 8 "$OUT/restart_w" $R "$MED" "$U" "$V" grid.mpi_x=2 grid.mpi_y=2 grid.mpi_z=2 checkpoint.every=6 grid.t_end=20fs
    for g in 2x1x4 1x4x2 1x1x1 3x1x1; do
        px=${g%%x*}; r=${g#*x}; py=${r%%x*}; pz=${r#*x}; o=$OUT/restart_$g
        rm -rf "$o"; cp -r "$OUT/restart_w" "$o"
        run $((px * py * pz)) "$o" $R "$MED" "$U" "$V" grid.mpi_x=$px grid.mpi_y=$py grid.mpi_z=$pz --restart latest || continue
        tcmp "$OUT/restart_1/diag.txt" "$o/diag.txt" 3,4,5,9,10 1e-9 "checkpoint of 2x2x2 continued on $g ranks"
    done ;;
esac

if [ -f "$BAD" ]; then echo "mpi_grid: $(wc -l < "$BAD") failed"; rm -f "$BAD"; exit 1; fi
echo "mpi_grid: all comparisons ok"
