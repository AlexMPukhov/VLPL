# iRIP with ranks along x and y: timing (decision 144)

`perf.deck`: a warm plasma (4 n_c, electrons 2 per cell, fixed ions) filling a box with h_perp = c dt / 2 (beyond RIP-CC's
Courant limit), periodic y, z, open x, shape 2, 13 steps. Two boxes of 33.5 M cells: `cube` 512 x 256 x 256 and `long`
2048 x 128 x 128 (`grid.nx=2048 grid.ny=128 grid.nz=128`).

`run.sbatch`: on the 128-core node `epyc` of the CPU cluster, pure MPI (one thread per rank, bound to cores), P = 8 .. 128 ranks,
every split px x py with ny / py >= 4 (the guard width). `VLPL_PROFILE=1` (steps 3 .. 13) gives the time per step of each
operator and of the parts of the iRIP solve: `lines.transform` (the DFTs in y and z), `lines.transpose` (the all-to-alls
within the columns along y, pack and unpack included), `irip.xsolve` (the partitioned line solves along x with their
allgather in the row along x); the particle push and deposit are the `PushDeposit` operator.

    make MPI=1 BUILD=build-mpi            # on the head node
    sbatch bench/irip_xy/run.sbatch       # BOXES="cube long", RANKS="8 16 32 64 128" to choose
    sh bench/irip_xy/table.sh perf        # the table of docs/specs/implicit_rip.md

`run_xyz.sbatch`: x only, x + y and x + y + z at 64 and 128 ranks (decision 147).

Results: docs/specs/implicit_rip.md "MPI along y", decision 144.
