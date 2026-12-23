#!/bin/sh
# The table of the timing runs of bench/irip_xy/run.sbatch: ms per step (VLPL_PROFILE, the maximum over the ranks) of the
# step (the sum of the operators), the field step (rip_cc: iRIP's passes, transforms, transposes and line solves), its
# parts, and the particles (push_deposit + migrate).   sh bench/irip_xy/table.sh perf
dir=${1:-perf}
printf "%-16s %9s %9s %9s %9s %9s %9s\n" "box_px x py" step fields transform transpose x-solve particles
for f in "$dir"/p_*.txt; do
    awk -v n="$(basename "$f" .txt | sed 's/^p_//')" '
        /profile \(/ { on = 1; next }
        on && NF >= 3 { v[$1] = $2 }
        END {
            if (!on) { printf "%-16s (no profile: %s)\n", n, "failed or running"; exit }
            s = v["push_deposit"] + v["rip_cc"] + v["migrate"] + v["tile_sort"]
            printf "%-16s %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f\n", n, s, v["rip_cc"], v["lines.transform"], v["lines.transpose"],
                   v["irip.xsolve"], v["push_deposit"] + v["migrate"]
        }' "$f"
done
