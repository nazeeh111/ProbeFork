#!/bin/sh
# Run from the repository root with sh tools/refinement/check.sh.
set -eu
if [ "$#" -ne 0 ]; then
    echo "Usage: sh tools/refinement/check.sh" >&2
    exit 1
fi
cd "$(dirname "$0")/../.."
root=$PWD
export LEAN_NUM_THREADS=1
cd "$root/formal"
pin=$(cat lean-toolchain)
[ "$pin" = leanprover/lean4:v4.36.0 ] || {
    echo "The finite refinement is checked against Lean 4.36.0." >&2
    exit 1
}
# Resolve Elan in the pinned directory. A local standalone compiler works too.
if ! command -v lean >/dev/null 2>&1; then
    for local_bin in "$root"/work/lean/lean-4.36.0-*/bin; do
        if [ -x "$local_bin/lean" ]; then
            export PATH="$local_bin:$PATH"
            break
        fi
    done
fi
bin=$(lean --print-prefix)/bin
version=$("$bin/lean" --version)
printf '%s\n' "$version"
case "$version" in
    "Lean (version 4.36.0,"*) ;;
    *) echo "Wrong Lean release." >&2; exit 1 ;;
esac
for tool in leanexport leanchecker lean4lean; do
    test -x "$bin/$tool" || { echo "Missing Lean tool $tool" >&2; exit 1; }
done

mkdir -p "$root/work/deadline-lean"
out=$(mktemp -d "$root/work/deadline-lean/check.XXXXXXXX")
printf 'Fresh build directory  %s\n' "$out"
export LEAN_PATH="$out"

check_module() {
    printf 'Checking %s.lean\n' "$1"
    "$bin/lean" -j1 -DwarningAsError=true -o "$out/$1.olean" "$1.lean"
}

for name in Decision Minimum Gap Seeds Lift Static Paths Hierarchy Rows RowsLift \
    RowsPrice RowsReach RowsFlags RowsCounts RowsGeometry RowsBound RowsMiss RowsShares RowsLocal
do
    check_module "$name"
done
cd "$root/tools/namedbound"
check_module BoundMinimum
cd "$root/tools/firstdeadline"
for name in DeadlineState DeadlineWitness DeadlineCharge DeadlineBits DeadlineLedger DeadlineBound
do
    check_module "$name"
done
cd "$root/tools/refinement"
for name in RefineTrace RefineCharge RefineEstimate RefineBound; do
    check_module "$name"
done
echo "Checking the theorem contract and finite controls"
if ! "$bin/lean" -j1 -DwarningAsError=true -o "$out/RefineChecks.olean" \
    RefineChecks.lean >"$out/axioms.txt"; then
    cat "$out/axioms.txt" >&2
    exit 1
fi
cat "$out/axioms.txt"

echo "Exporting the three bounds with all their dependencies"
cd "$out"
"$bin/leanexport" RefineBound -- ProbeFork.Refinement.finite_refinement \
    ProbeFork.Refinement.forced_refinement ProbeFork.Refinement.squeeze >refinement.ndjson
python3 -BS "$root/tools/refinement/audit.py" "$out"
"$bin/leanchecker" --from-export refinement.ndjson
echo "Replaying the export with the independent Lean4Lean kernel"
if ! "$bin/lean4lean" --import refinement.ndjson >lean4lean.log 2>&1 ||
    ! awk '/^checked [1-9][0-9]* declarations$/ { print; done++ }
           END { exit (done != 1) }' lean4lean.log
then
    cat lean4lean.log >&2
    echo "Lean4Lean did not confirm the exported proofs." >&2
    exit 1
fi

# Make sure false numerical claims actually fail by computation.
cat > Rejected.lean <<'END_LEAN'
import RefineChecks

open ProbeFork ProbeFork.Refinement.Controls

set_option maxHeartbeats 2000000 in
example : 8 * (bellman a names tests 3 - bellman b names tests 3) ≤ names.length + 2^2 := by
  decide +kernel

example : 8 * 10 ≤ 62 + 2^4 := by
  decide +kernel
END_LEAN
if "$bin/lean" -j1 -DwarningAsError=true Rejected.lean >rejected.log 2>&1 ||
    ! awk '
       /error:/ { errors++ }
       /error: Tactic .decide. proved that the proposition/ { answers++ }
       /^is false$/ { falsehoods++ }
       END { exit (errors != 2 || answers != 2 || falsehoods != 2) }
    ' rejected.log
then
    cat rejected.log >&2
    echo "Expected two refutations by computation." >&2
    exit 1
fi
echo "Finite refinement verified. Both false inequalities were rejected."
