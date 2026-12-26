#!/bin/sh
# Run from the project root with sh tools/batchproof/check.sh.
set -eu
if [ "$#" -ne 0 ]; then
    echo "Usage: sh tools/batchproof/check.sh" >&2
    exit 1
fi
cd "$(dirname "$0")/../.."
root=$PWD
src=$root/tools/batchproof
export LEAN_NUM_THREADS=1
cd "$root/formal"
[ "$(cat lean-toolchain)" = leanprover/lean4:v4.36.0 ] || {
    echo "Use the project Lean 4.36.0 pin." >&2
    exit 1
}
for local_bin in "$root"/work/lean/lean-4.36.0-*/bin; do
    if [ -x "$local_bin/lean" ]; then
        export PATH="$local_bin:$PATH"
        break
    fi
done
bin=$(lean --print-prefix)/bin
version=$("$bin/lean" --version)
printf '%s\n' "$version"
case "$version" in
    "Lean (version 4.36.0,"*) ;;
    *) echo "Wrong Lean release." >&2; exit 1 ;;
esac
for tool in leanexport leanchecker lean4lean; do
    [ -x "$bin/$tool" ] || { echo "Missing Lean tool $tool" >&2; exit 1; }
done

mkdir -p "$root/work/batch-lean24"
out=$(mktemp -d "$root/work/batch-lean24/check.XXXXXXXX")
printf 'Fresh build directory  %s\n' "$out"
export LEAN_PATH="$out"

check_module() {
    printf 'Checking %s.lean\n' "$1"
    "$bin/lean" -j1 -DwarningAsError=true -o "$out/$1.olean" "$1.lean"
}
for name in Decision Minimum Seeds Lift; do
    check_module "$name"
done
cd "$src"
for name in Words Contrast Code Signs Local Four Capacity Sharp Panels Width Planning Seeds \
            Scalar Parity Instrument Lift Obstruction
do
    check_module "Batch$name"
done
echo "Checking the theorem contracts and controls"
if ! "$bin/lean" -j1 -DwarningAsError=true -o "$out/BatchChecks.olean" \
    BatchChecks.lean >"$out/axioms.txt"; then
    cat "$out/axioms.txt" >&2
    exit 1
fi
cat "$out/axioms.txt"

set -f
set -- $(awk '$1 == "#print" && $2 == "axioms" {print $3}' BatchChecks.lean)
[ "$#" -eq 80 ] || { echo "Wrong number of theorem requests." >&2; exit 1; }
printf 'Exporting %s theorems with all dependencies\n' "$#"
cd "$out"
"$bin/leanexport" BatchChecks -- "$@" >batch.ndjson
(cd "$root" && python3 -BS -m tools.batchproof.audit "$out")
"$bin/leanchecker" --from-export batch.ndjson
echo "Replaying the export with the independent Lean4Lean kernel"
if ! "$bin/lean4lean" --import batch.ndjson >lean4lean.log 2>&1 ||
    ! awk '/^checked [1-9][0-9]* declarations$/ { print; done++ }
           END { exit (done != 1) }' lean4lean.log
then
    cat lean4lean.log >&2
    echo "Lean4Lean did not confirm the exported proofs." >&2
    exit 1
fi
cp "$src/Rejected.lean.in" Rejected.lean
if "$bin/lean" -j1 -DwarningAsError=true Rejected.lean >rejected.log 2>&1 ||
    ! awk '
       /error:/ { errors++ }
       /error: Tactic .decide. proved that the proposition/ { answers++ }
       /^is false$/ { falsehoods++ }
       END { exit (errors != 6 || answers != 6 || falsehoods != 6) }
    ' rejected.log
then
    cat rejected.log >&2
    echo "Expected six counterexamples by computation." >&2
    exit 1
fi
echo "All six false claims were rejected."
cd "$root"
python3 -BS -m tools.batchproof.controls
echo "Fixed-batch coding thresholds and finite controls verified."
