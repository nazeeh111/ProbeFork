#!/bin/sh
# Rebuild in a fresh directory and check both theorems and counterexamples.
set -eu
[ "$#" -eq 0 ] || { echo "Usage: sh tools/leafproof/check.sh" >&2; exit 1; }
cd "$(dirname "$0")/../.."
root=$PWD
src=$root/tools/leafproof
export LEAN_NUM_THREADS=1
cd "$root/formal"
[ "$(cat lean-toolchain)" = leanprover/lean4:v4.36.0 ] || {
    echo "Wrong Lean pin." >&2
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
    *) echo "Use Lean 4.36.0." >&2; exit 1 ;;
esac
for tool in leanexport leanchecker lean4lean; do
    [ -x "$bin/$tool" ] || { echo "Missing Lean tool $tool" >&2; exit 1; }
done

mkdir -p "$root/work/leafproof26"
out=$(mktemp -d "$root/work/leafproof26/check.XXXXXXXX")
export LEAN_PATH="$out"
compile_module() {
    "$bin/lean" -j1 -DwarningAsError=true -o "$out/$1.olean" "$1.lean"
}
echo "Compiling Decision, LeafRule, LeafPlanning, LeafProbes and LeafChecks"
compile_module Decision
cd "$src"
for name in LeafRule LeafPlanning LeafProbes; do
    compile_module "$name"
done
if ! compile_module LeafChecks >"$out/axioms.txt"; then
    cat "$out/axioms.txt" >&2
    exit 1
fi
cat "$out/axioms.txt"
set -f
set -- $(awk '$1 == "#print" && $2 == "axioms" {print $3}' LeafChecks.lean)
[ "$#" -eq 9 ] || { echo "Wrong root count." >&2; exit 1; }
cd "$out"
"$bin/leanexport" LeafChecks -- "$@" >leaf.ndjson
(cd "$root" && python3 -BS -m tools.leafproof.audit "$out")
"$bin/leanchecker" --from-export leaf.ndjson
echo "Replaying with the independent Lean4Lean kernel"
if ! "$bin/lean4lean" --import leaf.ndjson >kernel.log 2>&1 ||
    ! awk '/^checked [1-9][0-9]* declarations$/ { print; done++ }
           END { exit (done != 1) }' kernel.log
then
    cat kernel.log >&2
    echo "No complete Lean4Lean replay." >&2
    exit 1
fi

cp "$src/Rejected.lean.in" Rejected.lean
if "$bin/lean" -j1 -DwarningAsError=true Rejected.lean >rejected.log 2>&1 ||
    ! awk '
       /error:/ { errors++ }
       /error: Tactic .decide. proved that the proposition/ { answers++ }
       /^is false$/ { falsehoods++ }
       END { exit (errors != 4 || answers != 4 || falsehoods != 4) }
    ' rejected.log
then
    cat rejected.log >&2
    echo "Expected exactly four refutations by computation." >&2
    exit 1
fi
echo "All four false declarations were rejected."
cd "$root"
python3 -BS -m tools.leafproof.audit
