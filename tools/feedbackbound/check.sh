#!/bin/sh
# Run from the repository root with sh tools/feedbackbound/check.sh.
set -eu
if [ "$#" -ne 0 ]; then
    echo "Usage: sh tools/feedbackbound/check.sh" >&2
    exit 1
fi
cd "$(dirname "$0")/../.."
root=$PWD
src=$root/tools/feedbackbound
export LEAN_NUM_THREADS=1
cd "$root/formal"
[ "$(cat lean-toolchain)" = leanprover/lean4:v4.36.0 ] || {
    echo "Use the project Lean 4.36.0 pin." >&2
    exit 1
}
# Prefer an unpacked local release, with the pinned Elan toolchain as fallback.
for local_bin in "$root"/work/lean/lean-4.36.0-*/bin; do
    if [ -x "$local_bin/lean" ]; then
        export PATH="$local_bin:$PATH"
        break
    fi
done
prefix=$(lean --print-prefix)
bin=$prefix/bin
version=$("$bin/lean" --version)
printf '%s\n' "$version"
case "$version" in
    "Lean (version 4.36.0,"*) ;;
    *) echo "Wrong Lean release." >&2; exit 1 ;;
esac
for tool in leanexport leanchecker lean4lean; do
    [ -x "$bin/$tool" ] || { echo "Missing Lean tool $tool" >&2; exit 1; }
done

mkdir -p "$root/work/feedback-lean"
out=$(mktemp -d "$root/work/feedback-lean/check.XXXXXXXX")
printf 'Fresh build directory  %s\n' "$out"
export LEAN_PATH="$out"

check_module() {
    printf 'Checking %s.lean\n' "$1"
    "$bin/lean" -j1 -DwarningAsError=true -o "$out/$1.olean" "$1.lean"
}
for name in Decision Minimum Seeds Lift Static Paths Hierarchy Rows RowsLift \
    RowsPrice RowsReach RowsFlags
do
    check_module "$name"
done
cd "$root/tools/namedbound"
check_module BoundReplay
check_module BoundMass
cd "$src"
for name in FeedbackValue FeedbackBound FeedbackUnnamed FeedbackTradeoff FeedbackLift \
    FeedbackFamily FeedbackSharp FeedbackClassCell FeedbackClasses
do
    check_module "$name"
done
echo "Checking the theorem contracts and controls"
if ! "$bin/lean" -j1 -DwarningAsError=true -o "$out/FeedbackChecks.olean" \
    FeedbackChecks.lean >"$out/axioms.txt"; then
    cat "$out/axioms.txt" >&2
    exit 1
fi
cat "$out/axioms.txt"

# Pass each requested theorem separately, with shell globbing disabled.
set -f
set -- $(awk '$1 == "#print" && $2 == "axioms" {print $3}' FeedbackChecks.lean)
[ "$#" -eq 67 ] || { echo "Wrong number of theorem requests." >&2; exit 1; }
printf 'Exporting %s theorems with all dependencies\n' "$#"
cd "$out"
"$bin/leanexport" FeedbackChecks -- "$@" >feedback.ndjson
(cd "$root" && python3 -BS -m tools.feedbackbound.audit "$out")
"$bin/leanchecker" --from-export feedback.ndjson
echo "Replaying the export with the independent Lean4Lean kernel"
if ! "$bin/lean4lean" --import feedback.ndjson >lean4lean.log 2>&1 ||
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
       END { exit (errors != 4 || answers != 4 || falsehoods != 4) }
    ' rejected.log
then
    cat rejected.log >&2
    echo "Expected four refutations by computation." >&2
    exit 1
fi
echo "All four false claims were rejected."
cd "$root"
python3 -BS -m tools.feedbackbound.controls
echo "Feedback bounds and finite controls verified."
