#!/bin/sh
# Run from the repository root with sh tools/firstdeadline/check.sh.
set -eu
if [ "$#" -ne 0 ]; then
  echo "Usage: sh tools/firstdeadline/check.sh" >&2
  exit 1
fi
cd "$(dirname "$0")/../.."
root=$PWD

# Resolve the toolchain in the directory containing the Elan pin.
cd "$root/formal"
pin=$(cat lean-toolchain)
prefix=$(lean --print-prefix)
compiler="$prefix/bin/lean"
version=$("$compiler" --version)
printf '%s\n' "$version"
case "$version" in
  "Lean (version ${pin##*:v},"*) ;;
  *) echo "Use the Lean release specified by formal/lean-toolchain." >&2; exit 1 ;;
esac

mkdir -p "$root/work/named-bound/deadline"
out=$(mktemp -d "$root/work/named-bound/deadline/run.XXXXXXXX")
printf 'Build directory: %s\n' "$out"
export LEAN_PATH="$out"

check_module() {
  printf 'Checking %s.lean\n' "$1"
  "$compiler" -j1 -DwarningAsError=true -o "$out/$1.olean" "$1.lean"
}

for module in Decision Minimum Gap Seeds Lift Static Paths Hierarchy \
              Rows RowsLift RowsPrice RowsReach RowsFlags RowsCounts \
              RowsGeometry RowsBound RowsMiss RowsShares RowsLocal; do
  check_module "$module"
done

# The 30-row positive control is shared with the ratio package.
cd "$root/tools/namedbound"
check_module BoundMinimum
cd "$root/tools/firstdeadline"
for module in DeadlineState DeadlineWitness DeadlineCharge DeadlineBits \
              DeadlineLedger DeadlineBound DeadlineControl; do
  check_module "$module"
done
printf 'Checking contracts, positive and negative controls and dependencies\n'
if ! "$compiler" -j1 -DwarningAsError=true -o "$out/DeadlineChecks.olean" \
  DeadlineChecks.lean >"$out/axioms.txt"
then
  cat "$out/axioms.txt" >&2
  exit 1
fi
cat "$out/axioms.txt"

# Require one report in order for every listed declaration. Only the three
# standard logical axioms are allowed, then check the pinned transcript.
audit_dependencies() {
  awk '
    NR == FNR {
      if ($1 == "#print" && $2 == "axioms") expected[++n] = "\047" $3 "\047"
      next
    }
    {
      if ($1 != expected[++i] || seen[$1]++) bad = 1
      if ($0 ~ /^\047[^\047]+\047 does not depend on any axioms$/) next
      if ($0 !~ /^\047[^\047]+\047 depends on axioms: \[.*\]$/) { bad = 1; next }
      sub(/^.*depends on axioms: \[/, "")
      sub(/\]$/, "")
      k = split($0, deps, ", ")
      if (!k) bad = 1
      for (j = 1; j <= k; j++)
        if (deps[j] !~ /^(propext|Classical[.]choice|Quot[.]sound)$/) bad = 1
    }
    END { exit (bad || !n || n != i) }
  ' DeadlineChecks.lean "$1"
}
audit_dependencies "$out/axioms.txt" || {
  echo "Unexpected or incomplete dependency report." >&2
  exit 1
}
cmp axioms.txt "$out/axioms.txt"
awk 'NR == 1 { print $1 " depends on axioms: [sorryAx]"; next } { print }' \
  "$out/axioms.txt" >"$out/extra.txt"
awk 'NR > 1' "$out/axioms.txt" >"$out/missing.txt"
for report in extra missing; do
  if audit_dependencies "$out/$report.txt"; then
    echo "Accepted a corrupt report: $report" >&2
    exit 1
  fi
done

# Recompute two pairs' scores. The first lacks the required count
# match, the second the named match. Check for actual false propositions.
cd "$out"
cat > Rejected.lean <<'LEAN'
import DeadlineChecks
open ProbeFork ProbeFork.Deadline.Controls

set_option maxHeartbeats 2000000 in
example : 6 * (bellman a rows menu 3 - bellman b rows menu 3) < rows.length := by
  decide +kernel

set_option maxHeartbeats 2000000 in
example : 6 * (bellman (exchanged 9) rows menu 3 -
    bellman (exchanged 6) rows menu 3) < rows.length := by
  decide +kernel
LEAN
if "$compiler" -j1 -DwarningAsError=true Rejected.lean >rejected.log 2>&1 ||
   ! awk '
     /error:/ { errors++ }
     /error: Tactic `decide` proved that the proposition/ { decisions++ }
     /^is false$/ { proved++ }
     END { exit (errors != 2 || decisions != 2 || proved != 2) }
   ' rejected.log
then
  cat rejected.log >&2
  echo "Expected two rejected inequalities after dropping individual hypotheses." >&2
  exit 1
fi
echo "Deadline bounds checked. Lean rejected both false inequalities and both bad reports were rejected."
