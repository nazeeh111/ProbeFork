#!/bin/sh
# Run from the repository root with sh tools/namedbound/check.sh.
set -eu
if [ "$#" -ne 0 ]; then
  echo "Usage: sh tools/namedbound/check.sh" >&2
  exit 1
fi
cd "$(dirname "$0")/../.."
root=$PWD

# Under Elan the pin lives in formal/. Keep the same binary in both directories.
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

# No previously compiled project files are on this invocation's search path.
mkdir -p "$root/work/named-bound"
out=$(mktemp -d "$root/work/named-bound/run.XXXXXXXX")
printf 'Build directory: %s\n' "$out"
export LEAN_PATH="$out"

check_module() {
  printf 'Checking %s.lean\n' "$1"
  "$compiler" -j1 -DwarningAsError=true -o "$out/$1.olean" "$1.lean"
}

for module in Decision Minimum Gap Seeds Lift Static Paths Hierarchy \
              Rows RowsLift RowsPrice RowsReach RowsFlags RowsCounts RowsGeometry RowsBound \
              RowsMiss RowsShares RowsTransport RowsVerify RowsFamily RowsStages; do
  check_module "$module"
done

cd "$root/tools/namedbound"
for module in BoundReplay BoundMass BoundGap BoundHorizon BoundRatio BoundMinimum \
              BoundOpposite BoundSeedNames BoundLabels BoundScalar BoundPrior BoundMinimumPrior; do
  check_module "$module"
done

printf 'Checking contracts, finite controls and transitive dependencies\n'
if ! "$compiler" -j1 -DwarningAsError=true -o "$out/BoundChecks.olean" \
  BoundChecks.lean >"$out/axioms.txt"
then
  cat "$out/axioms.txt" >&2
  exit 1
fi
cat "$out/axioms.txt"

# Check the declaration names and each axiom against an allowlist.
audit_named_dependencies() {
  awk '
    NR == FNR {
      if ($1 == "#print" && $2 == "axioms") {
        expected["\047" $3 "\047"]++
        count++
      }
      next
    }
    {
      if (expected[$1] != 1) bad = 1
      delete expected[$1]
      if ($0 ~ /^\047[^\047]+\047 does not depend on any axioms$/) next
      if ($0 !~ /^\047[^\047]+\047 depends on axioms: \[.*\]$/) { bad = 1; next }
      sub(/^.*depends on axioms: \[/, "")
      sub(/\]$/, "")
      n = split($0, deps, ", ")
      if (!n) bad = 1
      for (i = 1; i <= n; i++)
        if (deps[i] !~ /^(propext|Classical[.]choice|Quot[.]sound)$/) bad = 1
    }
    END {
      for (key in expected) bad = 1
      exit (bad || !count)
    }
  ' BoundChecks.lean "$1"
}
audit_named_dependencies "$out/axioms.txt" || {
  echo "Incomplete or unexpected dependency report." >&2
  exit 1
}
cmp axioms.txt "$out/axioms.txt" || {
  echo "The dependency report differs from tools/namedbound/axioms.txt." >&2
  exit 1
}

# Test the audit itself with truncated, duplicated and unapproved entries.
awk 'NR > 1' "$out/axioms.txt" >"$out/missing.txt"
awk 'NR == 1 { print; print; next } NR != 2' "$out/axioms.txt" >"$out/repeated.txt"
awk 'NR == 1 { print $1 " depends on axioms: [sorryAx]"; next } { print }' \
  "$out/axioms.txt" >"$out/extra.txt"
for file in missing repeated extra; do
  if audit_named_dependencies "$out/$file.txt"; then
    echo "Accepted a corrupt report: $file" >&2
    exit 1
  fi
done

# Check a false consequence with the named-isolation assumption removed.
# A failed import or timeout must not count as the expected rejection.
cd "$out"
cat > Rejected.lean <<'LEAN'
import BoundChecks
open ProbeFork ProbeFork.NamedBound.Controls

example : bellman (four 1) (List.range 4) [2, 0, 1] 1 ≤
    2 * bellman (four 6) (List.range 4) [2, 0, 1] 1 := by
  decide +kernel
LEAN
if "$compiler" -j1 -DwarningAsError=true Rejected.lean >rejected.log 2>&1 ||
   ! grep -Fq 'error: Tactic `decide` proved that the proposition' rejected.log ||
   ! grep -Fxq 'is false' rejected.log
then
  cat rejected.log >&2
  echo "The false ratio without matching names was not rejected as expected." >&2
  exit 1
fi
echo "Bounds checked. Lean rejected the false ratio. Three corrupt reports were rejected."
