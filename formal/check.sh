#!/bin/sh
# Run from the repository root with sh formal/check.sh.
set -eu
cd "$(dirname "$0")"
export LEAN_PATH="../work/formal/checked"
mkdir -p "$LEAN_PATH"

lean --version
for module in \
    Decision Seeds Minimum Gap Lift Static Paths Hierarchy Restriction Sharp Policy \
    Evidence Penalty Leaves Shape Convex Products Information Balanced CostBounds \
    Trade Projection Routes RowBound Hinges CostLift Digits TaggedData Tiles \
    TaggedProfiles TaggedExcess TaggedOptima TaggedFamily Affine LogProduct \
    BestProfiles Quantities RowCosts Width WidthForced PackedData PackedTags \
    PackedFacts PackedProfiles PackedExcess PackedOptima WidthCriterion ListWidth \
    ErrorCube ErrorCount ErrorTree ErrorScore OneFlag FlagPolicy FlagCounts SingleBound \
    TwoFlags TwoEligibility TwoPlans SupportDifference FlagForms ErrorBound \
    ErrorCells ErrorMatch FlagProfiles FlagAlignment PrefixCube MaskDesign MaskFamily \
    ToleranceExamples ErrorNarrow CubeProduct Neighborhood Majority Blocks Selectors \
    LabelChoice MajorityMasks ErrorFamily ErrorThreshold BinomialBound ErrorRate \
    MajorityClasses ClassSelection CoverTransfer CoverRate CoverInput OptimalGap \
    GreatestGap ErrorLimit ErrorWeights \
    Rows RowsGeometry RowsCounts RowsBound RowsLift RowsPrice RowsReach RowsFlags \
    RowsSeed RowsMiss RowsShares RowsTransport RowsVerify RowsStages RowsBranches \
    RowsFamily RowsMasks RowsChoices RowsPrune RowsRoute RowsLocal RowsPeel RowsFive \
    RowsTwin RowsNine RowsSkip RowsFirst RowsSwap RowsControls RowsLimit RowsOpening \
    RowsMass RowsNormalize RowsFreeCounts RowsRaw RowsOrientation RowsCoherence \
    RowsTwo RowsPressure RowsBalance RowsObstruction RowsSharp RowsDefect RowsException
do
    printf 'Checking %s.lean\n' "$module"
    lean -j2 -DwarningAsError=true -o "$LEAN_PATH/$module.olean" "$module.lean"
done
report="$LEAN_PATH/axioms.txt"
if ! (lean -j2 -DwarningAsError=true Check.lean &&
      lean -j2 -DwarningAsError=true Extended.lean &&
      lean -j2 -DwarningAsError=true CheckWidth.lean &&
      lean -j2 -DwarningAsError=true CheckTolerance.lean &&
      lean -j2 -DwarningAsError=true RowsCheck.lean) > "$report"
then
    cat "$report"
    exit 1
fi
cat "$report"

# Check the dependency lists printed by the pinned toolchain.
expected=$(awk '/^#print axioms / { n++ } END { print n }' \
    Check.lean Extended.lean CheckWidth.lean CheckTolerance.lean RowsCheck.lean)
if ! awk -v expected="$expected" '
    /does not depend on any axioms$/ { seen++; next }
    /depends on axioms: \[/ {
        seen++
        sub(/^.*depends on axioms: \[/, "")
        sub(/\]$/, "")
        n = split($0, deps, ", ")
        for (i = 1; i <= n; i++)
            if (deps[i] !~ /^(propext|Classical[.]choice|Quot[.]sound)$/) bad = 1
        next
    }
    { bad = 1 }
    END { exit (!seen || seen != expected || bad) }
' "$report"
then
    echo "Unexpected axiom dependency, incomplete report or unreadable output" >&2
    exit 1
fi
