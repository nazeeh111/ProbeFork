"""Direct finite review of the named pairs. No simulator or fitted model imports."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from functools import cache
from typing import NamedTuple

from . import RECORDS, check, digest, read
from .draws import control, distance_key, exclusions

FULL = (1 << 7) - 1
TESTS = tuple(range(7))


def cells(words, mask):
    """Occupants of each labeled cell, encoded as row sets."""
    out = defaultdict(set)
    for i, word in enumerate(words):
        out[word & mask].add(i)
    return out


def singleton_rows(partition):
    return frozenset(i for block in partition.values() if len(block) == 1 for i in block)


def validate_sites(rec):
    """Reconstruct named words and the orientation of both members of each pair."""
    a, b, c = rec.arms()
    changed = {0, 1, 6, 7}
    fixed = {56, 62}
    pairs = {i for i in range(64) if (rec.pairs >> i) & 1}
    check(len(pairs) == 14 and not pairs & (changed | fixed) and rec.pairs < 1 << 64, "pairs")
    occupancy = Counter((x // 2) % 4 for x in pairs if x % 2 == 0)
    check(sum(occupancy.values()) in (10, 12) and occupancy[0] == occupancy[3]
          and occupancy[1] == occupancy[2], "paired bucket geometry")
    # Enumerate cells containing one singleton and one doubleton.
    forced = set(changed)
    forbidden = set(fixed)
    for mask in range(64):
        by_cell = defaultdict(set)
        for x in pairs | changed | fixed:
            by_cell[x & mask].add(x)
        for block in by_cell.values():
            if len(block) != 2:
                continue
            if block & changed:
                forced.update(block)
            if block & fixed:
                forbidden.update(block)
    check(not (forced & forbidden) and rec.switches == sum(1 << x for x in forced),
          "switch orientation")
    first = tuple(x + 64*e for x in sorted(changed | fixed | pairs)
                  for e in ((0, 1) if x in pairs else (int(x in (1, 6)),)))
    second = tuple(w ^ (64 if w % 64 in forced else 0) for w in first)
    check(a == first and b == second, "misaligned rows")
    check(len(set(a)) == len(set(b)) == 34 and len(set(c)) == 20, "full classes")
    check(control(rec.columns[:6], rec.columns[6]) == rec.columns[8], "control convention")
    check(cells(c, 63) == {w & 63: s for w, s in cells(c, FULL).items()},
          "original class split")
    for extra in rec.columns[6:]:
        cuts = {min(v, v ^ ((1 << 34)-1)) for v in (*rec.columns[:6], extra)}
        check(extra.bit_count() == 16 and 0 not in cuts and len(cuts) == 7, "duplicate or bias")
    return a, b


def all_batches(a, b):
    """All labeled laws through two, named winners and profiles at any order."""
    fixed_best = 0
    altered = []
    for batch in range(128):
        x, y = cells(a, batch), cells(b, batch)
        check(Counter(map(len, x.values())) == Counter(map(len, y.values())),
              "profile", batch)
        wins = singleton_rows(x)
        check(wins == singleton_rows(y), "fixed diagnoses", batch)
        if batch.bit_count() <= 3:
            fixed_best = max(fixed_best, len(wins))
            if {k: len(s) for k, s in x.items()} != {k: len(s) for k, s in y.items()}:
                altered.append(batch)
    check(altered == [67, 69], "unexpected low-order discrepancy", altered)
    return fixed_best


class Value(NamedTuple):
    wins: int
    early: int
    continuing: int


def best(values):
    wins = max(v.wins for v in values)
    maximizing = [v for v in values if v.wins == wins]
    # Each stopping rule may use a different maximizing tree.
    return Value(wins, min(v.early for v in maximizing), min(v.continuing for v in maximizing))


def openings(words, tests=TESTS):
    """Ask every possible opening. Solve its two subtrees independently."""
    def ask(live, test, left, options):
        remain = tuple(i for i in options if i != test)
        lo = tuple(w for w in live if not ((w >> test) & 1))
        hi = tuple(w for w in live if (w >> test) & 1)
        u, v = solve(lo, left-1, remain), solve(hi, left-1, remain)
        return Value(u.wins+v.wins, len(live)+u.early+v.early,
                     len(live)+u.continuing+v.continuing)

    @cache
    def solve(live, left, options):
        if len(live) <= 1:
            return Value(len(live), 0, 0)
        if not left:
            return Value(0, 0, 0)
        varying = 0
        for w in live[1:]:
            varying |= live[0] ^ w
        feasible = [i for i in options if varying & (1 << i)]
        if not feasible:
            return Value(0, 0, 0)
        answer = best([ask(live, j, left, options) for j in feasible])
        return answer if answer.wins else answer._replace(early=0)

    # Even when a test is forbidden throughout, singleton status still
    # refers to the original names. No ties are credited as new diagnoses.
    result = tuple(ask(words, j, 3, tests) for j in tests)
    solve.cache_clear()
    return result


def roles(words):
    """Locate the replacement from a single, possibly relabeled, instrument."""
    counts = [sum((w >> j) & 1 for w in words) for j in TESTS]
    odd = tuple(j for j, n in enumerate(counts) if n % 2)
    candidates = [j for j, n in enumerate(counts) if min(n, len(words)-n) == 16]
    matched = [j for j in candidates if len(singleton_rows(cells(words, FULL ^ (1 << j)))) == 6]
    check(len(matched) == 1 and len(odd) == 2, "role criterion")
    return matched[0], odd, len(candidates)


def productive(words, j, a):
    """How many two-answer cells can a final measurement help resolve?"""
    pair = (1 << j) | (1 << a)
    total = 0
    for mask in cells(words, pair).values():
        for test in TESTS:
            if test in (j, a):
                continue
            ones = sum((words[i] >> test) & 1 for i in mask)
            if ones == 1 or len(mask)-ones == 1:
                total += 1
                break
    return total


def odd_openings(words):
    """Post hoc rule. Choose uniformly among the returned tests."""
    e, odd, _ = roles(words)
    credits = {j: productive(words, j, e) for j in odd}
    return tuple(j for j in odd if credits[j] == max(credits.values()))


def doubled(q, tests):
    check(len(tests) in (1, 2), "unexpected number of tied odd tests")
    return (2 // len(tests)) * sum(q[j].wins for j in tests)


def verify_presentation(words, selected, turn):
    # Apply a signed cyclic permutation to tests and reverse the names.
    def rotate(i):
        return (i + turn) % 7
    moved = tuple(sum(((w >> j) & 1) << rotate(j) for j in TESTS) ^ (turn % 128)
                  for w in reversed(words))
    e, odd, _ = roles(moved)
    check(e == rotate(6) and sorted(odd) == sorted(map(rotate, (1, 2))), "role symmetry")
    check(sorted(odd_openings(moved)) == sorted(map(rotate, selected)), "heuristic symmetry")


def inspect(rec, seen, counter, where):
    a, b = validate_sites(rec)
    fixed_best = all_batches(a, b)
    counter["pairs"] += 1
    counter["fixed_singleton_count"] += 2*fixed_best
    lines, actions = [], []
    for letter, words, recorded in (("A", a, rec.left), ("B", b, rec.right)):
        fingerprint = distance_key(words)
        check(fingerprint not in seen, "repeated distance histogram")
        seen.add(fingerprint)
        e, odd, candidates = roles(words)
        check((e, odd) == (6, (1, 2)), "template mismatch")
        counter[f"marginal_candidates_{candidates}"] += 1
        q = openings(words)
        actions.append(q)
        ordinary = best(openings(words, tuple(j for j in TESTS if j != e)))
        eligible = best(q[:e])
        optimum = best(q)
        check(optimum.wins == recorded, "wrong forced maximum")
        check(ordinary.wins <= eligible.wins <= optimum.wins, "restriction order")
        counter["optimal"] += optimum.wins
        counter["optional_purchases"] += optimum.early
        counter["continuing_purchases"] += optimum.continuing
        counter["replacement_first"] += q[e].wins
        counter["replacement_first_optimal_arms"] += int(q[e].wins == recorded)
        counter["forbid_replacement_first"] += eligible.wins
        counter["forbid_replacement_throughout"] += ordinary.wins
        counter["best_odd"] += max(q[j].wins for j in odd)
        restricted = max(q[j].wins for j in (*odd, e))
        counter["best_odd_or_replacement"] += restricted
        counter["must_open_elsewhere"] += int(restricted < recorded)
        counter["twice_random_odd"] += doubled(q, odd)
        counter["sum_all_openings"] += sum(v.wins for v in q)
        selected = odd_openings(words)
        counter["twice_productive_odd"] += doubled(q, selected)
        counter["tied_odd_arms"] += int(len(selected) == 2)
        verify_presentation(words, selected, 2*where + int(letter == "B"))
        chosen = (e,) if q[e].wins == 4 else selected
        counter["twice_screen_then_odd"] += doubled(q, chosen)
        direct = {pair_yield(words, j, e) for j in selected}
        check(len(direct) == 1, "different yields on tied choices")
        counter["direct_odd_then_replacement"] += direct.pop()
        lines.append((rec.draw, letter, *(v.wins for v in q), *(v.early for v in q),
                      *(v.continuing for v in q), *ordinary, sum(1 << t for t in selected)))
    qa, qb = actions
    check(all(qa[j] == qb[j] for j in (0, 3, 4, 5)), "a changed ordinary opening")
    common = max(u.wins+v.wins for u, v in zip(qa, qb, strict=True))
    check(common < rec.left + rec.right, "shared optimal start")
    counter["best_shared"] += common
    counter["best_shared_no_replacement_first"] += max(qa[j].wins+qb[j].wins for j in range(6))
    return lines


def pair_yield(words, j, a):
    """Use this fixed pair and the best possible last test in each cell."""
    return sum(max(len(singleton_rows(cells(tuple(words[i] for i in group), 1 << last)))
                   for last in TESTS if last not in (j, a))
               for group in cells(words, (1 << j) | (1 << a)).values())


def tamper(entry):
    """Bypass the file checksum and make sure semantic tests still reject."""
    def change(position):
        columns = list(entry.columns)
        columns[position] ^= 1
        return replace(entry, columns=tuple(columns))

    def rename():
        columns = []
        for z in entry.columns:
            columns.append((z & ~3) | ((z & 1) << 1) | ((z & 2) >> 1))
        return replace(entry, columns=tuple(columns))

    corruptions = {
        "ordinary_site": replace(entry, pairs=entry.pairs ^ 1),
        "switch_mask": replace(entry, switches=entry.switches ^ 1),
        "common_test": change(3),
        "first_arm": change(6),
        "second_arm": change(7),
        "control": change(8),
        "draw_order_naming": rename(),
        "count_label": replace(entry, left=entry.left+1),
        "duplicate_arm": entry,
    }
    caught = {}
    for tag, bad in corruptions.items():
        seen = {distance_key(entry.arms()[0])} if tag == "duplicate_arm" else set()
        try:
            inspect(bad, seen, Counter(), 0)
        except ValueError as exc:
            caught[tag] = exc.args[0]
    check(corruptions.keys() == caught.keys(), "accepted altered record")
    return caught


def run():
    rows = read()
    seen = exclusions()
    cases = {"equal": Counter(), "different": Counter()}
    fields = ["draw", "arm", *(f"{v}{j}" for v in ("q", "stop", "continue") for j in TESTS),
              "no_e", "no_e_stop", "no_e_continue", "odd_choice_mask"]
    ledger = ["\t".join(fields) + "\n"]
    mode_counts = Counter()
    for where, record in enumerate(rows):
        group = "equal" if record.left == record.right else "different"
        mode_counts[f"{record.left}_{record.right}"] += 1
        for line in inspect(record, seen, cases[group], where):
            check(len(line) == len(fields), "ledger columns")
            ledger.append("\t".join(map(str, line)) + "\n")
    aggregate = cases["equal"] + cases["different"]
    # Counter addition omits zero entries. Expose measured zeros too.
    cases["all"] = aggregate
    keys = set().union(*cases.values())
    strata = {k: {name: v[name] for name in sorted(keys)} for k, v in cases.items()}
    blob = "".join(ledger).encode("ascii")
    count = len(rows)
    result = dict(records=RECORDS, ledger=digest(blob), positions=2*count*34,
                  batch_comparisons=128*count, forced_values=7*2*count,
                  distinct_arms=2*count, spectra=dict(mode_counts),
                  controls=strata, detected_changes=tamper(rows[0]))
    return blob, result
