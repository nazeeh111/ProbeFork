"""Check the seven-test witness by trying every complete tree in both arms."""

import json
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

N = 38
# First six tests in common, then the two alternatives. Bit i names row i.
COLUMNS = (
    168435331992,
    273906925566,
    154721139936,
    274745671424,
    240520249344,
    274875809792,
    97263135316,
    178833218220,
)
TESTS = range(7)


def fixed(arms):
    """Group named rows by their actual answer tuples on every fixed batch."""
    batches = {}
    changed_triples = []
    for size in range(8):
        for tests in combinations(TESTS, size):
            laws, names = [], []
            for rows in arms:
                cells = defaultdict(list)
                for i, row in enumerate(rows):
                    cells[tuple(row[t] for t in tests)].append(i)
                laws.append({word: len(ids) for word, ids in cells.items()})
                names.append(sorted(ids[0] for ids in cells.values() if len(ids) == 1))
            if names[0] != names[1]:
                raise ValueError(f"different diagnoses on {tests}")
            if sorted(laws[0].values()) != sorted(laws[1].values()):
                raise ValueError(f"different profiles on {tests}")
            if laws[0] != laws[1]:
                if size <= 2:
                    raise ValueError(f"different labeled laws on {tests}")
                if size == 3:
                    changed_triples.append(tests)
            if size <= 3:
                batches[tests] = names[0]
    best = max(map(len, batches.values()))
    return {
        "fixed_count": best,
        "best_batches": {
            "".join(map(str, t)): rows for t, rows in batches.items() if len(rows) == best
        },
        "different_labeled_triples": changed_triples,
    }


def branches(arms, root, bit):
    """A continuation is the next test and its two possible follow-ups."""
    for j in TESTS:
        if j == root:
            continue
        rest = [k for k in TESTS if k not in (root, j)]
        for follow in product(rest, repeat=2):
            solved = []
            for rows in arms:
                leaves = defaultdict(list)
                for i, row in enumerate(rows):
                    if row[root] == bit:
                        side = row[j]
                        leaves[side, row[follow[side]]].append(i)
                solved.append(frozenset(ids[0] for ids in leaves.values() if len(ids) == 1))
            yield (j, *follow), solved


def evaluate(n, columns):
    if not (1 <= n <= 128 and len(columns) == 8 and columns[6] != columns[7]):
        raise ValueError("expected a seven-test pair with one replacement")
    if not all(0 <= c < 1 << n for c in columns):
        raise ValueError("out-of-range column")
    arms = [[tuple(c >> i & 1 for c in (*columns[:6], e)) for i in range(n)] for e in columns[6:]]
    if any(len(set(rows)) != n for rows in arms):
        raise ValueError("repeated complete word")
    result = {"n": n, "columns": columns, **fixed(arms)}
    forced = [[], []]
    counts = [Counter(), Counter()]
    joint = Counter()
    examples = {}
    for root in TESTS:
        local = [Counter(), Counter()]
        for (p, left), (q, right) in product(branches(arms, root, 0), branches(arms, root, 1)):
            a, b = (left[i] | right[i] for i in range(2))
            local[0][a] += 1
            local[1][b] += 1
            key = len(a), len(b)
            joint[key] += 1
            if key not in examples:
                examples[key] = {
                    "tree": [root, p[0], q[0], *p[1:], *q[1:]],
                    "sets": [sorted(a), sorted(b)],
                }
        for i in range(2):
            if local[i].total() != 6**2 * 5**4:
                raise ValueError("incomplete enumeration")
            forced[i].append(max(map(len, local[i])))
            counts[i].update(local[i])
    result["complete_trees"] = counts[0].total()
    for label, scores, freq in zip(("A", "B"), forced, counts, strict=True):
        best = max(scores)
        result[label] = {
            "forced": scores,
            "optimal_sets": sorted(sorted(s) for s in freq if len(s) == best),
            "optimal_trees": sum(c for s, c in freq.items() if len(s) == best),
        }
    result["common_tree_frequencies"] = {
        f"{a},{b}": count for (a, b), count in sorted(joint.items())
    }
    result["common_tree_frontier"] = [
        examples[x, y]
        for x, y in sorted(examples)
        if not any(a >= x and b >= y and a + b > x + y for a, b in examples)
    ]
    return result


if __name__ == "__main__":
    result = evaluate(N, COLUMNS)
    data = json.dumps(result, indent=2) + "\n"
    if data != Path(__file__).with_suffix(".json").read_text():
        raise ValueError("seven-test receipt differs")
    print(
        result["complete_trees"], "trees, 128 fixed batches, fixed optimum", result["fixed_count"]
    )
    for arm in ("A", "B"):
        print(arm, result[arm])
    print("Common-tree frontier", result["common_tree_frontier"])
