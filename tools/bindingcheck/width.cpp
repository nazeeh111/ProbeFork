// Extend the six-test placement census with readings of the successful rows.
// Reuse its materialization, feasibility filters and Bellman calculation.
#define main sixcheck_entry
#include "../sixcheck/enumerate.cpp"
#undef main

namespace {
struct Columns {
    std::vector<Sites> cells;
    explicit Columns(int mask) {
        for (int v = 0; v < 32; ++v)
            if (!(v & ~mask)) cells.push_back(cell(mask, v));
    }

    int count(Sites arm) const {
        int value = 0;
        for (Sites c : cells) value += one(c & arm);
        return value;
    }
};

// The number of winners giving e=1 depends only on the positive half of
// the support, independently of the chosen doubleton alignment.
struct Tests {
    std::vector<Columns> triples, quartets;
    Tests() {
        for (int mask = 0; mask < 32; ++mask) {
            if (size(mask) == 2) triples.emplace_back(mask);
            if (size(mask) == 3) quartets.emplace_back(mask);
        }
    }
    static bool marginal(const std::vector<Columns>& tests, Sites a, Sites b) {
        for (const auto& t : tests) if (t.count(a) != t.count(b)) return false;
        return true;
    }
};

// Compare the per-name certificate vectors of all names giving e=1.
// The global vector multiset agrees by the naming test, so this also
// compares the vectors of the names giving e=0. Each bit is a test set.
using Signatures = std::array<Full, 32>;

Signatures signatures(const Arm& singles, Sites doubles) {
    Signatures result{};
    const Sites plus = singles[1] | doubles, minus = singles[0] | doubles;
    for (int mask = 0; mask < 32; ++mask) {
        for (int v = 0; v < 32; ++v) {
            if (v & ~mask) continue;
            const Sites s = cell(mask, v);
            if (!one(s & plus)) continue;
            int i = 0;
            while (!(site(i) & s & plus)) ++i;
            result[i] |= Full{1} << (mask + 32);
            if (!(s & minus)) result[i] |= Full{1} << mask;
        }
    }
    return result;
}

bool same(Signatures a, Signatures b, Full keep) {
    for (Full& x : a) x &= keep;
    for (Full& x : b) x &= keep;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return a == b;
}

struct Comparison {
    bool marginal{}, joint_e{}, local{}, full{}, fourth{}, all{};
    Comparison(const Tests& t, const Pattern& p, Sites d) {
        const Sites x = p.left[1] | d, y = p.right[1] | d;
        marginal = Tests::marginal(t.triples, x, y);
        if (!marginal) return;
        fourth = Tests::marginal(t.quartets, x, y);
        const Signatures a = signatures(p.left, d), b = signatures(p.right, d);
        Full e3 = 0, all3 = 0, small = 0;
        for (int j = 0; j < 64; ++j) {
            if (size(j) <= 3) small |= Full{1} << j;
            if (size(j) == 3) {
                all3 |= Full{1} << j;
                if (j >= 32) e3 |= Full{1} << j;
            }
        }
        joint_e = same(a, b, e3);
        local = same(a, b, all3);
        full = same(a, b, small);
        all = same(a, b, ~Full{0});
        check(!all || (fourth && full), "all-batch signature disagreement");
        check(!full || local, "triple signature disagreement");
        check(!local || joint_e, "e-triple disagreement");
    }
};

struct Summary {
    Count initial{}, marginal{}, joint_e{}, local{}, full{}, fourth{}, all{};
    std::array<Count, 3> by_size{};
    void record(int n, const Comparison& c) {
        ++initial;
        if (c.marginal) ++by_size[n < 24 ? 0 : n == 24 ? 1 : 2];
        marginal += c.marginal;
        joint_e += c.joint_e;
        local += c.local;
        full += c.full;
        fourth += c.fourth;
        all += c.all;
    }
    void show() const {
        std::cout << ' ' << initial << ' ' << marginal << ' ' << joint_e << ' ' << local
                  << ' ' << full << ' ' << fourth << ' ' << all;
        for (Count n : by_size) std::cout << ' ' << n;
    }
};

void count(const std::string& code) {
    const Pattern pattern(code);
    const Count total = Count{1} << size(pattern.vacant);
    const Tree tree;
    const Tests tests;
    const Alignment named(pattern);
    std::vector<Partition> parts;
    for (int mask = 0; mask < 32; ++mask)
        if (size(mask) == 2) parts.emplace_back(pattern, mask);
    std::stable_sort(parts.begin(), parts.end(), [](const Partition& a, const Partition& b) {
        return a.ways < b.ways;
    });
    const auto end = std::find_if(parts.begin(), parts.end(),
                                  [total](const Partition& p) { return p.ways == total; });
    Count visited = 0, profiles = 0, matched = 0;
    Summary forced, value, disjoint;
    parts.front().placements([&](Sites d) {
        ++visited;
        for (auto it = parts.begin() + 1; it < end; ++it) if (!it->fits(d)) return;
        ++profiles;
        Sites swapped;
        if (!named.exists(d, swapped)) return;
        ++matched;
        const auto a = tree.evaluate(pattern.left, d);
        const auto b = tree.evaluate(pattern.right, d);
        if (a == b) return;
        const int n = 32 - size(pattern.vacant) + 2 * size(d);
        const Comparison result(tests, pattern, d);
        const int u = *std::max_element(a.begin(), a.end());
        const int v = *std::max_element(b.begin(), b.end());
        bool shared = false;
        for (int i = 0; i < 6; ++i) shared |= a[i] == u && b[i] == v;
        forced.record(n, result);
        if (u != v) value.record(n, result);
        if (!shared) disjoint.record(n, result);
    });
    check(visited == parts.front().ways, "coverage mismatch");
    std::cout << code << ' ' << total << ' ' << visited << ' ' << profiles << ' ' << matched;
    forced.show();
    value.show();
    disjoint.show();
    std::cout << std::endl;
}
}  // namespace

int main() {
    controls();
    std::string pattern;
    int patterns = 0;
    while (std::cin >> pattern) {
        check(++patterns <= 21, "extra pattern");
        count(pattern);
    }
    check(patterns == 21 && std::cin.eof(), "missing pattern");
    return 0;
}
