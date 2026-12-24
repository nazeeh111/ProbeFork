// Exhaustive certificate for k=2, m=5, budget 3.
// c++ -std=c++17 -O3 -Wall -Wextra -pedantic enumerate.cpp -o enumerate
// ./enumerate > enumeration.tsv
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

using U = std::uint32_t;
using Count = std::uint64_t;
using Trade = std::pair<U, U>;
using Roots = std::array<int, 5>;
using Hist = std::array<signed char, 50>;
using Cells = std::vector<std::vector<U>>;

static void require(bool valid) {
    if (!valid) {
        std::cerr << "check failed\n";
        std::exit(1);
    }
}

static int pop(U x) { return __builtin_popcount(x); }
static int high(const Roots &r) { return *std::max_element(r.begin(), r.end()); }

// A mask represents a set of words. The four old tests read low bits of
// the word. The new test reads bit 4. Each of 32 words is used at most once.
static Cells partitions(int width, int lo, int hi) {
    Cells result;
    const U limit = U(1) << width;
    for (U tests = 0; tests < limit; ++tests) {
        if (pop(tests) < lo || pop(tests) > hi) continue;
        result.emplace_back();
        for (U answer = 0; answer < limit; ++answer) {
            if (answer & ~tests) continue;
            U cell = 0;
            for (U x = 0; x < limit; ++x)
                if ((x & tests) == answer) cell |= U(1) << x;
            result.back().push_back(cell);
        }
    }
    return result;
}

static const Cells old_subsets = partitions(4, 2, 3);
static const Cells triples = partitions(5, 3, 3);

// All disjoint nonempty old-word sets P,Q with identical cardinality
// and one-counts in each old coordinate. Store the smaller mask first.
static std::set<Trade> trades() {
    std::map<std::array<int, 5>, std::vector<U>> groups;
    std::set<Trade> result;
    for (U x = 1; x < 65536; ++x) {
        auto &bucket = groups[{pop(x), pop(x & 0xaaaa), pop(x & 0xcccc),
                              pop(x & 0xf0f0), pop(x & 0xff00)}];
        for (U y : bucket)
            if (!(x & y)) result.emplace(y, x);
        bucket.push_back(x);
    }
    return result;
}

// Simultaneously permute and complement old tests, then forget arm order.
static std::set<Trade> orbit(Trade t) {
    std::set<Trade> result;
    std::array<int, 4> perm{0, 1, 2, 3};
    do {
        std::array<U, 16> image{};
        for (U x = 0; x < 16; ++x)
            for (int j = 0; j < 4; ++j)
                image[x] |= ((x >> perm[j]) & 1) << j;
        for (U flip = 0; flip < 16; ++flip) {
            auto act = [&](U s) {
                U r = 0;
                for (U x = 0; x < 16; ++x)
                    if (s & (U(1) << x)) r |= U(1) << (image[x] ^ flip);
                return r;
            };
            U p = act(t.first), q = act(t.second);
            result.emplace(std::min(p, q), std::max(p, q));
        }
    } while (std::next_permutation(perm.begin(), perm.end()));
    return result;
}

// For each old subset of size 2 or 3, record cell-size histogram(P + s)
// minus histogram(Q + s), including zeros. Equality of this vector for
// s=L and s=H is exactly equality of all outstanding full subset profiles.
static Hist signature(U p, U q, U s) {
    Hist delta{};
    int base = 0;
    for (const auto &part : old_subsets) {
        for (U cell : part) {
            ++delta[base + pop((p | s) & cell)];
            --delta[base + pop((q | s) & cell)];
        }
        base += 5;
    }
    return delta;
}

// Evaluate all possible 3- and 4-bit residual supports once, representing
// each by its truth table. Drop a tested column while retaining bit order.
static unsigned char drop[4][2][65536];
static unsigned char two[65536];

// Independent optima for product of s^s (equivalently conditional entropy)
// and sum of s^2 (equivalently expected posterior set size). At most 28
// rows, all leaves of size at most 4, hence product <= 4^28 < 2^64.
struct Loss {
    Count product = UINT64_MAX;
    int square = 100000;
    void consider(const Loss &left, const Loss &right) {
        product = std::min(product, left.product * right.product);
        square = std::min(square, left.square + right.square);
    }
};
static Loss two_loss[65536];

static void prepare() {
    int one[256]{};
    Loss one_loss[256];
    const Loss leaf[] = {{1, 0}, {1, 1}, {4, 4}, {27, 9}, {256, 16}};
    for (U s = 0; s < 256; ++s) {
        for (U col : {0xaaU, 0xccU, 0xf0U}) {
            int v = int(pop(s & col) == 1) + int(pop(s & ~col) == 1);
            one[s] = std::max(one[s], v);
            one_loss[s].consider(leaf[pop(s & col)], leaf[pop(s & ~col)]);
        }
    }
    for (U s = 0; s < 65536; ++s) {
        for (int j = 0; j < 4; ++j) {
            for (int x = 0; x < 16; ++x) {
                if (!(s & (U(1) << x))) continue;
                int after = (x & ((1 << j) - 1)) | ((x >> (j + 1)) << j);
                drop[j][(x >> j) & 1][s] |= 1 << after;
            }
            int v = one[drop[j][0][s]] + one[drop[j][1][s]];
            if (v > two[s]) two[s] = static_cast<unsigned char>(v);
            two_loss[s].consider(one_loss[drop[j][0][s]], one_loss[drop[j][1][s]]);
        }
    }
}

static Loss info(U s) {
    U lo = s & 65535, hi = s >> 16;
    Loss answer;
    answer.consider(two_loss[lo], two_loss[hi]);
    for (int j = 0; j < 4; ++j) {
        U left = drop[j][0][lo] | (U(drop[j][0][hi]) << 8);
        U right = drop[j][1][lo] | (U(drop[j][1][hi]) << 8);
        answer.consider(two_loss[left], two_loss[right]);
    }
    return answer;
}

static Roots forced(U s) {
    U lo = s & 65535, hi = s >> 16;
    Roots scores{};
    for (int j = 0; j < 4; ++j)
        for (int b = 0; b <= 1; ++b)
            scores[j] += two[drop[j][b][lo] | (U(drop[j][b][hi]) << 8)];
    scores[4] = two[lo] + two[hi];
    return scores;
}

static int fixed(U s) {
    int best = 0;
    for (const auto &part : triples) {
        int v = 0;
        for (U cell : part) v += pop(s & cell) == 1;
        best = std::max(best, v);
    }
    return best;
}

struct Case {
    U a = 0, b = 0;
    Roots x{}, y{};
    int gap = 0, penalty = 0, batch = 0;
    Case() = default;
    Case(U first, U second) : a(first), b(second), x(forced(a)), y(forced(b)) {
        if (high(x) < high(y)) {
            std::swap(x, y);
            std::swap(a, b);
        }
        gap = high(x) - high(y);
        int both = 0;
        for (int j = 0; j < 5; ++j) both = std::max(both, x[j] + y[j]);
        penalty = high(x) + high(y) - both;
        if (gap || penalty) {
            batch = fixed(a);
            require(batch == fixed(b) && batch <= high(y));
        }
    }
    bool discrepancy() const { return gap && batch == high(y); }
    void print(const std::string &label) const {
        std::cout << label << '\t' << pop(a) << '\t' << a << '\t' << b << '\t';
        for (int i : x) std::cout << i;
        std::cout << '\t';
        for (int i : y) std::cout << i;
        std::cout << '\t' << batch << '\t' << gap << '\t' << penalty << '\n';
    }
};

struct Summary {
    Count strict = 0, matched = 0, gap = 0, benefit = 0, disjoint = 0;
    Count both = 0, all = 0, unique = 0;
    Case max_gap, max_benefit, max_penalty, joint, triple, unique_pair;
    Count products = 0, squares = 0, changes_both = 0, changes_both_and_gap = 0;
    Case product_pair, square_pair, all_metrics;
    void record(const Case &c, Count weight) {
        matched += weight;
        Loss a = info(c.a), b = info(c.b);
        if (a.product != b.product) {
            if (!products) product_pair = c;
            products += weight;
        }
        if (a.square != b.square) {
            if (!squares) square_pair = c;
            squares += weight;
        }
        if (a.product != b.product && a.square != b.square) {
            changes_both += weight;
            if (c.gap) {
                if (!changes_both_and_gap) all_metrics = c;
                changes_both_and_gap += weight;
            }
        }
        if (c.gap) {
            gap += weight;
            if (c.gap > max_gap.gap) max_gap = c;
            if (c.discrepancy()) {
                benefit += weight;
                if (c.gap > max_benefit.gap) max_benefit = c;
            }
        }
        if (c.penalty) {
            disjoint += weight;
            if (c.penalty > max_penalty.penalty) max_penalty = c;
            if (c.gap) {
                both += weight;
                if (c.penalty > joint.penalty) joint = c;
                if (c.discrepancy()) {
                    all += weight;
                    if (c.penalty > triple.penalty) triple = c;
                }
            }
            if (std::count(c.x.begin(), c.x.end(), high(c.x)) == 1 &&
                std::count(c.y.begin(), c.y.end(), high(c.y)) == 1) {
                unique += weight;
                if (c.penalty > unique_pair.penalty) unique_pair = c;
            }
        }
    }
};

static Summary totals[33];

static Count choose(int n, int r) {
    if (r > n) return 0;
    Count c = 1;
    for (int i = 0; i < r; ++i) c = c * (n - i) / (i + 1);
    return c;
}

static void enumerate(Trade t, Count weight) {
    auto [p, q] = t;
    U free = 65535 ^ (p | q);
    int v = pop(p | q), f = 16 - v;
    for (int c = 2; c <= 2 * f; ++c) {
        // Without a common pair, c old words each have one of two labels.
        Count num = choose(2 * f, c) - (choose(f, c) << c);
        totals[v + c].strict += weight * num;
    }
    std::map<Hist, std::vector<U>> by_profile;
    for (U s = free;; s = (s - 1) & free) {
        auto &bucket = by_profile[signature(p, q, s)];
        bucket.push_back(s);
        for (U h : bucket) {
            if (!(s & h)) continue;  // at least one duplicate old class
            U a = (q | s) | ((p | h) << 16);
            U b = (p | s) | ((q | h) << 16);
            // Interchanging s and h is a flip of the new test and arm swap.
            totals[pop(a)].record(Case(a, b), weight * (s == h ? 1 : 2));
        }
        if (s == 0) break;
    }
}

int main() {
    require(triples.size() == 10 && old_subsets.size() == 10);
    prepare();
    auto pending = trades();
    Count num[17]{}, representatives[17]{};
    while (!pending.empty()) {
        auto first = *pending.begin();
        auto family = orbit(first);
        int v = pop(first.first | first.second);
        num[v] += family.size();
        ++representatives[v];
        for (auto t : family) require(pending.erase(t) == 1);
        enumerate(first, 2 * family.size());
    }
    std::cout << "changed\tunordered_trades\torbits\n";
    for (int v = 0; v <= 16; ++v)
        if (num[v]) std::cout << v << '\t' << num[v] << '\t' << representatives[v] << '\n';
    std::cout << "rows\tstrict\tmatched\tgap\tbenefit\tdisjoint\tgap_disjoint\tbenefit_disjoint\tunique_disjoint\tmax_gap\tmax_benefit_gap\tmax_penalty\n";
    for (int n = 0; n <= 32; ++n) {
        const auto &t = totals[n];
        if (!t.strict) continue;
        std::cout << n << '\t' << t.strict << '\t' << t.matched << '\t' << t.gap << '\t'
                  << t.benefit << '\t' << t.disjoint << '\t' << t.both << '\t' << t.all
                  << '\t' << t.unique << '\t' << t.max_gap.gap << '\t' << t.max_benefit.gap
                  << '\t' << t.max_penalty.penalty << '\n';
    }
    std::cout << "witness\trows\tA\tB\troots_A\troots_B\tfixed\tgap\tpenalty\n";
    for (const auto &t : totals) {
        if (t.gap) t.max_gap.print("gap");
        if (t.benefit) t.max_benefit.print("benefit");
        if (t.disjoint) t.max_penalty.print("disjoint");
        if (t.both) t.joint.print("gap_disjoint");
        if (t.all) t.triple.print("benefit_disjoint");
        if (t.unique) t.unique_pair.print("unique_disjoint");
    }
    std::cout << "information\tproduct_diff\tsquare_diff\tboth\tboth_and_value_gap\n";
    for (int n = 0; n <= 32; ++n) {
        const auto &t = totals[n];
        if (!t.matched) continue;
        std::cout << n << '\t' << t.products << '\t' << t.squares << '\t'
                  << t.changes_both << '\t' << t.changes_both_and_gap << '\n';
    }
    std::cout << "metric\trows\tA\tB\tproduct_A\tproduct_B\tsquare_A\tsquare_B\n";
    for (const auto &t : totals) {
        std::set<Trade> shown;
        for (const auto &c : {t.product_pair, t.square_pair, t.all_metrics}) {
            if (!c.a || !shown.emplace(c.a, c.b).second) continue;
            auto a = info(c.a), b = info(c.b);
            std::cout << "cost\t" << pop(c.a) << '\t' << c.a << '\t' << c.b << '\t'
                      << a.product << '\t' << b.product << '\t'
                      << a.square << '\t' << b.square << '\n';
        }
    }
}
