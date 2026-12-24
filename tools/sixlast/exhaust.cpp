// Complete the six-test named census at every population size.
// Each input line gives four disjoint masks on the 32 old words, in order
// changed e_A=0, changed e_A=1, unchanged e_A=0, unchanged e_A=1.
// Iterate every subset of the remaining sites for the doubletons.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using M = std::uint32_t;
using W = std::uint64_t;
using Vec = std::array<int, 6>;
constexpr M bit(int x) { return M(1) << x; }
int count(W x) { return __builtin_popcountll(x); }
int first(M x) { return __builtin_ctz(x); }  // only called on nonzero masks
W both(M low, M high) { return W(low) | (W(high) << 32); }

const std::array<M, 5> axis = {
    0xaaaaaaaaU, 0xccccccccU, 0xf0f0f0f0U, 0xff00ff00U, 0xffff0000U
};

M interval(int x, int y) {
    // All words agreeing where x and y agree.
    M z = ~M(0);
    for (int j = 0; j < 5; ++j) {
        if ((x ^ y) & bit(j)) continue;
        z &= (x & bit(j)) ? axis[j] : ~axis[j];
    }
    return z;
}

struct Restrictions {
    // A doubleton at z has to take the color of a singleton x if there
    // is no third occupied word in their coordinate interval. Compile
    // incompatible requirements into predicates on the placement mask.
    std::vector<std::pair<M, M>> forbidden;
    Restrictions(M f, M g) {
        const M occupied = f | g;
        for (M p = f; p; p &= p - 1) {
            for (M q = g; q; q &= q - 1) {
                M endpoints = bit(first(p)) | bit(first(q));
                M interior = interval(first(p), first(q)) & ~endpoints;
                if (!(interior & occupied)) forbidden.emplace_back(interior, 0);
                for (M r = ~occupied; r; r &= r - 1) {
                    M z = bit(first(r));
                    M a = interval(first(p), first(r)) & ~(bit(first(p)) | z);
                    M b = interval(first(q), first(r)) & ~(bit(first(q)) | z);
                    if (!((a | b) & occupied)) forbidden.emplace_back(a | b | z, z);
                }
            }
        }
        std::sort(forbidden.begin(), forbidden.end());
        forbidden.erase(std::unique(forbidden.begin(), forbidden.end()), forbidden.end());
        std::sort(forbidden.begin(), forbidden.end(),
                  [](auto a, auto b) { return count(a.first) < count(b.first); });
    }
    bool accepts(M d) const {
        for (auto [zone, wanted] : forbidden)
            if ((zone & d) == wanted) return false;
        return true;
    }
};

struct Contribution {
    M zone;
    std::int64_t delta;
};

struct Profiles {
    std::vector<std::vector<Contribution>> tests;

    Profiles(W a, W b) {
        // At most eight answer cells for e and two old bits. Encode
        // their histogram in base 16, including the empty cells. On
        // these projections each cell holds at most eight words.
        for (int j = 0; j < 5; ++j) for (int k = 0; k < j; ++k) {
            std::vector<Contribution> cells;
            for (M s : {axis[j], ~axis[j]}) for (M t : {axis[k], ~axis[k]}) {
                M z = s & t;
                auto value = [z](W singles) -> std::int64_t {
                    return (1LL << (4 * count(M(singles) & z))) +
                           (1LL << (4 * count(M(singles >> 32) & z)));
                };
                auto diff = value(a) - value(b);
                if (diff) cells.push_back({z, diff});
            }
            if (!cells.empty()) tests.push_back(std::move(cells));
        }
    }
    bool accepts(M d) const {
        for (const auto& row : tests) {
            std::int64_t gap = 0;
            for (const auto& cell : row)
                gap += cell.delta * (1LL << (4 * count(d & cell.zone)));
            if (gap) return false;
        }
        return true;
    }
};

const std::array<W, 6> cuts = {
    both(axis[0], axis[0]), both(axis[1], axis[1]), both(axis[2], axis[2]),
    both(axis[3], axis[3]), both(axis[4], axis[4]), both(0, ~M(0))
};

int last(W live) {
    if (count(live) <= 2) return count(live);
    for (W c : cuts) {
        if (count(live & c) == 1 || count(live & ~c) == 1) return 1;
    }
    return 0;
}

struct Child {
    unsigned char best, zero, one;
    void fill(W live) {
        best = 0;
        for (W c : cuts) {
            int score = last(live & c) + last(live & ~c);
            if (score > best) best = static_cast<unsigned char>(score);
        }
        zero = static_cast<unsigned char>(last(live & ~cuts[5]));
        one = static_cast<unsigned char>(last(live & cuts[5]));
    }
};

// After the first old test, the choice of doubletons is restricted to
// 16 sites. Tabulate both the best remaining two decisions and the
// final decision conditional on e. The latter also prices an e opening.
using Lookup = std::array<std::array<Child, 2>, 1 << 16>;
Lookup table[5][2];

M pack(M d, int j, int v) {
    M z = (d >> (v << j)) & ~axis[j];
    for (int h = j; h < 4; ++h)
        z = (z | (z >> bit(h))) & ~axis[h + 1];
    return z;
}

void build(W a, W b) {
    for (int j = 0; j < 5; ++j) for (int v = 0; v < 2; ++v) {
        M side = v ? axis[j] : ~axis[j];
        M free = side & ~(M(a) | M(a >> 32));
        M d = free;
        while (true) {
            auto& out = table[j][v][pack(d, j, v)];
            W z = both(side, side), dd = both(d, d);
            out[0].fill((a & z) | dd);
            out[1].fill((b & z) | dd);
            if (!d) break;
            d = (d - 1) & free;
        }
    }
}

std::array<Vec, 2> scores(M d) {
    std::array<Vec, 2> out{};
    int start_zero[2] = {}, start_one[2] = {};
    for (int j = 0; j < 5; ++j) {
        const auto& left = table[j][0][pack(d, j, 0)];
        const auto& right = table[j][1][pack(d, j, 1)];
        for (int k = 0; k < 2; ++k) {
            const auto& x = left[k];
            const auto& y = right[k];
            out[k][j] = x.best + y.best;
            start_zero[k] = std::max(start_zero[k], x.zero + y.zero);
            start_one[k] = std::max(start_one[k], x.one + y.one);
        }
    }
    for (int k = 0; k < 2; ++k) out[k][5] = start_zero[k] + start_one[k];
    return out;
}

struct Metric {
    W nonzero = 0, ties = 0;
    int peak = -1;
    M example = 0;
    void add(int value, M mask) {
        if (value > 0) ++nonzero;
        if (value > peak) {
            peak = value;
            example = mask;
            ties = 0;
        }
        ties += (value == peak);
    }
    void print() const {
        std::cout << ' ' << nonzero << ' ' << peak << ' ' << ties << ' ' << example;
    }
};

struct Total {
    W n = 0;
    Metric forced, value, common, ratio;
    void add(M d) {
        auto [x, y] = scores(d);
        int peak = 0, sum = 0;
        for (int j = 0; j < 6; ++j) {
            peak = std::max(peak, std::abs(x[j] - y[j]));
            sum = std::max(sum, x[j] + y[j]);
        }
        int a = *std::max_element(x.begin(), x.end());
        int b = *std::max_element(y.begin(), y.end());
        ++n;
        forced.add(peak, d);
        value.add(std::abs(a - b), d);
        common.add(a + b - sum, d);
        // 840 is lcm(1..8). No integer truncation is possible.
        if (a != b && std::min(a, b) == 0)
            throw std::runtime_error("zero denominator on a separation");
        ratio.add(a == b ? 0 : 840 * std::abs(a - b) / std::min(a, b), d);
    }
};

void enumerate(int i, M f0, M f1, M g0, M g1) {
    M f = f0 | f1, g = g0 | g1;
    M extra = ~(f | g);
    if (!f || !g || count(~extra) != count(f0) + count(f1) + count(g0) + count(g1))
        throw std::runtime_error("expected disjoint signed masks of both colors");
    for (M c : axis)
        if (count(f0 & c) != count(f1 & c) || count(f0 & ~c) != count(f1 & ~c))
            throw std::runtime_error("low-order mismatch");
    for (M p = f; p; p &= p - 1) for (M q = g; q; q &= q - 1)
        if (count(first(p) ^ first(q)) < 3) throw std::runtime_error("near opposite colors");

    W a = both(f0 | g0, f1 | g1), b = both(f1 | g0, f0 | g1);
    Restrictions rules(f, g);
    Profiles profiles(a, b);
    build(a, b);
    Total total[65];
    M d = extra;
    W checked = 0, matched = 0;
    while (true) {
        ++checked;
        if (profiles.accepts(d) && rules.accepts(d)) {
            ++matched;
            total[count(~extra) + 2 * count(d)].add(d);
        }
        if (!d) break;
        d = (d - 1) & extra;
    }
    if (checked != (W(1) << count(extra))) throw std::runtime_error("incomplete search");
    for (int n = 1; n <= 64; ++n) {
        const auto& t = total[n];
        if (!t.n) continue;
        std::cout << i << ' ' << n << ' ' << t.n;
        t.forced.print();
        t.value.print();
        t.common.print();
        t.ratio.print();
        std::cout << '\n';
    }
    std::cout << i << " 0 " << checked << ' ' << matched << std::endl;
    std::cerr << "Signed pair " << i << ": " << checked << " placements, " << matched
              << " matches\n";
}
}  // namespace

int main() {
    int i = 0;
    M f0, f1, g0, g1;
    while (std::cin >> f0 >> f1 >> g0 >> g1) enumerate(++i, f0, f1, g0, g1);
    if (!std::cin.eof() || !i) return 1;
    return 0;
}
