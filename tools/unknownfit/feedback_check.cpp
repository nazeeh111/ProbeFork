// Exhaustive check using the nine test columns emitted by witness.sv.
// C++17, no solver, training library or Python dependency.
#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

using Mask = std::uint32_t;
using Panel = std::array<Mask, 7>;
using Live = std::array<Mask, 2>;
using Observation = std::array<int, 12>;
constexpr Mask all = ~Mask(0);
constexpr Mask one_arm = 65535;

static void check(bool pass) {
    if (!pass) throw std::runtime_error("inconsistent circuit evidence");
}

static int size(Mask x) {
    return static_cast<int>(std::bitset<32>(x).count());
}

struct Fixture {
    Panel positive{};
    std::array<unsigned, 32> response{};

    Fixture(const std::array<Mask, 9> &cols, int version) {
        for (int j = 0; j < 7; ++j) {
            const Mask u = cols.at(j == 0 ? 6 : j - 1);
            const Mask v = cols.at(j == 0 ? 7 + version : j - 1);
            positive[j] = u | (v << 16);
            for (int w = 0; w < 32; ++w)
                response[w] |= ((positive[j] >> w) & 1u) << j;
        }
    }

    Observation public_counts(Mask x) const {
        Observation result{};
        result[0] = size(x);
        result[1] = size((x & one_arm) | (x >> 16));
        std::bitset<128> classes;
        for (int w = 0; w < 32; ++w) if ((x >> w) & 1u) classes.set(response[w]);
        result[2] = static_cast<int>(classes.count());
        const int a = size(x & one_arm), b = size(x >> 16);
        result[3] = std::min(a, b);
        result[4] = std::max(a, b);
        for (unsigned j = 0; j < 7; ++j) {
            const int plus = size(x & positive[j]);
            result[5+j] = std::min(plus, size(x)-plus);
        }
        return result;
    }
};

struct Outcome {
    int a, b, distinguishes;
};

using Trees = std::vector<Outcome>;

struct Experiment {
    Fixture a, b;
    Live positive(const Live &s, int j) const {
        return {s[0] & a.positive[j], s[1] & b.positive[j]};
    }

    Outcome terminal(const Live &s) const {
        check(size(s[0] & one_arm) == size(s[1] & one_arm));
        check(size(s[0] >> 16) == size(s[1] >> 16));
        Observation x = a.public_counts(s[0]), y = b.public_counts(s[1]);
        for (int i = 0; i < 12; ++i) if (i != 1) check(x[i] == y[i]);
        const int left = x[1] == 1 ? x[0] : 0;
        const int right = y[1] == 1 ? y[0] : 0;
        return {left, right, left != right ? x[0] : 0};
    }

    // Keep a separate record per deterministic tree, including ties.
    Trees enumerate(const Live &s, int h, bool optional, int first = -1) const {
        Trees out;
        if (h > 0) for (int j = 0; j < 7; ++j) {
            if (first >= 0 && j != first) continue;
            const Live high = positive(s, j);
            const Live low = {s[0] ^ high[0], s[1] ^ high[1]};
            check(size(high[0]) == size(high[1]) && size(low[0]) == size(low[1]));
            if (!high[0] || !low[0]) continue;
            auto zero = enumerate(low, h-1, optional);
            auto one = enumerate(high, h-1, optional);
            for (auto x : zero) for (auto y : one)
                out.push_back({x.a + y.a, x.b + y.b, x.distinguishes + y.distinguishes});
        }
        if (optional || out.empty()) out.push_back(terminal(s));
        return out;
    }

    int fixed(int budget) const {
        int best = 0;
        for (unsigned subset = 0; subset < 128; ++subset) {
            if (size(subset) > budget) continue;
            std::map<unsigned, Live> cells;
            for (int w = 0; w < 32; ++w) {
                cells[a.response[w] & subset][0] |= Mask(1) << w;
                cells[b.response[w] & subset][1] |= Mask(1) << w;
            }
            int information = 0;
            for (const auto &c : cells) information += terminal(c.second).distinguishes;
            best = std::max(best, information);
        }
        return best;
    }
};

static int revealing(const Trees &trees) {
    int answer = 0;
    for (auto t : trees) answer = std::max(answer, t.distinguishes);
    return answer;
}

int main() {
    constexpr std::array<int, 9> x{193, 247, 146, 112, 95, 93, 105, 82, 35};
    constexpr std::array<int, 9> taps{43, 43, 43, 43, 43, 43, 42, 42, 47};
    constexpr std::array<int, 9> flips{1, 1, 1, 0, 0, 0, 1, 1, 1};
    std::array<Mask, 9> columns{};
    for (unsigned k = 0; k < columns.size(); ++k) {
        int value, tap, invert;
        check(bool(std::cin >> value >> tap >> invert >> columns[k]));
        check(value == x[k] && tap == taps[k] && invert == flips[k] && columns[k] <= one_arm);
    }
    const Experiment test{Fixture(columns, 0), Fixture(columns, 1)};
    const Live both{all, all};
    for (int j = 0; j < 7; ++j) {
        const Live pos = test.positive(both, j);
        for (Mask bit : {0u, all})
            check(test.a.public_counts(pos[0] ^ bit) == test.b.public_counts(pos[1] ^ bit));
        int a = 0, b = 0, common = 0;
        for (auto t : test.enumerate(both, 3, false, j)) {
            a = std::max(a, t.a);
            b = std::max(b, t.b);
            common = std::max(common, t.a + t.b);
        }
        std::cout << "opening\t" << j << '\t' << a << '\t' << b << '\t' << common << '\n';
    }
    for (int h = 1; h <= 3; ++h) {
        std::cout << "budget\t" << h << '\t' << revealing(test.enumerate(both, h, false))
                  << '\t' << revealing(test.enumerate(both, h, true)) << '\t' << test.fixed(h)
                  << '\n';
    }
    std::map<std::pair<int, int>, std::array<int, 2>> counts;
    for (int optional = 0; optional < 2; ++optional)
        for (auto t : test.enumerate(both, 3, optional))
            ++counts[{t.a + t.b, t.distinguishes}][optional];
    for (const auto &[v, n] : counts)
        std::cout << "trees\t" << v.first << '\t' << v.second << '\t' << n[0] << '\t' << n[1] << '\n';
}
