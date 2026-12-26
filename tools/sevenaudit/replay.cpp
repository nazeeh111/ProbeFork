// Rebuild the candidate stream from the draw law alone. No ProbeFork includes.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {
using Set = std::uint64_t;

constexpr Set site(int x) { return Set{1} << x; }
constexpr Set switching = site(0) | site(1) | site(6) | site(7);
constexpr Set stationary = site(56) | site(62);
constexpr Set singles = switching | stationary;
int count(Set s) { return __builtin_popcountll(s); }

Set sample_sites(std::mt19937& rnd) {
    // Consume every rejected draw, including collisions within a bucket.
    Set used = singles;
    const int pairs = 5 + (rnd() & 1);
    for (int p = 0; p != pairs; ++p) {
        int y = (rnd() & 1) << 1;
        for (int turn = 0; turn != 2; ++turn, y ^= 6) {
            int z;
            do { z = (rnd() & 7) << 3; } while (used & site(z | y));
            used |= site(z | y);
        }
    }
    while (count(used) < 20) used |= site(1 + 2 * (rnd() & 31));
    return used ^ singles;
}

struct Cells {
    Set one[6] = {};
    std::vector<Set> mixed, changed, fixed;

    Cells() {
        for (int x = 0; x < 64; ++x)
            for (int i = 0; i < 6; ++i)
                if (x & (1 << i)) one[i] |= site(x);
        // Enumerate all 3^6 partial assignments. A cell with precisely
        // one singleton and one doubleton forces a change status.
        for (int mask = 0; mask < 64; ++mask) {
            for (int word = 0; word < 64; ++word) {
                if (word & ~mask) continue;
                Set cube = 0;
                for (int x = 0; x < 64; ++x)
                    if ((x & mask) == word) cube |= site(x);
                if ((cube & switching) && (cube & stationary)) mixed.push_back(cube);
                if (count(cube) == 1 || count(cube & singles) != 1) continue;
                (cube & switching ? changed : fixed).push_back(cube ^ (cube & singles));
            }
        }
    }

    static Set force(const std::vector<Set>& masks, Set doubles) {
        Set result = 0;
        for (Set m : masks) {
            Set active = m & doubles;
            if (count(active) == 1) result |= active;
        }
        return result;
    }

    Set orientation(Set doubles) const {
        for (Set m : mixed)
            if (!(m & doubles)) return 0;
        Set positives = force(changed, doubles);
        if (positives & force(fixed, doubles)) return 0;
        return switching | positives;
    }
};

struct Opening {
    int value = 0;
    unsigned winners = 0;
};

// Counts of sites in the two slices of the changing test. A doubleton
// contributes to both slices. Test identity and row order are immaterial.
int remaining(const Cells& c, Set low, Set high) {
    int a = count(low), b = count(high);
    if (a + b <= 2) return a + b;
    if (a == 1 || b == 1) return 1;
    for (Set axis : c.one) {
        int n = count(low & axis) + count(high & axis);
        if (n == 1 || n == a + b - 1) return 1;
    }
    return 0;
}

Opening search(const Cells& c, Set low, Set high) {
    int scores[7][2][7] = {};
    for (int i = 0; i < 6; ++i) {
        for (int j = i + 1; j < 7; ++j) {
            for (int r = 0; r < 2; ++r) {
                Set row = r ? c.one[i] : ~c.one[i];
                for (int s = 0; s < 2; ++s) {
                    Set col = j < 6 ? (s ? c.one[j] : ~c.one[j]) : ~Set{0};
                    Set l = j == 6 && s == 1 ? 0 : row & col & low;
                    Set h = j == 6 && s == 0 ? 0 : row & col & high;
                    int n = remaining(c, l, h);
                    scores[i][r][j] += n;
                    scores[j][s][i] += n;
                }
            }
        }
    }
    Opening out;
    for (int i = 0; i < 7; ++i) {
        int score = 0;
        for (auto& options : scores[i])
            score += *std::max_element(options, options + 7);
        if (out.value < score) out = {score, 0};
        if (out.value == score) out.winners |= 1u << i;
    }
    return out;
}

void emit(int id, Set doubles, Set markers, int a, int b) {
    unsigned row = 0;
    std::array<Set, 8> basis{};
    for (int x = 0; x < 64; ++x) {
        int amount = (singles & site(x)) ? 1 : (doubles & site(x)) ? 2 : 0;
        for (int d = 0; d < amount; ++d) {
            int e = d || ((site(1) | site(6)) & site(x));
            int f = e ^ int(bool(markers & site(x)));
            unsigned word = x + 64 * e + 128 * f;
            for (unsigned col = 0; col < basis.size(); ++col)
                basis[col] |= Set((word >> col) & 1u) << row;
            ++row;
        }
    }
    std::cout << id << ' ' << doubles << ' ' << markers;
    for (Set m : basis) std::cout << ' ' << m;
    std::cout << ' ' << a << ' ' << b << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    const int trials = argc == 1 ? 40000000 : std::stoi(argv[1]);
    Cells cells;
    std::mt19937 rng(240029);
    int valid = 0;
    for (int trial = 0; trial < trials; ++trial) {
        Set d = sample_sites(rng);
        Set flip = cells.orientation(d);
        if (!flip) continue;
        ++valid;
        Set s1 = d | site(1) | site(6), s2 = d | site(0) | site(7);
        auto a = search(cells, s2 | stationary, s1);
        auto b = search(cells, s1 | stationary, s2);
        if (!(a.winners & b.winners)) emit(trial, d, flip, a.value, b.value);
    }
    std::cerr << valid << '\n';
}
