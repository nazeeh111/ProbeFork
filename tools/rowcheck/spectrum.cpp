// Independent exhaustive support of (total score, row, success or failure).
// Input: n m budget number_of_menus, then one row of m test columns per menu.
// Output: optimum, best fixed, n classes, n depths, n solve and n miss prices,
// then 2^m reachability masks indexed by the already purchased subset.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <unordered_map>

namespace {
using Mask = std::uint32_t;
constexpr int MaxN = 22, MaxM = 10, MaxBudget = 4;

int weight(Mask x) {
    int k = 0;
    while (x) {
        x &= x - 1;
        ++k;
    }
    return k;
}

struct Spectrum {
    // Unions over trees of a given score. Neither union need be jointly attainable.
    std::array<Mask, MaxN + 1> solved{}, missed{};
    bool has(int score) const { return solved[score] || missed[score]; }
};

struct Menu {
    int n, m, budget;
    std::array<Mask, MaxM> columns{};
    std::array<std::unordered_map<Mask, Spectrum>, MaxBudget + 1> memo{};

    const Spectrum& trees(Mask live, int h) {
        auto [iter, fresh] = memo[h].try_emplace(live);
        Spectrum& out = iter->second;
        if (!fresh) return out;
        bool resolved = true;
        for (int j = 0; j < m; ++j) {
            Mask x = columns[j] & live, y = live ^ x;
            if (!x || !y) continue;
            resolved = false;
            if (!h) break;
            const auto& a = trees(x, h - 1);
            const auto& b = trees(y, h - 1);
            int p = weight(x), q = weight(y);
            for (int i = 0; i <= p; ++i) {
                if (!a.has(i)) continue;
                for (int k = 0; k <= q; ++k) {
                    if (!b.has(k)) continue;
                    out.solved[i + k] |= a.solved[i] | b.solved[k];
                    out.missed[i + k] |= a.missed[i] | b.missed[k];
                }
            }
        }
        // Stopping is allowed. The exact terminal report is compulsory.
        if (resolved) out.solved[weight(live)] = live;
        else out.missed[0] = live;
        return out;
    }

    void emit() {
        const Mask full = (1u << n) - 1, all = (1u << m) - 1;
        const Spectrum& profile = trees(full, budget);
        int optimum = n, fixed = 0;
        while (!profile.has(optimum)) --optimum;
        std::array<int, MaxN> depth{}, solve{}, miss{};
        std::array<Mask, MaxN> cells{};
        std::array<Mask, 1 << MaxM> reach{};
        for (int i = 0; i < n; ++i) {
            const Mask bit = 1u << i;
            depth[i] = solve[i] = miss[i] = -1;
            for (int k = 0; k <= optimum; ++k) {
                if (profile.solved[k] & bit) solve[i] = optimum - k;
                if (profile.missed[k] & bit) miss[i] = optimum - k;
            }
            cells[i] = full;
            for (int j = 0; j < m; ++j)
                cells[i] &= columns[j] & bit ? columns[j] : ~columns[j];
        }
        // Fixed projections are a separate route to certification. Every subset
        // of a successful projection has a feasible continuation for that row.
        for (Mask s = 0; s <= all; ++s) {
            int w = weight(s);
            if (w > budget) continue;
            Mask solved = 0;
            for (int i = 0; i < n; ++i) {
                const Mask bit = 1u << i;
                Mask live = full;
                for (int j = 0; j < m; ++j)
                    if (s & (1u << j))
                        live &= columns[j] & bit ? columns[j] : ~columns[j];
                if (live == cells[i]) {
                    if (depth[i] < 0 || depth[i] > w) depth[i] = w;
                    solved |= bit;
                }
            }
            fixed = std::max(fixed, weight(solved));
            for (Mask p = s; ; p = (p - 1) & s) {
                reach[p] |= solved;
                if (!p) break;
            }
        }
        for (int i = 0; i < n; ++i)
            if ((depth[i] < 0) != (solve[i] < 0))
                throw std::logic_error("fixed and adaptive reachability disagree");
        std::cout << optimum << ' ' << fixed;
        for (int i = 0; i < n; ++i) std::cout << ' ' << cells[i];
        for (const auto& array : {depth, solve, miss})
            for (int i = 0; i < n; ++i) std::cout << ' ' << array[i];
        for (Mask s = 0; s <= all; ++s) std::cout << ' ' << reach[s];
        std::cout << '\n';
    }
};
}  // namespace

int main() {
    int n, m, budget, count;
    if (!(std::cin >> n >> m >> budget >> count) ||
        n < 1 || n > MaxN || m < 1 || m > MaxM ||
        budget < 0 || budget > MaxBudget || count < 1) return 1;
    for (int i = 0; i < count; ++i) {
        Menu t{n, m, budget};
        for (int j = 0; j < m; ++j)
            if (!(std::cin >> t.columns[j]) || t.columns[j] >= (1u << n)) return 1;
        t.emit();
    }
    std::cin >> std::ws;
    return std::cin.eof() ? 0 : 1;
}
