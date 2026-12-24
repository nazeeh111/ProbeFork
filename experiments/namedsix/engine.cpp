// Exhaust all common column priorities for each fixed per-action scorer.
// A value is (certified rows, purchases summed over every hidden row).
// Inputs are graph indices, public branch counts, and maximal score ties.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {
using Byte = std::uint8_t;
using Mask = std::uint64_t;
struct Plan {
    int value;
    int spent;
    bool operator==(const Plan other) const {
        return value == other.value && spent == other.spent;
    }
};
struct State { Plan base, rollout; };

int volume(Mask mask) { return __builtin_popcountll(mask); }

Plan join(Plan a, Plan b, int cost) {
    return {a.value + b.value, a.spent + b.spent + cost};
}

template <int M, int L>
int solve(int count, int roots, int policies, const int* graph, const Mask* live,
          const Byte* ties, Byte* dest) {
    constexpr int width = 1 + 3 * M;
    using Picks = std::array<Byte, L>;
    std::vector<Picks> first(1 << M);
    std::array<int, M> order{};
    std::iota(order.begin(), order.end(), 0);
    int index = 0;
    do {
        for (int mask = 1; mask < (1 << M); ++mask)
            for (int j : order)
                if (mask & (1 << j)) {
                    first[mask][index] = static_cast<Byte>(j);
                    break;
                }
        ++index;
    } while (std::next_permutation(order.begin(), order.end()));
    if (index != L) return 1;
    std::vector<int> legal(count), mass(count), slots(count);
    for (int i = 0; i < count; ++i) {
        mass[i] = volume(live[i]);
        if (!mass[i] || mass[i] > 38) return 2;
        const int* node = graph + width * i;
        if (node[0] >= 0) {
            if (i < roots || node[0] != int(mass[i] == 1)) return 3;
            continue;
        }
        if (node[0] != -1 || mass[i] == 1) return 4;
        for (int a = 0; a < M; ++a) {
            const int* edge = node + 1 + 3*a;
            if (!edge[0]) continue;
            int l = edge[1], r = edge[2];
            if (l <= i || l >= count || r <= i || r >= count) return 5;
            if ((live[l] & live[r]) || (live[l] | live[r]) != live[i]) return 6;
            if (edge[0] != std::min(volume(live[l]), volume(live[r]))) return 7;
            legal[i] |= 1 << a;
        }
        if (!legal[i]) return 8;
    }

    // Each terminal subproblem is constant. Keep a priority vector only
    // where a tie actually changes a value or a child carries a vector.
    std::vector<State> scalars(count);
    std::vector<std::vector<State>> varying;
    for (int p = 0; p < policies; ++p) {
        int used = 0;
        for (int i = count - 1; i >= 0; --i) {
            const int* node = graph + width * i;
            int mask = ties[p*count + i];
            slots[i] = -1;
            if (!legal[i]) {
                if (mask) return 9;
                scalars[i] = {{node[0], 0}, {node[0], 0}};
                continue;
            }
            if (!mask || (mask & ~legal[i])) return 10;

            auto state = [&](int j, int t) {
                return slots[j] < 0 ? scalars[j] : varying[slots[j]][t];
            };
            auto record = [&](int t, int a, int b, State x) {
                auto offset = (std::size_t(p)*roots + i)*L + t;
                Byte* row = dest + offset*6;
                row[0] = a; row[1] = x.base.value; row[2] = x.base.spent;
                row[3] = b; row[4] = x.rollout.value; row[5] = x.rollout.spent;
            };

            bool constant = i >= roots;
            for (int a=0; constant && a<M; ++a) {
                const int* edge = node+1+3*a;
                if (edge[0] && (slots[edge[1]] >= 0 || slots[edge[2]] >= 0)) constant=false;
            }
            for (int t=0; t<L; ++t) {
                std::array<State, M> choices{};
                int best=-1, pick=0;
                for (int a=0; a<M; ++a) {
                    const int* edge = node+1+3*a;
                    if (!edge[0]) continue;
                    State x=state(edge[1],t), y=state(edge[2],t);
                    choices[a] = {join(x.base,y.base,mass[i]), join(x.rollout,y.rollout,mass[i])};
                    int score=64*choices[a].base.value + edge[0];
                    if (score > best) { best=score; pick=0; }
                    if (score == best) pick |= 1<<a;
                }
                int a=first[mask][t], b=first[pick][t];
                State result = {choices[a].base,choices[b].rollout};
                if (result.rollout.value < best/64 || result.rollout.value < result.base.value ||
                    result.rollout.value > mass[i] || result.base.spent > 3*mass[i] ||
                    result.rollout.spent > 3*mass[i]) return 11;
                if (!t && constant) {
                    for (int j=0; constant && j<M; ++j) {
                        if (mask & (1<<j)) constant = choices[j].base == result.base;
                        if (constant && (pick & (1<<j)))
                            constant = choices[j].rollout == result.rollout;
                    }
                    if (constant) {
                        scalars[i] = result;
                        break;
                    }
                }
                if (i<roots) {
                    record(t,a,b,result);
                } else {
                    if (!t) {
                        slots[i] = used++;
                        if (used > static_cast<int>(varying.size())) varying.emplace_back(L);
                    }
                    varying[slots[i]][t] = result;
                }
            }
        }
    }
    return 0;
}
} // namespace

extern "C" int evaluate(int m, int count, int roots, int policies,
                        const int* graph, const std::uint64_t* live,
                        const std::uint8_t* ties, std::uint8_t* dest) {
    if (count <= roots || roots < 1 || policies < 1 ||
        1LL*count*policies > std::numeric_limits<int>::max() ||
        1LL*count*22 > std::numeric_limits<int>::max()) return 12;
    try {
        if (m == 6) return solve<6, 720>(count, roots, policies, graph, live, ties, dest);
        if (m == 7) return solve<7, 5040>(count, roots, policies, graph, live, ties, dest);
    } catch (...) { return 13; }
    return 14;
}
