// Second in-project implementation for the disclosure results, combining
// the two bottom-up programs from review. No Python planner or simulator.
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <map>
#include <set>
#include <utility>
#include <vector>

#ifdef NDEBUG
#error "Verification requires enabled assertions."
#endif

namespace {
using std::array;
using std::max;
using std::min;
using std::vector;
using Score = array<int, 5>;  // known A, known B, raw, mask, counts

int weight(int x) {
    int h = 0;
    for (; x; x &= x - 1) ++h;
    return h;
}

int choose(int n, int j) {
    if (j < 0 || j > n) return 0;
    int value = 1;
    for (int p = 1; p <= j; ++p) value = value * (n + 1 - p) / p;
    return value;
}

struct Class {
    int word[2], size;
};

struct Cell {
    int mass[2]{}, classes[2]{};
    Score best{};
};

struct Trial {
    int t, k, width, cap, population = 0;
    vector<Class> rows;
    vector<Cell> cube;
    vector<int> units;
    std::map<int, int> fixed;

    Trial(int t, int extra, int cap)
        : t(t), k(t + 1), width(k + extra), cap(cap), units(1 << width) {
        assert(width <= 13);
        // units[mask] is the location of the binary word embedded in base 3.
        for (int i = 0, place = 1; i < width; ++i, place *= 3) {
            for (int r = 0; r < 1 << i; ++r) units[r + (1 << i)] = place + units[r];
        }
        cube.resize(2 * units.back() + 1);
    }

    void add(int a, int e, int payload, int size, bool reverse) {
        // Bits from low to high are ordinary context, detector, s, j, i.
        int word = (payload << k) | (e << t) | a;
        rows.push_back({{word, word ^ (int(reverse) << t)}, size});
        population += size;
    }

    int address(int mask, int outcome) const {
        // Unknown trits equal 2, so all children have lower addresses.
        return 2 * (units.back() - units[mask]) + units[outcome];
    }

    Score solve(bool narrow = false) {
        for (auto &row : rows) {
            for (int arm = 0; arm < 2; ++arm) {
                auto &cell = cube[units[row.word[arm]]];
                assert(cell.classes[arm] == 0 && row.size >= 1 && row.size <= cap);
                cell.mass[arm] = row.size;
                cell.classes[arm] = 1;
            }
        }
        const int end = int(cube.size());
        for (int u = 0; u < end; ++u) {
            auto &v = cube[u];
            int unknown = 0;
            for (int x = u, i = 0; i < width; ++i, x /= 3) {
                if (x % 3 == 2) unknown |= 1 << i;
            }
            int depth = width - weight(unknown);
            if (unknown) {
                int b = units[unknown & -unknown];
                for (int arm = 0; arm < 2; ++arm) {
                    v.mass[arm] = cube[u - 2*b].mass[arm] + cube[u - b].mass[arm];
                    v.classes[arm] = cube[u - 2*b].classes[arm] + cube[u - b].classes[arm];
                }
            }
            if (depth > k + 1) continue;
            if (depth <= k) assert(v.mass[0] == v.mass[1]);
            for (int arm = 0; arm < 2; ++arm) {
                v.best[arm] = v.classes[arm] == 1 ? v.mass[arm] : 0;
            }
            for (int j = 2; j < 5; ++j) v.best[j] = v.best[0] + v.best[1];
            if (depth == k + 1) continue;

            bool mask = false, counts = false;
            for (int z = unknown; z; z &= z - 1) {
                int b = units[z & -z];
                const auto &lo = cube[u - 2*b];
                const auto &hi = cube[u - b];
                counts |= lo.mass[0] != lo.mass[1];
                mask |= (lo.mass[0] && hi.mass[0]) != (lo.mass[1] && hi.mass[1]);
                for (int j = 0; j < 5; ++j) {
                    v.best[j] = max(v.best[j], lo.best[j] + hi.best[j]);
                }
            }
            if (mask) v.best[3] = v.best[0] + v.best[1];
            if (counts) {
                assert(depth == k);
                v.best[4] = v.best[0] + v.best[1];
            }
            if (depth == k) fixed[unknown] += v.best[4];
        }

        const auto ans = cube.back().best;
        int R = ans[2], M = ans[3], C = ans[4], C0 = 0, K = 1 << k;
        for (auto &entry : fixed) C0 = max(C0, entry.second);
        assert(R <= M && M <= C && C <= ans[0] + ans[1] && C0 <= C);
        int u = M - R, v = C - M, z = (v + cap - 1) / cap;
        assert(cap * (C - R) + 3*v <= cap * population && u + 2*v <= 2*cap*K);
        assert(C - R + 3*z <= population && C - R + cap*z <= 2*cap*K);
        if (narrow) {
            z = (v + cap - 2) / (cap - 1);
            assert((cap - 1) * (C - R) + 3*v <= (cap - 1) * population);
            assert(C - R + 3*z <= population && C - R + (cap + 1)*z <= 2*cap*K);
            // The narrower family flips e globally and satisfies named agreement.
            const long long A = max(2*cap, cap + 3), D = 3*cap*(A + 1) + 2;
            const long long G = cap*population + cap*R + 3*M - (cap + 3)*C0;
            assert(G >= 0 && min(16*A*v, cap*population - 16*A*v) <= 16*A*D*G);
        }
        return ans;
    }

    void check_named_narrow() const {
        // Check every name and fixed profile on small two-spare-test cases.
        for (int mask = 0; mask < 1 << width; ++mask) {
            std::map<int, vector<int>> bins[2];
            std::multiset<vector<int>> profiles[2];
            for (int side = 0; side < 2; ++side) {
                for (auto &r : rows) bins[side][r.word[side] & mask].push_back(r.size);
                for (auto &entry : bins[side]) {
                    std::sort(entry.second.begin(), entry.second.end());
                    profiles[side].insert(entry.second);
                }
            }
            assert(profiles[0] == profiles[1]);
            for (auto &r : rows) {
                bool a = bins[0].at(r.word[0] & mask).size() == 1;
                bool b = bins[1].at(r.word[1] & mask).size() == 1;
                assert(a == b);
            }
        }
    }
};

// Reproduce formulas for width k+2 from tools/maskcheck/WIDTH.md.
// All arms reverse e globally, so the named inequality applies.
void narrow(int t, int W, int b, int d) {
    Trial g(t, 2, W);
    int n = 0, raw = 0, mask = 0, counts = 0, D = W - 1;
    for (int a = 0; a < 1 << t; ++a) {
        for (int e = 0; e < 2; ++e) {
            int p = (weight(a) + e) % 2;
            if (weight(a) <= b) {
                g.add(a, e, 2-p, W, true);
                g.add(a, e, p+1, 1, true);
                g.add(a, e, 0, 1, true);
                n += W+2; raw += W+1; mask += W+1; counts += 2*W;
            } else if (weight(a) <= d) {
                g.add(a, e, 2-p, D, true);
                g.add(a, e, 0, D, true);
                n += 2*D; raw += 2*D; mask += 4*D; counts += 4*D;
            } else {
                g.add(a, e, 2-p, D, true);
                n += D; raw += 2*D; mask += 2*D; counts += 2*D;
            }
        }
    }
    int known = counts;
    int ub = choose(t-1, b), ud = choose(t-1, d);
    if (b < d) {
        raw += 2*ub + 4*D*ud;
    } else {
        raw += 6*ub; mask += 2*(W+1)*ub; counts += 4*ub; known += 8*ub;
    }
    auto s = g.solve(true);
    assert(g.population == n && s[2] == raw && s[3] == mask && s[4] == counts);
    assert(s[0] + s[1] == known);
    if (t <= 4) g.check_named_narrow();
}

void wide(int t, int W, int b, int d, bool four) {
    Trial g(t, 3, W);
    auto mode = [&](int h) {
        const int r = min(h, t-h);
        if (b <= r && r < d) return 1;                  // X
        if (four ? r >= d : r < b) return 0;           // Z
        return 2 + int(h > t/2);                       // Y polarity
    };
    int X = 0, Y = 0;
    for (int a = 0; a < 1 << t; ++a) {
        for (int e = 0; e < 2; ++e) {
            int p = (weight(a) + e) % 2, m = mode(weight(a));
            g.add(a, e, p ? 4 : 2, 1, true);
            if (!a || (four && a == (1 << t) - 2)) g.add(a, e, 5, 1, four);
            if (m == 1) {
                g.add(a, e, 0, 1, false);
                ++X;
            }
            if (m >= 2) {
                bool inv = p ^ (m == 3);
                g.add(a, e, inv ? 0 : 6, W, false);
                g.add(a, e, inv ? 6 : 0, 1, false);
                g.add(a, e, inv ? 7 : 1, 1, false);
                ++Y;
            }
        }
    }
    auto s = g.solve();
    Score paid{};
    int preload = four ? ((1 << (t-3)) - 1) << 1 : (1 << (t-2)) - 1;
    for (int x = 0; x <= preload; x += four ? 2 : 1) {
        auto v = g.cube[g.address(preload, x)].best;
        for (int r = 0; r < 5; ++r) paid[r] += v[r];
        if (!x || (four && x == preload)) continue;
        int m = mode(weight(x));
        bool same = true;
        for (int j = 1; j <= (four ? 3 : 2); ++j) same &= m == mode(weight(x)+j);
        if (!same) continue;
        Score per = m == 0 ? Score{1,1,2,2,2} : m == 1 ? Score{2,2,2,4,4}
                                                        : Score{W,W,W,W,2*W};
        for (int j = 0; j < 5; ++j) assert(v[j] == (four ? 16 : 8) * per[j]);
    }
    assert(paid == s);
    if (!four) assert(s[0] == s[1]);

    // All full classes weigh 1 or W, so (mass, number of classes) determines
    // the entire multiplicity profile of a cell. Compare every labeled batch.
    for (int mask = 0; mask < 1 << g.width; ++mask) {
        vector<std::pair<int,int>> first, second;
        for (int y = mask;; y = mask & (y-1)) {
            const auto &v = g.cube[g.address(mask, y)];
            if (weight(mask) <= g.k) {
                assert(v.mass[0] == v.mass[1] && v.classes[0] == v.classes[1]);
            } else {
                first.emplace_back(v.mass[0], v.classes[0]);
                second.emplace_back(v.mass[1], v.classes[1]);
            }
            if (!y) break;
        }
        std::sort(first.begin(), first.end());
        std::sort(second.begin(), second.end());
        assert(first == second);
        int changed = 0;
        for (auto &row : g.rows) {
            auto a = g.cube[g.address(mask, row.word[0] & mask)].classes[0];
            auto b = g.cube[g.address(mask, row.word[1] & mask)].classes[1];
            if ((a == 1) != (b == 1)) changed += row.size;
        }
        int want = 0;
        if (((mask + 1) & ((1 << g.k) - 1)) == 0) {
            switch (mask >> g.k) {
                case 2: case 4: want = W*(Y - (four ? 2 : 0)) + X + (four ? 0 : 2); break;
                case 3: case 5: want = (W+1)*Y + X + (four ? 4 : 0); break;
                case 6: want = four ? 0 : 2; break;
            }
        }
        assert(changed == want);
    }
    int guards = four ? 4 : 2;
    int j_count = (g.population - guards - X)/2;
    for (int i = 0; i < g.width; ++i) {
        auto &v = g.cube[g.address(1 << i, 1 << i)];
        int expected = g.population/2;
        if (i < t) expected -= four ? (i == 0 ? 2 : 0) : 1;
        if (i == t+1) expected = Y + guards;
        if (i == t+2) expected = j_count;
        if (i == t+3) expected = j_count + guards;
        assert(v.mass[0] == v.mass[1] && v.mass[0] == expected);
    }
    std::cout << "t=" << t << " W=" << W << " b=" << b << " d=" << d
              << " N=" << g.population << " R,M,C,K=" << s[2] << "," << s[3]
              << "," << s[4] << "," << s[1]+s[0] << "\n";
}
}  // namespace

int main() {
    int cases = 0;
    for (int t = 1; t <= 6; ++t) {
        for (int W : {2,3,4,5,9,37}) {
            for (int b = -1; b <= t; ++b) {
                for (int d = b; d <= t; ++d) {
                    narrow(t, W, b, d);
                    ++cases;
                }
            }
        }
    }
    std::cout << "narrow=" << cases << "\n";
    for (int t : {5,7,9}) {
        for (int W : {2,3,5,11}) {
            for (int b = 1; b < (t-1)/2; ++b) {
                for (int d = b+1; d <= (t-1)/2; ++d) wide(t, W, b, d, false);
            }
        }
    }
    std::cout << "four-batch variant\n";
    for (int W : {2,3,5,11}) wide(9, W, 3, 4, true);
}
