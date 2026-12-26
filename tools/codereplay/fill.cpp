// Enumerate supports column by column. C++17, three purchases only.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using Row = std::vector<int>;
using Four = std::array<int, 4>;
using Eight = std::array<int, 8>;
using Set = std::uint64_t;
constexpr int M = 7, Cells = 1 << (M - 1);

void demand(bool ok, const char* reason) {
    if (!ok)
        throw std::runtime_error(reason);
}

Set range(int lo, int hi) {
    return lo > hi ? 0 : ((Set(1) << (hi-lo+1)) - 1) << lo;
}

int read(int x, int j) { return (x >> j) & 1; }

struct Constraint {
    Set totals;
    Row cells;
};

// Possible counts of new 1 answers in nonempty prefix cells.
struct Intervals {
    std::array<int, Cells> low{}, high{};
};

// Branch on arbitrary bounded integer values. A sum constraint requires the
// chosen variables to add up to a member of its allowed finite set.
struct Split {
    Row words;
    std::vector<Constraint> constraints;

    bool tighten(Intervals& box) const {
        bool changed;
        do {
            changed = false;
            for (const auto& c : constraints) {
                int low = 0, high = 0;
                for (int w : c.cells) {
                    low += box.low[w];
                    high += box.high[w];
                }
                Set choices = c.totals & range(low, high);
                if (!choices)
                    return false;
                int room_under = high - __builtin_ctzll(choices);
                int room_over = 63 - __builtin_clzll(choices) - low;
                for (int w : c.cells) {
                    int a = box.low[w], b = box.high[w];
                    int l = std::max(a, b - room_under);
                    int u = std::min(b, a + room_over);
                    if (l > u)
                        return false;
                    if (a != l || b != u) {
                        box.low[w] = l;
                        box.high[w] = u;
                        changed = true;
                    }
                }
            }
        } while (changed);
        return true;
    }

    template<class F>
    void search(Intervals box, const F& accept) const {
        if (!tighten(box))
            return;
        int chosen = -1;
        for (int w : words) {
            if (box.low[w] != box.high[w]) {
                chosen = w;
                break;
            }
        }
        if (chosen < 0) {
            accept(box);
            return;
        }
        int a = box.low[chosen], b = box.high[chosen];
        for (int v = a; v <= b; ++v) {
            box.low[chosen] = box.high[chosen] = v;
            search(box, accept);
        }
    }
};

int number(int bound) {
    int v;
    demand(bool(std::cin >> v) && v >= 0 && v <= bound, "invalid public report");
    return v;
}

// For a given triple, enumerate all possible splits of its four pair cells.
// The two designated answer marginals fix the entire split once u11 is set.
struct Eq {
    int mask, value;
    Set allowed;
};

struct Problem {
    int m, n, r;
    Four pair[M][M]{};
    std::vector<Eq> equations[M];
    std::vector<Row> results;

    void add_pair(int i, int j, int next) {
        const Four& p = pair[i][j];
        const int from_i = pair[i][next][3], from_j = pair[j][next][3];
        const int ones = pair[i][next][2] + from_i;
        Row winner;
        for (int mask = 0; mask < 8; ++mask)
            if (__builtin_popcount(unsigned(mask)) == r)
                for (int value = 0; value < 8; ++value)
                    if ((value & mask) == value)
                        winner.push_back(number(n));

        std::array<Set, 4> sums{};
        for (int joint = 0; joint <= p[3]; ++joint) {
            Four u = {ones-from_i-from_j+joint, from_i-joint, from_j-joint, joint};
            Eight t{};
            for (int a = 0; a < 4; ++a) {
                t[a] = p[a] - u[a];
                t[a+4] = u[a];
            }
            if (*std::min_element(t.begin(), t.end()) < 0 ||
                *std::max_element(t.begin(), t.end()) > (1 << (m-3)))
                continue;
            Row computed;
            for (int mask = 0; mask < 8; ++mask) {
                if (__builtin_popcount(unsigned(mask)) != r)
                    continue;
                for (int value = 0; value < 8; ++value) {
                    if ((value & mask) != value)
                        continue;
                    int total = 0;
                    for (int x = 0; x < 8; ++x)
                        total += (x & mask) == value && t[x] == 1;
                    computed.push_back(total);
                }
            }
            if (computed == winner)
                for (int a = 0; a < 4; ++a)
                    sums[a] |= Set(1) << u[a];
        }
        for (int a = 0; a < 4; ++a)
            equations[next].push_back({(1 << i) | (1 << j),
                (read(a, 0) << i) | (read(a, 1) << j), sums[a]});
    }

    void load() {
        n = number(62);
        r = number(2);
        demand(m >= 3 && m <= M && n > 0, "dimensions");
        Row ones(m, -1);
        for (int j = 1; j < m; ++j) {
            for (int i = 0; i < j; ++i) {
                Four& p = pair[i][j];
                for (int& v : p)
                    v = number(n);
                demand(std::accumulate(p.begin(), p.end(), 0) == n, "pair total");
                if (ones[i] == -1)
                    ones[i] = p[1] + p[3];
                if (ones[j] == -1)
                    ones[j] = p[2] + p[3];
                demand(ones[i] == p[1] + p[3] && ones[j] == p[2] + p[3], "pair overlap");
            }
        }
        for (int k = 2; k < m; ++k) {
            for (int j = 1; j < k; ++j)
                for (int i = 0; i < j; ++i)
                    add_pair(i, j, k);
            // Tie sum variables together with exact pair constraints.
            for (int i = 0; i < k; ++i) {
                const auto& p = pair[i][k];
                for (int b = 0; b < 2; ++b)
                    equations[k].push_back({1 << i, b << i, Set(1) << p[2+b]});
            }
        }
    }


    void extend(const Row& counts, int k) {
        if (k == m) {
            Row support;
            for (int i = 0; i < (1 << m); ++i)
                if (counts[i])
                    support.push_back(i);
            demand(int(support.size()) == n, "distinct support");
            results.push_back(support);
            return;
        }
        const int cap = 1 << (m-k-1);
        Split split{};
        Intervals root;
        for (int x = 0; x < (1 << k); ++x) {
            if (counts[x] == 0)
                continue;
            if (counts[x] > 2 * cap)
                return;
            split.words.push_back(x);
            root.low[x] = std::max(0, counts[x] - cap);
            root.high[x] = std::min(counts[x], cap);
        }
        std::array<int, Cells> rank{};
        for (const Eq& eq : equations[k]) {
            Constraint constraint{eq.allowed, {}};
            for (int x : split.words)
                if ((x & eq.mask) == eq.value)
                    constraint.cells.push_back(x);
            if (constraint.cells.empty()) {
                if (!(constraint.totals & 1))
                    return;
                continue;
            }
            // A fixed variable order favoring the smallest constraints.
            int score = 1024 / int(constraint.cells.size());
            for (int x : constraint.cells)
                rank[x] += score;
            split.constraints.push_back(std::move(constraint));
        }
        std::sort(split.words.begin(), split.words.end(), [&](int x, int y) {
            return rank[x] > rank[y] || (rank[x] == rank[y] && x < y);
        });
        split.search(root, [&](const Intervals& solution) {
            Row next(2 * counts.size());
            for (int x : split.words) {
                next[x] = counts[x] - solution.low[x];
                next[x + (1 << k)] = solution.low[x];
            }
            extend(next, k+1);
        });
    }

    void run() {
        load();
        extend(Row(pair[0][1].begin(), pair[0][1].end()), 2);
        std::sort(results.begin(), results.end());
        std::cout << results.size();
        for (const auto& support : results) {
            for (int x : support)
                std::cout << " " << x;
        }
        std::cout << "\n" << std::flush;
    }
};
} // namespace

int main() {
    try {
        int m;
        while (std::cin >> m) {
            Problem p{};
            p.m = m;
            p.run();
        }
        demand(std::cin.eof(), "invalid width");
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
