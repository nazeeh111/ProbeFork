// Independent construction, finite Bellman enumeration and large-order checks.
// Input is a sequence of complete A and B words, one pair per row name.
#include <algorithm>
#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
using Pair = std::array<int, 2>;

void require(bool ok, const char* detail) {
    if (!ok) throw std::runtime_error(detail);
}

int bits(int x) { return static_cast<int>(std::bitset<32>(x).count()); }
int choose3(int n) { return n * (n - 1) * (n - 2) / 6; }

// Each byte below describes one ordinary site. Its low two bits indicate
// which A readings are present. Bit 2 records whether B reverses the answer.
struct Family {
    int d, m, e, full, p, population;
    std::vector<unsigned char> sites;
    std::map<int, int> retained;          // ordinary word -> omitted triple
    std::map<int, int> route[2];          // observed marker -> omitted triple
    std::vector<int> exceptions;         // seed sites and deleted sites

    explicit Family(int extra)
        : d(extra), m(d + 7), e(1 << (m - 1)), full(2 * e - 1), p(d / 2), sites(e) {
        for (int w : {3, 6, 11, 14, 20, 26, 29, 37, 41, 46, 51, 59, 62}) sites[w] = 7;
        for (int w : {2, 4, 25, 40, 42, 44, 50, 58, 60}) sites[w] = 3;
        sites[0] = sites[56] = 2;
        for (int x = 0; x < e; ++x) {
            if (x < 64) exceptions.push_back(x);
            else sites[x] = ((x & 63) == 0 || (x & 63) == 56) ? 3 : 7;
            if ((x & 7) == 7) sites[x] = 4 | (1 << (bits(x >> 3) & 1));
        }
        if (d == 1) for (int w : {24, 26, 28, 30}) remove(64 + w);
        if (d >= 15) {
            p = 3;
            while ((1 << (p - 1)) < choose3(d - p)) ++p;
            require(p <= d / 2, "insufficient marker space");
        }
        if (d >= 2) add_faces();
        population = 54 + 120 * ((1 << d) - 1) - 2 * (int(exceptions.size()) - 64);
    }

    void remove(int x) {
        require(x >= 64 && x < e && sites[x] == 7, "overlap or protected deletion");
        sites[x] = 0;
        exceptions.push_back(x);
    }

    void add_faces() {
        int covered = 0;
        std::set<int> triples;
        for (int side : {0, 1}) {
            int n = side ? p : d - p;
            int first = side ? 6 : 6 + p;
            int marker = side ? 6 + p : 6;
            int index = 0;
            auto add = [&](int omit) {
                // Exactly one member of each consecutive even/odd pair has odd parity.
                int mark = d < 15 ? (1 << index) : 2 * index + (1 ^ (bits(index) & 1));
                ++index;
                int base = (side ? 25 : 1) | (mark << marker);
                require(mark < (1 << (d - n)) && bits(mark) % 2, "invalid marker");
                require(bits(omit) == 3 && !(omit & 24), "invalid free coordinates");
                require(route[side].emplace(mark, omit).second, "duplicate marker");
                require(retained.emplace(base, omit).second, "duplicate retained word");
                if (d >= 6) require(triples.insert(omit).second, "repeated triple");
                covered |= omit;
                for (int t = omit; t; t = (t - 1) & omit) remove(base ^ t);
            };
            if (d < 15) {
                int width = std::min(n, 3);
                for (int i = 0; i < n; i += 3) {
                    int start = std::min(i, n - width);
                    int free = ((1 << width) - 1) << (first + start);
                    if (width < 3) free |= 1 << 5;
                    if (width < 2) free |= 1 << 1;
                    add(free);
                }
            } else {
                for (int a = first; a < first + n; ++a)
                    for (int b = a + 1; b < first + n; ++b)
                        for (int c = b + 1; c < first + n; ++c)
                            add((1 << a) | (1 << b) | (1 << c));
            }
        }
        for (auto item : retained) require(sites[item.first] == 7, "missing retained pair");
        require((covered & (e - 64)) == e - 64, "uncovered extra test");
        int total = d < 15 ? (p + 2) / 3 + (d - p + 2) / 3 : choose3(p) + choose3(d - p);
        require(int(retained.size()) == total, "wrong face count");
    }

    // The same operation converts in both directions. The A word names the row.
    int mate(int word) const { return word ^ ((sites[word & (e - 1)] & 4) ? e : 0); }

    bool present(int word, int arm) const {
        int a = arm ? mate(word) : word;
        return sites[a & (e - 1)] & ((a & e) ? 2 : 1);
    }

    template<typename Visit> void read_rows(Visit visit) const {
        int n = 0;
        for (int x = 0; x < e; ++x) {
            for (int a : {x, x | e}) {
                if (!present(a, 0)) continue;
                Pair row;
                require(bool(std::cin >> row[0] >> row[1]), "incomplete input");
                require(row[0] == a && row[1] == mate(a), "row differs from construction");
                visit(row);
                ++n;
            }
        }
        require(n == population, "wrong population");
    }
};

void print_vector(const std::vector<int>& scores) {
    for (std::size_t i = 0; i < scores.size(); ++i) std::cout << (i ? "," : "") << scores[i];
}

// Compute every projection by scanning the rows. Dynamic programming stores
// counts in increasing projected-word order, including empty response cells.
void finite(const Family& t) {
    int m = t.m, budget = m - 3;
    std::vector<Pair> rows;
    t.read_rows([&](Pair row) { rows.push_back(row); });
    std::vector<Pair> count(1 << m), owner(1 << m);
    std::vector<int> histogram(rows.size() + 1);
    // At most 2^12 leaves in the largest fully enumerated case.
    using Score = std::array<std::uint16_t, 2>;
    std::vector<std::vector<Score>> values(1 << m);
    auto split = [&](int mask, int rank, int test, int arm) {
        int place = 1 << bits(mask & (test - 1));
        int low = rank & (place - 1);
        int zero = low + 2 * (rank - low);  // insert a zero at the queried bit
        const auto& child = values[mask | test];
        return child[zero][arm] + child[zero + place][arm];
    };

    int fixed = 0, assignments = 0, collisions = 0, different = 0;
    for (int mask = t.full; mask >= 0; --mask) {
        int depth = bits(mask);
        if (depth <= budget) values[mask].resize(1 << depth);
        for (int v = mask;; v = (v - 1) & mask) {
            count[v] = {0, 0};
            if (!v) break;
        }
        for (int id = 0; id < int(rows.size()); ++id) {
            for (int arm : {0, 1}) {
                int word = rows[id][arm] & mask;
                ++count[word][arm];
                owner[word][arm] = id;
            }
        }
        int singles = 0, rank = 0;
        bool mismatch = false;
        for (int v = 0;; v = (v + (1 << m) - mask) & mask) {
            auto c = count[v];
            if (c[0] != c[1]) mismatch = true;
            ++histogram[c[0]];
            --histogram[c[1]];
            if (mask == t.full) require(c[0] <= 1 && c[1] <= 1, "duplicate full word");
            if (mask == t.e - 1) collisions += c[0] == 2;
            for (int arm : {0, 1}) {
                if (c[arm] == 1) {
                    int id = owner[v][arm], other = rows[id][1 - arm] & mask;
                    require(count[other][1 - arm] == 1 && owner[other][1 - arm] == id,
                            "isolated name differs");
                    if (!arm) ++singles;
                }
                if (depth > budget) continue;
                int best = c[arm] == 1;  // stop
                if (depth < budget && c[arm] >= 2) {
                    for (int q = 1; q <= t.e; q <<= 1)
                        if (!(q & mask)) best = std::max(best, split(mask, rank, q, arm));
                }
                values[mask][rank][arm] = std::uint16_t(best);
            }
            ++rank;
            if (v == mask) break;
        }
        require(rank == (1 << depth), "incomplete projection");
        assignments += rank;
        // Every nonzero histogram entry must occur in one of these two lists.
        for (int v = mask;; v = (v - 1) & mask) {
            require(!histogram[count[v][0]] && !histogram[count[v][1]], "profile differs");
            if (!v) break;
        }
        require(!mismatch || depth >= budget, "early labeled count differs");
        if (depth == budget && mismatch) ++different;
        if (depth <= budget) fixed = std::max(fixed, singles);
    }
    require(collisions > 0 && different == 1 && fixed == 2, "wrong fixed evidence");
    int a = values[0][0][0], b = values[0][0][1];
    std::vector<int> left, right;
    for (int q = 1; q <= t.e; q <<= 1) {
        left.push_back(split(0, 0, q, 0));
        right.push_back(split(0, 0, q, 1));
        require(left.back() < a || right.back() < b, "shared optimal opening");
    }
    require(a == b + 1, "wrong adaptive gap");
    if (t.d == 0) {
        require(split(t.e, 0, 16, 0) == 4 && split(t.e, 1, 8, 0) == 2 && right[3] == 5,
                "seed routing");
    }
    if (t.d >= 6) {
        require(a == 6 + 2 * int(t.retained.size()), "face prediction differs");
        for (int i = 6; i < m - 1; ++i)
            require(left[i] <= a - 2 && right[i] <= b - 2, "extra opening too good");
    }
    std::cout << "k=" << m - 4 << " N=" << rows.size() << " subsets=" << (1 << m)
              << " words=" << assignments << " F=" << fixed << " opt=" << a << "," << b
              << " A=";
    print_vector(left);
    std::cout << " B=";
    print_vector(right);
    std::cout << '\n';
}

// At the budget exactly three positions remain free. Enumerate every
// candidate singleton cell. Other cells avoid the seed and all deletions
// and contain at least four occupied vertices, as shown in the README.
void leaves(const Family& t) {
    std::vector<int> roots;
    std::int64_t direct = 0, dense = 0;
    int fixed = 0, tests = 0, seed = 0;
    std::set<int> extra;
    for (int i = 0; i < t.m; ++i)
        for (int j = 0; j < i; ++j)
            for (int k = 0; k < j; ++k) {
                int free = (1 << i) | (1 << j) | (1 << k);
                int mask = t.full ^ free;
                roots.clear();
                for (int x : t.exceptions) {
                    roots.push_back(x & mask);
                    roots.push_back((x | t.e) & mask);
                }
                std::sort(roots.begin(), roots.end());
                roots.erase(std::unique(roots.begin(), roots.end()), roots.end());
                direct += roots.size();
                dense += (1 << (t.m - 3)) - int(roots.size());
                ++tests;
                std::set<int> wins[2];
                for (int base : roots) {
                    for (int arm : {0, 1}) {
                        int n = 0, last = 0;
                        for (int u = free;; u = (u - 1) & free) {
                            if (t.present(base | u, arm)) {
                                ++n;
                                last = base | u;
                            }
                            if (!u) break;
                        }
                        if (n == 1) wins[arm].insert(arm ? t.mate(last) : last);
                    }
                }
                require(wins[0] == wins[1], "different names on a budget batch");
                fixed = std::max(fixed, int(wins[0].size()));
                for (int name : wins[0]) {
                    int site = name & (t.e - 1);
                    if (site < 64) {
                        require(!(free & (t.e - 64)), "seed success with an extra bit free");
                        ++seed;
                    } else {
                        auto found = t.retained.find(site);
                        require(found != t.retained.end() && found->second == free,
                                "success outside a designated face");
                        require(extra.insert(name).second, "two ways to isolate a retained row");
                    }
                }
            }
    require(tests == choose3(t.m) && direct + dense == (std::int64_t(tests) << (t.m - 3)),
            "missing budget cells");
    require(fixed == 2 && seed == 27 && extra.size() == 2 * t.retained.size(),
            "wrong fixed or retained count");
    std::cout << "k=" << t.m - 4 << " N=" << t.population << " triples=" << tests
              << " direct=" << direct << " dense=" << dense << " F=" << fixed
              << " retained=" << extra.size() << '\n';
}

// Seed decisions are indexed by a binary tree, root 1, children 2j and 2j+1.
// A negative entry stops. The seed's test 6 denotes the replacement.
constexpr int policy[2][16] = {
    {-1, 6, 4, 3, 5, 5, 0, -1, 1, 3, 3, 1, 5, 1, -1, -1},
    {-1, 3, 1, -1, 0, 4, -1, -1, 2, 6, 5, 5, -1, -1, -1, -1}
};

// Only ask() reads the hidden word. Its transcript index includes the depth.
int run_policy(const Family& t, int arm, int word) {
    int asked = 0, node = 1, seed_node = 1;
    auto ask = [&](int q) {
        require(q >= 0 && q < t.m && !(asked & (1 << q)), "illegal or repeated purchase");
        require(node < (1 << (t.m - 3)), "exceeded path budget");
        asked |= 1 << q;
        int bit = (word >> q) & 1;
        node = 2 * node + bit;
        return bit;
    };
    auto seed_step = [&]() {
        int q = policy[arm][seed_node];
        int bit = ask(q == 6 ? t.m - 1 : q);
        seed_node = 2 * seed_node + bit;
        return bit;
    };
    if (!arm) seed_step();
    int side = seed_step();
    int first = side ? 6 + t.p : 6;
    int length = side ? t.d - t.p : t.p;
    int marker = 0;
    for (int i = 0; i < length; ++i) marker |= ask(first + i) << i;
    auto face = t.route[side].find(marker);
    if (face != t.route[side].end()) {
        int omitted = face->second;
        require(!(omitted & asked), "payload bit already purchased");
        for (int q = 0; q < t.m; ++q)
            if (!((asked | omitted) & (1 << q))) ask(q);
    } else {
        int nonzero = marker;
        for (int q = 6; q < t.m - 1; ++q)
            if (!(asked & (1 << q))) nonzero |= ask(q);
        if (!nonzero)
            while (seed_node < 16 && policy[arm][seed_node] >= 0) seed_step();
    }
    return node;
}

void replay(const Family& t) {
    std::vector<Pair> size(1 << (t.m - 2));
    t.read_rows([&](Pair row) {
        for (int arm : {0, 1}) ++size[run_policy(t, arm, row[arm])][arm];
    });
    Pair score{};
    for (auto c : size)
        for (int arm : {0, 1}) score[arm] += c[arm] == 1;
    int bonus = 2 * int(t.retained.size());
    require(score[0] == 6 + bonus && score[1] == 5 + bonus, "policy score differs");
    std::cout << "k=" << t.m - 4 << " N=" << t.population << " faces=" << bonus / 2
              << " budget=" << t.m - 3 << " achieved=" << score[0] << ',' << score[1] << '\n';
}
}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    try {
        std::cout << "Full projections and adaptive optima\n";
        for (int d = 0; d <= 8; ++d) finite(Family(d));
        std::cout << "\nBudget cells and fixed optima\n";
        for (int d : {6, 7, 8, 13, 14, 15, 16, 17, 18}) leaves(Family(d));
        std::cout << "\nFeasible strategy replay\n";
        for (int d : {0, 6, 7, 8, 15}) replay(Family(d));
        std::cin >> std::ws;
        require(std::cin.eof(), "trailing input");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
