// A placement census for five ordinary tests and one replacement.
// Each input word describes 32 ordinary sites in order. A dot is vacant.
// a,A denote changed singletons and b,B unchanged ones. Uppercase means
// response 1 in the first arm. No precomputed positions or scores are read.
#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Sites = std::uint32_t;  // ordinary words
using Full = std::uint64_t;   // six-bit words
using Count = std::uint64_t;
using Scores = std::array<int, 6>;
using Four = std::array<int, 4>;
using Arm = std::array<Sites, 2>;

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

int size(Sites s) { return static_cast<int>(std::bitset<32>(s).count()); }
Sites site(int i) { return Sites{1} << i; }
bool one(Full s) { return s != 0 && (s & (s - 1)) == 0; }

struct Pattern {
    Arm left{}, right{};
    Sites vacant{};
    explicit Pattern(const std::string& code) {
        check(code.size() == 32, "wrong number of sites");
        for (int i = 0; i < 32; ++i) {
            const char x = code[i];
            if (x == '.') {
                vacant |= site(i);
                continue;
            }
            check(x == 'a' || x == 'A' || x == 'b' || x == 'B', "invalid singleton");
            left[x == 'A' || x == 'B'] |= site(i);
            right[x == 'a' || x == 'B'] |= site(i);
        }
    }
};

Sites cell(int fixed, int response) {
    Sites s = 0;
    for (int i = 0; i < 32; ++i)
        if ((i & fixed) == response) s |= site(i);
    return s;
}

// On a pair of ordinary tests, each of the four cells has at most 8 sites.
// Enumerate its possible numbers of doubletons. An ordinary cell with r
// doubletons contributes r to *both* e responses in each arm.
constexpr int shapes = 9 * 9 * 9 * 9;
Four decode(int n) { return {n % 9, n / 9 % 9, n / 81 % 9, n / 729}; }

Count choose(int n, int k) {
    Count result = 1;
    for (int i = 1; i <= k; ++i) result = result * (n + 1 - i) / i;
    return result;
}

struct Partition {
    std::array<Sites, 4> free{};
    std::array<bool, shapes> allowed{};
    Count ways = 0;

    Partition(const Pattern& p, int axes) {
        std::array<int, 8> a{}, b{};
        Four capacity{};
        int i = 0;
        for (int v = 0; v < 32; ++v) {
            if (v & ~axes) continue;
            const Sites s = cell(axes, v);
            free[i] = s & p.vacant;
            capacity[i] = size(free[i]);
            for (int bit = 0; bit < 2; ++bit) {
                a[2 * i + bit] = size(s & p.left[bit]);
                b[2 * i + bit] = size(s & p.right[bit]);
            }
            ++i;
        }
        check(i == 4, "expected a pair of tests");
        Count total = 0;
        for (int k = 0; k < shapes; ++k) {
            const Four r = decode(k);
            auto x = a, y = b;
            Count weight = 1;
            for (int j = 0; j < 4; ++j) {
                if (r[j] > capacity[j]) {
                    weight = 0;
                    break;
                }
                weight *= choose(capacity[j], r[j]);
                for (int t : {2 * j, 2 * j + 1}) {
                    x[t] += r[j];
                    y[t] += r[j];
                }
            }
            if (!weight) continue;
            total += weight;
            std::sort(x.begin(), x.end());
            std::sort(y.begin(), y.end());
            if (x == y) {
                ways += weight;
                allowed[k] = true;
            }
        }
        check(total == (Count{1} << size(p.vacant)), "missing shapes");
    }

    bool fits(Sites d) const {
        return allowed[size(d & free[0]) + 9 * size(d & free[1]) +
                       81 * size(d & free[2]) + 729 * size(d & free[3])];
    }

    template <class Visit>
    void placements(Visit visit) const {
        // Build each subset exactly once by adjoining a new site to all
        // previous subsets. The four factors are on disjoint sets.
        std::array<std::array<std::vector<Sites>, 9>, 4> groups;
        for (int i = 0; i < 4; ++i) {
            std::vector<Sites> subsets{0};
            for (int j = 0; j < 32; ++j) {
                if (!(free[i] & site(j))) continue;
                const auto n = subsets.size();
                for (std::size_t k = 0; k < n; ++k) subsets.push_back(subsets[k] | site(j));
            }
            for (Sites s : subsets) groups[i][size(s)].push_back(s);
        }
        for (int k = 0; k < shapes; ++k) {
            if (!allowed[k]) continue;
            const Four r = decode(k);
            for (Sites a : groups[0][r[0]])
                for (Sites b : groups[1][r[1]])
                    for (Sites c : groups[2][r[2]])
                        for (Sites d : groups[3][r[3]]) visit(a | b | c | d);
        }
    }
};

// Check named successes directly in all 3^5 ordinary cells. With no
// doubleton, compare isolated singletons. With one, only its two members
// can be isolated. Their names match for an alignment exactly when the
// empty singleton sides coincide after that alignment. With two or more,
// no side isolates anyone. Hence each constraint involves at most one bit.
Sites isolated(Sites s) { return one(s) ? s : 0; }
struct Rule {
    Sites zone;
    bool none_ok, same_ok, swap_ok;
};

struct Alignment {
    std::vector<Rule> rules;
    explicit Alignment(const Pattern& p) {
        for (int m = 0; m < 32; ++m) for (int v = 0; v < 32; ++v) {
            if (v & ~m) continue;
            const Sites s = cell(m, v);
            const Sites a = s & p.left[0], b = s & p.left[1];
            const Sites c = s & p.right[0], d = s & p.right[1];
            Rule r{s & p.vacant,
                   (isolated(a) | isolated(b)) == (isolated(c) | isolated(d)),
                   (!a == !c) && (!b == !d), (!a == !d) && (!b == !c)};
            if (!r.none_ok || !r.same_ok || !r.swap_ok) rules.push_back(r);
        }
        std::stable_sort(rules.begin(), rules.end(), [](Rule a, Rule b) {
            return size(a.zone) < size(b.zone);
        });
    }

    bool exists(Sites d, Sites& swapped) const {
        Sites same = 0;
        swapped = 0;
        for (const auto& r : rules) {
            const Sites local = d & r.zone;
            if (!local && !r.none_ok) return false;
            if (one(local)) {
                if (!r.same_ok) swapped |= local;
                if (!r.swap_ok) same |= local;
                if (same & swapped) return false;
            }
        }
        return true;
    }
};

// The last purchase is evaluated by projecting onto each unordered triple.
// For each of its three pairs, retain the maximum number of singleton
// children for each response to that pair. The second choice may depend on
// the first response, and the third choice on both preceding responses.
struct Triple {
    std::array<Full, 8> cells{};
    int ij, ik, jk;
};

struct Tree {
    std::array<Triple, 20> triples{};
    int pair[6][6]{};

    Tree() {
        int q = 0;
        for (int i = 0; i < 6; ++i)
            for (int j = i + 1; j < 6; ++j) pair[i][j] = q++;
        int n = 0;
        for (int i = 0; i < 6; ++i) for (int j = i + 1; j < 6; ++j)
            for (int k = j + 1; k < 6; ++k) {
                auto& t = triples[n++];
                t.ij = pair[i][j];
                t.ik = pair[i][k];
                t.jk = pair[j][k];
                for (int x = 0; x < 64; ++x) {
                    const int r = ((x >> i) & 1) + 2 * ((x >> j) & 1) + 4 * ((x >> k) & 1);
                    t.cells[r] |= Full{1} << x;
                }
            }
        check(n == 20 && q == 15, "incomplete tests");
    }

    Scores evaluate(const Arm& singles, Sites d) const {
        const Full support = (Full(singles[1] | d) << 32) | (singles[0] | d);
        std::array<Four, 15> after{};
        auto improve = [&](int id, Four scores) {
            for (int j = 0; j < 4; ++j) after[id][j] = std::max(after[id][j], scores[j]);
        };
        for (const auto& t : triples) {
            int s[8];
            for (int r = 0; r < 8; ++r) s[r] = one(t.cells[r] & support);
            improve(t.ij, {s[0] + s[4], s[1] + s[5], s[2] + s[6], s[3] + s[7]});
            improve(t.ik, {s[0] + s[2], s[1] + s[3], s[4] + s[6], s[5] + s[7]});
            improve(t.jk, {s[0] + s[1], s[2] + s[3], s[4] + s[5], s[6] + s[7]});
        }
        Scores zero{}, unit{};
        for (int i = 0; i < 6; ++i) for (int j = i + 1; j < 6; ++j) {
            const auto& s = after[pair[i][j]];
            zero[i] = std::max(zero[i], s[0] + s[2]);
            unit[i] = std::max(unit[i], s[1] + s[3]);
            zero[j] = std::max(zero[j], s[0] + s[1]);
            unit[j] = std::max(unit[j], s[2] + s[3]);
        }
        for (int i = 0; i < 6; ++i) zero[i] += unit[i];
        return zero;
    }
};

void controls() {
    const Tree tree;
    // A cube with words 56..63, complementary points and a completely full support.
    check(tree.evaluate({0, 0xff000000U}, 0) == Scores{8, 8, 8, 0, 0, 0}, "tied openings");
    check(tree.evaluate({site(0), site(31)}, 0) == Scores{2, 2, 2, 2, 2, 2}, "top bit");
    check(tree.evaluate({}, ~Sites{0}) == Scores{}, "no attainable diagnoses");
    // Isolate the alignment condition from the count and profile conditions.
    std::string code(32, '.');
    code[0] = 'B';
    code[7] = 'A';
    const Alignment constraints{Pattern(code)};
    Sites flips;
    check(!constraints.exists(site(1), flips), "incompatible doubleton alignments");
    check(constraints.exists(site(1) | site(3), flips) && flips == site(3), "forced swap");
}

using Key = std::array<int, 5>;  // N, smaller V, larger V, max forced gap, min sum regret
struct Example {
    Count count = 0;
    std::string pattern;
    Sites d = 0, swapped = 0;
    Scores x{}, y{};
};
using Spectrum = std::map<Key, Example>;

void count_pattern(const std::string& code, Spectrum& spectrum) {
    const Pattern p(code);
    const Count total = Count{1} << size(p.vacant);
    const Alignment alignment(p);
    const Tree tree;
    std::vector<Partition> partitions;
    for (int mask = 0; mask < 32; ++mask)
        if (size(mask) == 2) partitions.emplace_back(p, mask);
    std::stable_sort(partitions.begin(), partitions.end(), [](const auto& a, const auto& b) {
        return a.ways < b.ways;
    });
    const auto& first = partitions.front();
    const auto end = std::find_if(partitions.begin(), partitions.end(),
                                  [total](const auto& v) { return v.ways == total; });
    const int ns = 32 - size(p.vacant);
    Count visited = 0, profiles = 0, matches = 0;
    first.placements([&](Sites d) {
        ++visited;
        for (auto it = partitions.begin() + 1; it < end; ++it)
            if (!it->fits(d)) return;
        ++profiles;
        Sites swapped;
        if (!alignment.exists(d, swapped)) return;
        ++matches;
        const Scores x = tree.evaluate(p.left, d), y = tree.evaluate(p.right, d);
        const int u = *std::max_element(x.begin(), x.end());
        const int v = *std::max_element(y.begin(), y.end());
        int forced = 0, loss = 16;
        bool shared = false;
        for (int j = 0; j < 6; ++j) {
            forced = std::max({forced, x[j] - y[j], y[j] - x[j]});
            loss = std::min(loss, (u - x[j]) + (v - y[j]));
            shared |= (x[j] == u && y[j] == v);
        }
        check((u == 0) == (v == 0) && u <= 8 && v <= 8, "invalid optimum");
        check(shared == (loss == 0), "opening tie mismatch");
        const Key key{ns + 2 * size(d), std::min(u, v), std::max(u, v), forced, loss};
        auto& entry = spectrum[key];
        if (!entry.count) entry = {0, code, d, swapped, x, y};
        ++entry.count;
    });
    check(visited == first.ways, "incomplete product");
    std::cout << "P " << code << ' ' << total << ' ' << visited << ' ' << profiles
              << ' ' << matches << std::endl;
}
}  // namespace

int main() {
    controls();
    Spectrum spectrum;
    std::string pattern;
    Count patterns = 0;
    while (std::cin >> pattern) {
        // At most 2^32 placements per input. This bound also protects the
        // common histogram if a malformed input repeats far too many cases.
        check(++patterns < (Count{1} << 32), "too many patterns");
        count_pattern(pattern, spectrum);
    }
    check(patterns && std::cin.eof(), "expected singleton assignments");
    for (const auto& [key, item] : spectrum) {
        std::cout << "S";
        for (int n : key) std::cout << ' ' << n;
        std::cout << ' ' << item.count << ' ' << item.pattern << ' ' << item.d << ' '
                  << item.swapped << ' ';
        for (int x : item.x) std::cout << x;
        std::cout << ' ';
        for (int y : item.y) std::cout << y;
        std::cout << '\n';
    }
    return 0;
}
