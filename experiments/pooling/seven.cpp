// Generate seven-test opening conflicts from occupied sites
// on six unchanged bits (x,y0,y1,z0,z1,z2). No learned score is used.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>

namespace {
using Mask = std::uint64_t;
using Menu = std::array<Mask, 7>;

constexpr Mask bit(int k) { return Mask(1) << k; }
constexpr Mask changed = bit(0) | bit(1) | bit(6) | bit(7);
constexpr Mask fixed = bit(56) | bit(62);
constexpr Mask singles = changed | fixed;
int size(Mask m) { return __builtin_popcountll(m); }
int index(Mask m) { return __builtin_ctzll(m); }

// Ordinary sites strictly inside the subcube spanned by two endpoints.
Mask between[64][64] = {};

void setup() {
    for (int i = 0; i < 64; ++i)
        for (int j = 0; j < 64; ++j)
            for (int k = 0; k < 64; ++k)
                if (k != i && k != j && !((k ^ i) & (k ^ j))) between[i][j] |= bit(k);
}

int final_best(Mask live, const Menu& menu) {
    if (size(live) <= 2) return size(live);
    for (Mask col : menu)
        if (size(live & col) == 1 || size(live & ~col) == 1) return 1;
    return 0;
}

int two_left(Mask live, const Menu& menu) {
    int best = 0;
    for (Mask col : menu)
        best = std::max(best, final_best(live & col, menu) + final_best(live & ~col, menu));
    return best;
}

struct Value {
    int count = -1;
    int choices = 0;
};

Value opening(const Menu& menu) {
    constexpr Mask all = bit(34) - 1;
    Value v;
    for (int j = 0; j < 7; ++j) {
        const int q = two_left(menu[j], menu) + two_left(all ^ menu[j], menu);
        if (q > v.count) v = {q, 0};
        if (q == v.count) v.choices |= 1 << j;
    }
    return v;
}

// On x=0 give complementary y patterns the same number of doubletons.
// A doubleton has one name at either value of the seventh test.
Mask sample(std::mt19937& rng) {
    Mask doubles = 0;
    const int pairs = 5 + int(rng() % 2);
    for (int j = 0; j < pairs; ++j) {
        const int base = int(rng() % 2);
        for (int y : {base, base ^ 3}) {
            // The smallest bucket contains six eligible sites.
            Mask site;
            do {
                site = bit(2 * y + 8 * int(rng() % 8));
            } while (site & (singles | doubles));
            doubles |= site;
        }
    }
    while (size(doubles) < 14) {
        const Mask site = bit(1 + 2 * int(rng() % 32));
        if (!(site & singles)) doubles |= site;
    }
    return doubles;
}

// An occupied interval with just two sites, at least one a singleton,
// forces both to have the same change status for named diagnoses.
bool assign(Mask doubles, Mask& flip) {
    const Mask occupied = singles | doubles;
    Mask forced[2] = {changed, fixed};
    for (int k = 0; k < 2; ++k) {
        for (Mask s = k ? fixed : changed; s; s &= s - 1) {
            const int i = index(s);
            for (Mask t = k ? doubles : doubles | fixed; t; t &= t - 1) {
                const int j = index(t);
                if (!(occupied & between[i][j])) forced[k] |= bit(j);
            }
        }
    }
    if (forced[0] & forced[1]) return false;
    flip = forced[0];
    return true;
}

void emit(int attempt, Mask doubles, Mask flip) {
    Menu a{};
    Mask shifted = 0;
    int n = 0;
    for (Mask s = doubles | singles; s; s &= s - 1) {
        const int i = index(s);
        const int count = (doubles & bit(i)) ? 2 : 1;
        for (int j = 0; j < count; ++j, ++n) {
            for (int k = 0; k < 6; ++k) a[k] |= Mask((i >> k) & 1) << n;
            const int e = (changed & bit(i)) ? ((i ^ (i >> 1)) & 1) : j;
            a[6] |= Mask(e) << n;
            if (flip & bit(i)) shifted |= bit(n);
        }
    }
    Menu b = a;
    b[6] ^= shifted;
    const Value left = opening(a), right = opening(b);
    if (left.choices & right.choices) return;
    std::cout << attempt << ' ' << doubles << ' ' << flip;
    for (Mask col : a) std::cout << ' ' << col;
    std::cout << ' ' << b[6] << ' ' << left.count << ' ' << right.count << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    std::mt19937 rng(static_cast<unsigned>(std::stoul(argv[1])));
    const int count = std::stoi(argv[2]);
    setup();
    for (int i = 0; i < count; ++i) {
        const Mask doubles = sample(rng);
        Mask flip = 0;
        if (assign(doubles, flip)) emit(i, doubles, flip);
    }
}
