// Canonicalize ordered support pairs on the six-bit cube. A set bit at w
// denotes one row with complete word w. The replacement is coordinate 5.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
using Support = std::uint64_t;
using Pair = std::pair<Support, Support>;
using Permutation = std::array<int, 5>;

Support point(int w) { return Support{1} << w; }

// For each coordinate, the words with response 0 are the low half of
// each consecutive block of size 2^(j+1) in the 64-bit support mask.
const auto lower = [] {
    std::array<Support, 6> masks{};
    for (int j = 0; j < 6; ++j)
        for (int w = 0; w < 64; ++w)
            if (!(w & (1 << j))) masks[j] |= point(w);
    return masks;
}();

Support permute(Support s, const Permutation& p) {
    Support image = 0;
    for (int w = 0; w < 64; ++w) {
        if (!(s & point(w))) continue;
        int v = w & 32;
        for (int j = 0; j < 5; ++j) v |= ((w >> j) & 1) << p[j];
        image |= point(v);
    }
    return image;
}

std::array<Support, 64> translations(Support s) {
    std::array<Support, 64> images{};
    images[0] = s;
    for (int j = 0; j < 6; ++j) {
        const int step = 1 << j;
        for (int i = 0; i < step; ++i) {
            // Exchange the two coordinate halves. The new word index is
            // the old index XOR step, with no interaction between bits.
            const auto z = images[i];
            images[i + step] = ((z & lower[j]) << step) | ((z & ~lower[j]) >> step);
        }
    }
    return images;
}

void describe(Support a, Support b) {
    if (a == b) throw std::runtime_error("expected distinct supports");
    Permutation p{0, 1, 2, 3, 4};
    std::array<Pair, 120 * 64> images{};
    std::size_t used = 0;
    do {
        const auto left = translations(permute(a, p));
        const auto right = translations(permute(b, p));
        for (int i = 0; i < 64; ++i) images[used++] = std::minmax(left[i], right[i]);
    } while (std::next_permutation(p.begin(), p.end()));
    if (used != images.size()) throw std::runtime_error("incomplete signed permutations");
    std::sort(images.begin(), images.end());
    const auto end = std::unique(images.begin(), images.end());
    // Each distinct unordered pair gives exactly two ordered pairs,
    // even if another symmetry also realizes their exchange.
    const auto weight = 2 * (end - images.begin());
    std::cout << images[0].first << ' ' << images[0].second << ' ' << weight << '\n';
}
}  // namespace

int main() {
    Support a, b;
    while (std::cin >> a) {
        if (!(std::cin >> b)) return 1;
        describe(a, b);
    }
    return std::cin.eof() ? 0 : 1;
}
