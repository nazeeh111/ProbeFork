// Exact order statistics for a wide, discrete bootstrap distribution.
// Half the draws are grouped by multiplicities. No random numbers or floats.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using Score = std::int64_t;
using Count = std::uint64_t;
using Wide = unsigned __int128;
using List = std::vector<std::pair<Score, Count>>;

std::string decimal(Wide x) {
    std::string s;
    do {
        s.push_back(char('0' + x % 10));
        x /= 10;
    } while (x);
    std::reverse(s.begin(), s.end());
    return s;
}

// For r remaining draws there are choose(r,k) ways to assign k positions
// to the current seed. The resulting product is a multinomial count.
void append(List& out, const std::vector<Score>& samples, std::size_t i,
            int r, Score value, Count ways) {
    if (!r || i + 1 == samples.size()) {
        out.emplace_back(value + r * samples[i], ways);
        return;
    }
    Count choose = 1;
    for (int k = 0; k <= r; ++k) {
        append(out, samples, i + 1, r - k, value + k * samples[i], ways * choose);
        choose = choose * (r - k) / (k + 1);
    }
}

List half(const std::vector<Score>& samples, int draws) {
    List a;
    append(a, samples, 0, draws, 0, 1);
    std::sort(a.begin(), a.end());
    std::size_t used = 0;
    Count weight = 0;
    for (auto [score, tally] : a) {
        weight += tally;
        if (used && a[used - 1].first == score) a[used - 1].second += tally;
        else a[used++] = {score, tally};
    }
    a.resize(used);
    Count expected = 1;
    for (int k = 0; k < draws; ++k) expected *= samples.size();
    if (weight != expected) throw std::runtime_error("half-law weight");
    return a;
}

void evaluate(const std::vector<Score>& samples, const std::array<Count, 4>& ranks) {
    const int n = int(samples.size());
    const List left = half(samples, n / 2);
    List right = half(samples, n - n / 2);
    for (std::size_t j = 1; j < right.size(); ++j) right[j].second += right[j - 1].second;

    // With 16 seeds, each half has mass 2^32 and the total is exactly
    // 2^64. Cast before multiplying and keep the accumulator wider.
    auto cdf = [&](Score x) {
        Wide count = 0;
        std::size_t j = right.size();
        for (auto [value, ways] : left) {
            while (j && value + right[j - 1].first > x) --j;
            if (!j) break;
            count += Wide(ways) * right[j - 1].second;
        }
        return count;
    };
    const Score minimum = left.front().first + right.front().first;
    const Score maximum = left.back().first + right.back().first;
    Wide total = 1;
    for (int i = 0; i < n; ++i) total *= n;
    if (cdf(maximum) != total || cdf(minimum - 1)) throw std::runtime_error("total mass");
    std::cout << decimal(cdf(0));
    Score lo = minimum;
    Wide mass = cdf(lo);
    for (Count rank : ranks) {
        if (rank >= total) throw std::runtime_error("order index");
        if (mass <= rank) {
            Score hi = maximum;
            while (lo < hi) {
                const Score mid = lo + (hi - lo) / 2;
                if (cdf(mid) > rank) hi = mid;
                else lo = mid + 1;
            }
            mass = cdf(lo);
        }
        if (mass <= rank || cdf(lo - 1) > rank) throw std::runtime_error("order boundary");
        std::cout << ' ' << lo;
    }
    std::cout << '\n';
}
}  // namespace

int main() {
    int n;
    while (std::cin >> n) {
        if (n < 2 || n > 16) return 1;
        std::vector<Score> samples(n);
        constexpr Score limit = Score(1) << 48;
        for (auto& x : samples)
            if (!(std::cin >> x) || x < -limit || x > limit) return 2;
        std::array<Count, 4> ranks{};
        for (auto& r : ranks) if (!(std::cin >> r)) return 3;
        if (!std::is_sorted(ranks.begin(), ranks.end())) return 4;
        evaluate(samples, ranks);
    }
    return std::cin.eof() ? 0 : 5;
}
