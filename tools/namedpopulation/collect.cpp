// Reuse the audited six-test primitives without changing its published receipt.
// Its original main writes one example per bin. Here we need every disjoint pair.
#define main sixcheck_main
#include "../sixcheck/enumerate.cpp"
#undef main

namespace {
void collect(const std::string& code, int index) {
    const Pattern p(code);
    const Alignment alignment(p);
    const Tree tree;
    std::vector<Partition> tests;
    const Count total = Count{1} << size(p.vacant);
    for (int mask = 0; mask < 32; ++mask)
        if (size(mask) == 2) tests.emplace_back(p, mask);
    std::stable_sort(tests.begin(), tests.end(), [](const auto& a, const auto& b) {
        return a.ways < b.ways;
    });
    Count visited = 0, profiles = 0, matched = 0;
    tests.front().placements([&](Sites d) {
        ++visited;
        for (std::size_t i = 1; i < tests.size() && tests[i].ways < total; ++i)
            if (!tests[i].fits(d)) return;
        ++profiles;
        Sites flipped;
        if (!alignment.exists(d, flipped)) return;
        ++matched;
        const auto a = tree.evaluate(p.left, d);
        const auto b = tree.evaluate(p.right, d);
        const int x = *std::max_element(a.begin(), a.end());
        const int y = *std::max_element(b.begin(), b.end());
        for (int j = 0; j < 6; ++j)
            if (a[j] == x && b[j] == y) return;
        std::cout << index << '\t' << d << '\t' << flipped << '\n';
    });
    check(visited == tests.front().ways, "placement count");
    std::cout << "P " << code << ' ' << total << ' ' << visited << ' ' << profiles << ' '
              << matched << std::endl;
}
}  // namespace

int main() {
    controls();
    std::string code;
    int index = 0;
    while (std::cin >> code) collect(code, ++index);
    check(index == 21 && std::cin.eof(), "expected 21 normalized singleton patterns");
}
