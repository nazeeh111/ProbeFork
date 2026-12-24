// Simulate the same global priority order on all branches of the two arms.
// Inputs are public binary splits and base action ties. No oracle scores.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

using Byte = std::uint8_t;
using Counts = std::array<Byte, 120>;

// Each state row stores [stop count (-1 = continue), 5 x (balance, lo, hi)].
// Children have strictly larger indices. A zero balance indicates an illegal cut.
// Roots are a contiguous prefix. Output fields for each model, arm and order are
// direct opening, direct certificate count, rollout opening, rollout count.
extern "C" int census(int rows, int roots, int models, const int* nodes,
                      const Byte* ties, Byte* output) {
    if (rows < roots || roots < 1 || models < 1) return 1;
    std::array<Counts, 32> priority{};
    std::array<int, 5> order{0,1,2,3,4};
    int index = 0;
    do {
        for (int code=1; code<32; ++code)
            for (int j: order) {
                if (code & (1 << j)) {
                    priority[code][index] = static_cast<Byte>(j);
                    break;
                }
            }
        ++index;
    } while (std::next_permutation(order.begin(),order.end()));
    if (index != 120) return 2;
    std::vector<int> legal(rows);
    for (int s=0; s<rows; ++s) {
        const int* node = nodes + 16*s;
        if (node[0] == 0 || node[0] == 1) {
            if (s < roots) return 3;
            continue;
        }
        if (node[0] != -1) return 4;
        for (int j=0; j<5; ++j) {
            const int* cut = node + 1 + 3*j;
            if (!cut[0]) continue;
            if (cut[0]<0 || cut[0]>10 || cut[1]<=s || cut[1]>=rows ||
                cut[2]<=s || cut[2]>=rows) return 5;
            legal[s] |= 1 << j;
        }
        if (!legal[s]) return 6;
    }
    std::vector<Counts> direct(rows), rollout(rows);
    for (int model=0; model<models; ++model) {
        for (int s=rows-1; s>=0; --s) {
            const int* node = nodes + 16*s;
            if (!legal[s]) {
                direct[s].fill(static_cast<Byte>(node[0]));
                rollout[s] = direct[s];
                continue;
            }
            const unsigned mask = ties[model*rows + s];
            if (!mask || (mask & ~legal[s])) return 7;
            for (int t=0; t<120; ++t) {
                int a = priority[mask][t];
                int best = -1, maxima = 0;
                for (int j=0; j<5; ++j) {
                    const int* cut = node + 1 + 3*j;
                    if (!cut[0]) continue;
                    int count = direct[cut[1]][t] + direct[cut[2]][t];
                    if (j == a) direct[s][t] = static_cast<Byte>(count);
                    int score = 32*count + cut[0];
                    if (score > best) { best = score; maxima = 0; }
                    if (score == best) maxima |= 1 << j;
                }
                int b = priority[maxima][t];
                const int* cut = node + 1 + 3*b;
                int achieved = rollout[cut[1]][t] + rollout[cut[2]][t];
                if (achieved < best/32 || achieved < direct[s][t] || achieved>20) return 8;
                rollout[s][t] = static_cast<Byte>(achieved);
                if (s < roots) {
                    Byte* r = output + ((model*roots+s)*120+t)*4;
                    r[0] = static_cast<Byte>(a);
                    r[1] = direct[s][t];
                    r[2] = static_cast<Byte>(b);
                    r[3] = rollout[s][t];
                }
            }
        }
    }
    return 0;
}
