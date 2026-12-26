// Score a policy under all priorities. The tables control branch weights,
// never the action chosen at an indistinguishable history.
#include <cstdint>

namespace {
using Byte = std::uint8_t;
}

extern "C" int paths(int count, int n, int m, int permutations,
                     const Byte* picks, const Byte* opening,
                     const Byte* second, const Byte* third,
                     const Byte* sizes, const Byte* isolated,
                     Byte* out) {
    if (count < 1 || count > 10000 || n < 2 || n > 64 || m < 3 ||
        m > 7 || permutations < 1 || permutations > 5040) return 1;
    for (int table = 0; table < count; ++table) {
        for (int p = 0; p < permutations; ++p) {
            const int index = table*permutations + p;
            const int j = opening[index];
            if (j >= m) return 2;
            int certified = 0, spent = n, total = 0;
            for (int b = 0; b < 2; ++b) {
                const int h = (table*m+j)*2 + b;
                const int live = sizes[h*m*2] + sizes[h*m*2+1];
                if (!live) return 3;
                total += live;
                if (live == 1) {
                    ++certified;
                    continue;
                }
                const int mask = second[h];
                if (mask <= 0 || mask >= (1<<m)) return 4;
                const int a = picks[mask*permutations+p];
                if (a >= m || a == j) return 5;
                spent += live;
                int children = 0;
                for (int c = 0; c < 2; ++c) {
                    const int g = (h*m+a)*2+c;
                    const int survivors = sizes[g];
                    if (!survivors) return 6;
                    children += survivors;
                    if (survivors == 1) {
                        ++certified;
                        continue;
                    }
                    const int best = third[g];
                    if (best <= 0 || best >= (1<<m)) return 7;
                    const int last = picks[best*permutations+p];
                    if (last >= m || last == j || last == a) return 8;
                    spent += survivors;
                    const int wins = isolated[g*m+last];
                    if (wins > 2 || (wins == 2 && survivors != 2)) return 9;
                    certified += wins;
                }
                if (children != live) return 10;
            }
            if (total != n || spent > n*3 || certified > n) return 11;
            out[3*index] = static_cast<Byte>(j);
            out[3*index+1] = static_cast<Byte>(certified);
            out[3*index+2] = static_cast<Byte>(spent);
        }
    }
    return 0;
}
