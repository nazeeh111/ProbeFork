// Independent public selector inputs and pooled reader messages.
// All sizes are fixed by this experiment. Neither routine accepts a hidden row.
#include <algorithm>
#include <array>
#include <cstdint>

namespace {
using Counts = std::array<double,16>;
using Mask = uint32_t;

int population(Mask s) { return __builtin_popcount(s); }
int first(Mask s) { return __builtin_ctz(s); }

struct Table {
    Mask word[16]{};
    Mask cell[16]{};

    explicit Table(const Mask *columns) {
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 7; ++j)
                word[i] |= ((columns[j] >> i) & 1) << j;
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 16; ++j)
                if (word[i] == word[j]) cell[i] |= 1u << j;
    }

    // Each class contributes one representative, weighted by its multiplicity
    // only in the row-based features.
    Counts describe(const Mask *columns, Mask rows, int h) const {
        const int width = population(rows);
        Mask reps = 0;
        int singles = 0, squares = 0;
        for (Mask s = rows; s;) {
            const Mask block = cell[first(s)];
            const int size = population(block);
            squares += size * size;
            singles += size == 1;
            reps |= s & -s;
            s &= ~block;
        }
        const int n = population(reps);
        int best_w = 0, best_n = 0, sum_w = 0, sum_n = 0;
        Mask cuts[7];
        int valid = 0, distinct = 0;
        for (int j = 0; j < 7; ++j) {
            const Mask a = rows & columns[j], b = rows ^ a;
            if (!(a && b)) continue;
            ++valid;
            const Mask cut = std::min(a,b);
            if (std::find(cuts, cuts + distinct, cut) == cuts + distinct) cuts[distinct++] = cut;
            const int w = std::min(population(a), population(b));
            const int k = std::min(population(a & reps), population(b & reps));
            best_w = std::max(w, best_w);
            best_n = std::max(k, best_n);
            sum_w += w;
            sum_n += k;
        }
        Counts values = {
            width / 16., n / 16., double(n) / (n + (1 << (h - 1))),
            double(squares) / (width * width), double(singles) / n,
            2. * best_w / width, 2. * best_n / n, 2. * sum_w / 7. / width,
            2. * sum_n / 7. / n, valid / 7., distinct / 7.
        };
        if (n == 1) return values;
        int one = 0, two = 0, nearest = 0, isolated = 0, worst = 0;
        for (Mask s = reps; s; s &= s - 1) {
            int i = first(s);
            const int size = population(cell[i]);
            int distance = 8;
            for (Mask t = reps & ~(1u << i); t; t &= t - 1) {
                const int d = population(word[i] ^ word[first(t)]);
                one += d == 1;
                two += d == 2;
                distance = std::min(distance, d);
            }
            nearest += size * distance;
            int fewest = n;
            for (int j = 0; j < distinct; ++j) {
                const Mask side = (cuts[j] >> i & 1) ? cuts[j] : ~cuts[j];
                fewest = std::min(fewest, population(reps & side));
            }
            isolated += size * (fewest == 1);
            worst = std::max(worst, fewest);
        }
        values[11] = double(one) / (n * (n - 1));
        values[12] = double(two) / (n * (n - 1));
        values[13] = double(nearest) / (width * 7);
        values[14] = double(isolated) / width;
        values[15] = double(worst) / n;
        return values;
    }
};
} // namespace

extern "C" void summaries(int count, const Mask *columns, const Mask *states, int h, float *out) {
    for (int i = 0; i < count; ++i, columns += 7) {
        Table table(columns);
        const Mask state = states[i];
        for (int j = 0; j < 7; ++j, out += 34) {
            const Mask yes = state & columns[j], no = state ^ yes;
            if (!(yes && no)) continue; // unscored, masked out
            auto a = table.describe(columns,yes,h), b = table.describe(columns,no,h);
            if (b < a) std::swap(a,b);
            for (int k = 0; k < 16; ++k) {
                out[2*k] = float(a[k]);
                out[2*k+1] = float(b[k]);
            }
            out[32] = h / 8.f;
            out[33] = 7.f / 25.f;
        }
    }
}

// The 8 x 8 x 8 x 2 edge vocabulary indexes (mismatch i, mismatch j,
// full word distance, self-loop). Accumulate in ascending neighbour order.
extern "C" void pool(int count, const uint8_t *mis, const uint8_t *distance,
                     const double *edge, double *out) {
    for (int n = 0; n < count; ++n, mis += 16) {
        for (int i = 0; i < 16; ++i, out += 24) {
            for (int j = 0; j < 16; ++j) {
                const int index = 128 * mis[i] + 16 * mis[j] + 2 * *distance++ + (i == j);
                const double *x = edge + 12 * index;
                for (int k = 0; k < 12; ++k) {
                    out[k] = j ? std::max(out[k], x[k]) : x[k];
                    out[12+k] = j ? out[12+k] + x[k] : x[k];
                }
            }
            for (int k = 12; k < 24; ++k) out[k] /= 16;
        }
    }
}
