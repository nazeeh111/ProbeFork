// Verify the readout gate budget by direct extension of every feasible prefix.
// Input is the 44-bit wire state from Icarus for every stimulus and specimen.
#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using Signal = unsigned;
using Set = std::bitset<65536>;
constexpr Signal target = 54877;
constexpr Signal full = 65535;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("gate certificate failed");
}

static void visit(std::vector<Signal> &wires, int budget, Set &seen) {
    std::vector<Signal> choices;
    for (unsigned k = 0; k < wires.size(); ++k) {
        for (unsigned i = 0; i <= k; ++i) {
            Signal a = wires[i], b = wires[k];
            for (Signal c : {a & b, a | b, a ^ b}) {
                seen.set(c);
                if (budget > 1) choices.push_back(c);
            }
        }
    }
    if (budget == 1) return;
    std::sort(choices.begin(), choices.end());
    choices.erase(std::unique(choices.begin(), choices.end()), choices.end());
    for (Signal next : choices) {
        if (std::find(wires.begin(), wires.end(), next) != wires.end()) continue;
        wires.push_back(next);
        visit(wires, budget-1, seen);
        wires.pop_back();
    }
}

int main() {
    for (int v = 0; v < 256; ++v) {
        std::array<std::uint64_t, 16> rows{};
        bool separated = true;
        for (int i = 0; i < 16; ++i) {
            int vector, index;
            check(bool(std::cin >> std::dec >> vector >> index >> std::hex >> rows[i]));
            check(v == vector && i == index && rows[i] < (std::uint64_t(1) << 44));
            for (int j = 0; j < i; ++j)
                if (rows[i] == rows[j] && (((target >> i) ^ (target >> j)) & 1u))
                    separated = false;
        }
        if (!separated) {
            std::cout << v << "\t0\n";
            continue;
        }
        std::vector<Signal> wires{0, full};
        for (unsigned j = 0; j < 44; ++j) {
            Signal mask = 0;
            for (unsigned k = 0; k < 16; ++k)
                mask |= Signal((rows[k] >> j) & 1u) << k;
            wires.push_back(mask);
        }
        std::sort(wires.begin(), wires.end());
        wires.erase(std::unique(wires.begin(), wires.end()), wires.end());
        Set possible;
        for (Signal z : wires) possible.set(z);
        visit(wires, 3, possible);
        check(!possible.test(target) && !possible.test(target ^ full));
        std::cout << v << '\t' << possible.count() << '\n';
    }
}
