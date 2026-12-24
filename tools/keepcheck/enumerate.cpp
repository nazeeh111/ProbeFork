// Reconstruct complete success-set families, all reference optima and
// canonical decisions on each panel. The only inputs are the public
// columns, changed slot, budget and independent neural action table.
//
// Exchange native int32 records with replay.py over standard streams.
// No archive-reading, neural or production planning code is linked.

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
constexpr int N = 16, K = 64, W = 8, H = 4, FULL = (1 << N) - 1;
constexpr int R = K + 13;           // 64 rollouts and 13 portfolios
constexpr int STEP = K, SAFE = K + R, KEEP = SAFE + K;
constexpr int TOTAL = KEEP + K, RULES = TOTAL + K;
using Pair = std::pair<int, int>;

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

int get(int lo, int hi) {
    std::int32_t x;
    std::cin.read(reinterpret_cast<char*>(&x), sizeof(x));
    check(std::cin.good(), "truncated input");
    check(x >= lo && x <= hi, "out-of-range input");
    return x;
}

int weight(int mask) { return __builtin_popcount(static_cast<unsigned>(mask)); }

struct Cell;
struct Fork {
    int test;
    Cell *zero, *one;
    int balance() const;
    int baseline(int actor) const;
    int continuation(int actor) const;
};

struct Cell {
    int live = 0, h = 0;
    int mass = 0, kinds = 0, collision = 0, cap = 0;
    int possible = 0, never = 0;
    Pair best{0, 0};               // total, negative cost
    std::vector<int> outcomes;     // one mask per distinct certified row set
    std::vector<Fork> options;
    std::array<int, K> incumbent{};
    std::array<int, SAFE + K> action{};
    std::map<int, Pair> local;

    Pair priority(int required, bool protect) {
        // Optimize directly on the sets, without integer weights or row copies.
        int part = required & live, key = part + ((FULL + 1) * int(protect));
        auto p = local.try_emplace(key, Pair{0, 0});
        auto& value = p.first->second;
        if (p.second) {
            for (int mask : outcomes) {
                int common = weight(mask & part), total = weight(mask);
                value = std::max(value, protect ? Pair{common, total} : Pair{total, common});
            }
        }
        return value;
    }

    int exact(int required, bool protect) {
        // A branch is available iff independent optimal child sets witness
        // the optimum on the parent. First in the public order wins a tie.
        auto target = priority(required, protect);
        for (auto f : options) {
            auto a = f.zero->priority(required, protect);
            auto b = f.one->priority(required, protect);
            if (Pair{a.first + b.first, a.second + b.second} == target) return f.test;
        }
        throw std::runtime_error("no witness for a priority optimum");
    }
};

int Fork::balance() const { return std::min(zero->mass, one->mass); }

int Fork::baseline(int actor) const {
    return zero->incumbent[actor] | one->incumbent[actor];
}

int Fork::continuation(int actor) const {
    if (actor < K) return weight(baseline(actor));
    // Portfolio membership is shared, but each simulated side selects
    // its own best continuation. One of the two sides may be terminal.
    int extra = actor == K ? 1 : 4 + 5 * (actor - K - 1);
    auto best = [extra](const Cell* s) {
        int v = 0;
        for (int a : {0, 2, 3, extra}) v = std::max(v, weight(s->incumbent[a]));
        return v;
    };
    return best(zero) + best(one);
}

struct Menu {
    int width, horizon, skip;
    std::array<int, W> tests{};
    std::array<int, N> group{};
    std::array<int, H> nodes{};
    std::map<Pair, Cell> states;
    std::map<Pair, std::array<int, K-4>> predicted;
    std::vector<std::int32_t> output;

    Menu(int m, int b) : width(m), horizon(b), skip(get(0, m-1)) {
        for (int j = 0; j < m; ++j) tests[j] = get(1, FULL-1);
        for (int i = 0; i < N; ++i) {
            for (int r = 0; r < N; ++r) {
                bool same = true;
                for (int col : tests) if (((col >> i) ^ (col >> r)) & 1) same = false;
                if (same) group[i] |= 1 << r;
            }
        }
        int supplied = get(1, 65536);
        for (int t = 0; t < supplied; ++t) {
            int h = get(1, b), live = get(1, FULL);
            auto p = predicted.try_emplace(Pair{live, h});
            check(p.second, "duplicate decision state");
            for (int& action : p.first->second) action = get(0, m-1);
        }
    }

    void classify(Cell& x) {
        // Exact partition via agreement on all bits. Under the uniform
        // posterior, collision is the ordered unequal-class edge mass
        // multiplied by side mass. Only its comparisons matter.
        x.mass = weight(x.live);
        std::vector<int> sizes;
        int unequal = 0;
        for (int i=0; i<N; ++i) {
            if (!(x.live & (1 << i))) continue;
            check((x.live & group[i]) == group[i], "cut a complete tie");
            if (!(group[i] & ((1 << i) - 1))) sizes.push_back(weight(group[i]));
            unequal += weight(x.live & ~group[i]);
        }
        x.kinds = int(sizes.size());
        x.collision = x.mass * unequal;
        std::sort(sizes.rbegin(), sizes.rend());
        int limit = x.kinds > (1 << x.h) ? (1 << x.h) - 1 : x.kinds;
        for (int i = 0; i < limit; ++i) x.cap += sizes[i];
    }

    void decisions(Cell& x) {
        // Find the four heuristic actions and verify every learned action
        // without consulting any rollout or optimum.
        std::array<Pair, 4> quality;
        quality.fill({-100000, -1});
        for (const auto& f : x.options) {
            int ready = 0;
            for (const auto* side : {f.zero, f.one})
                if (side->kinds == 1) ready += side->mass;
            std::array<Pair, 4> v = {{
                {f.balance(), 0},
                {std::min(f.zero->kinds, f.one->kinds), 0},
                {-f.zero->collision - f.one->collision, 0},
                {x.h == 1 ? ready : 0, f.balance()}
            }};
            for (int i=0; i<4; ++i) {
                if (v[i] <= quality[i]) continue;
                quality[i] = v[i];
                x.action[i] = f.test;
            }
        }
        auto it = predicted.find({x.live, x.h});
        check(it != predicted.end(), "missing neural state");
        std::copy(it->second.begin(), it->second.end(), x.action.begin() + 4);
        predicted.erase(it);
        // Only the selected base action's child base sets are combined.
        for (int i=0; i<K; ++i) {
            auto fit = std::find_if(x.options.begin(), x.options.end(),
                                    [&](Fork f){ return f.test == x.action[i]; });
            check(fit != x.options.end(), "base action is not informative");
            x.incumbent[i] = fit->baseline(i);
        }
        for (int i=0; i<R; ++i) {
            Pair top{-1,-1}, safe{-1,-1};
            for (const auto& f : x.options) {
                Pair p{f.continuation(i), f.balance()};
                if (p > top) {
                    top = p;
                    x.action[STEP+i] = f.test;
                }
                if (i < K && (x.incumbent[i] & ~f.baseline(i)) == 0 && p > safe) {
                    safe = p;
                    x.action[SAFE+i] = f.test;
                }
            }
            check(i >= K || safe.first >= weight(x.incumbent[i]), "incumbent infeasible");
        }
    }

    Cell& visit(int live, int h) {
        auto p = states.try_emplace(Pair{live,h});
        Cell& x = p.first->second;
        if (!p.second) return x;
        x.live=live;
        x.h=h;
        x.action.fill(-1);
        classify(x);
        if (x.kinds == 1 || !h) {
            int wins = x.kinds == 1 ? live : 0;
            x.outcomes.push_back(wins);
            x.never = x.best.first = weight(wins);
            x.possible = wins;
            x.incumbent.fill(wins);
            return x;
        }
        ++nodes[horizon-h];
        x.outcomes.push_back(0);    // Voluntary stop in a nonpure cell.
        for (int i=0; i<width; ++i) {
            int s = live & tests[i];
            if (s == 0 || s == live) continue;
            Cell& a = visit(live ^ s,h-1);
            Cell& b = visit(s,h-1);
            x.options.push_back({i, &a, &b});
            Pair trial{a.best.first+b.best.first, a.best.second+b.best.second-x.mass};
            x.best=std::max(x.best,trial);
            if (i != skip) x.never = std::max(x.never,a.never+b.never);
            for (int left : a.outcomes)
                for (int right : b.outcomes)
                    x.outcomes.push_back(left | right);
        }
        std::sort(x.outcomes.begin(),x.outcomes.end());
        x.outcomes.erase(std::unique(x.outcomes.begin(),x.outcomes.end()),x.outcomes.end());
        int best=0;
        for (int w : x.outcomes) {
            x.possible |= w;
            best=std::max(best,weight(w));
        }
        check(best == x.best.first, "wrong reachable optimum");
        decisions(x);
        return x;
    }

    void prices(const Cell& root) {
        for (int r = 0; r < N; ++r) {
            int solve=-1, miss=-1, depth=horizon+1;
            for (int mask : root.outcomes) {
                if (mask & (1 << r)) solve=std::max(solve,weight(mask));
                else miss=std::max(miss,weight(mask));
            }
            // A unique complete class obtained on a path is obtained by
            // exactly the same set of tests in a nonadaptive schedule.
            for (int set=0; set<(1<<width); ++set) {
                if (weight(set)>=depth) continue;
                int live=FULL;
                for (int j=0; j<width; ++j)
                    if (set & (1<<j)) live &= tests[j] >> r & 1 ? tests[j] : ~tests[j];
                if (group[r] == live) depth=weight(set);
            }
            check((depth <= horizon) == (solve >= 0), "static/adaptive disagreement");
            int status = solve < 0 ? 0 : solve < root.best.first ? 1 :
                         miss == root.best.first ? 2 : 3;
            output.push_back(status);
            output.push_back(solve < 0 ? -1 : depth);
            output.push_back(solve < 0 ? -1 : root.best.first - solve);
            output.push_back(miss < 0 ? -1 : root.best.first - miss);
        }
    }

    // Reconstruct a single tree per policy, never conditioning the choice
    // on which row is used to replay the observed branch.
    int walk(Cell& x, int policy, int protect, int* history, int* live, int* loss) {
        if (x.options.empty()) {
            for (int i=0; i<N; ++i) if (x.live & (1<<i)) live[i]=x.live;
            return x.kinds==1 ? x.live : 0;
        }
        int choice = policy >= KEEP ? x.exact(protect, policy < TOTAL) : x.action[policy];
        const Fork* selected = nullptr;
        for (const Fork& f : x.options) if (f.test==choice) selected=&f;
        check(selected != nullptr, "missing choice");
        int depth=horizon-x.h;
        for (int i=0; i<N; ++i) {
            if (!(x.live & (1<<i))) continue;
            history[i*horizon+depth]=choice;
            if (loss[i]<0) {
                int available=selected->zero->possible | selected->one->possible;
                if (!(available & (1<<i))) loss[i]=depth+1;
            }
        }
        int a = walk(*selected->zero, policy, protect, history, live, loss);
        int b = walk(*selected->one, policy, protect, history, live, loss);
        return a | b;
    }

    void emit() {
        Cell& root = visit(FULL,horizon);
        check(predicted.empty(), "unreachable decisions supplied");
        check(int(root.options.size())==width, "unneeded root action");
        output.push_back(int(root.outcomes.size()));
        output.push_back(root.never);
        for (int j=0;j<horizon;++j) output.push_back(nodes[j]);
        output.insert(output.end(),group.begin(),group.end());
        output.push_back(root.best.first);
        output.push_back(-root.best.second);
        for (const auto& f : root.options) {
            output.push_back(f.zero->best.first + f.one->best.first);
            output.push_back(N - f.zero->best.second - f.one->best.second);
        }
        for (const auto& f : root.options) output.push_back(f.zero->cap + f.one->cap);
        for (int p=0;p<R;++p)
            for (const auto& f : root.options) output.push_back(f.continuation(p));
        prices(root);

        for (int p=0;p<RULES;++p) {
            int idx = p < K ? p : p < SAFE ? p-STEP : (p-SAFE)%K;
            int protect=idx < K ? root.incumbent[idx] : 0;
            int path[N*H], live[N]{}, first[N];
            std::fill(path,path+N*H,-1);
            for (int i=0;i<N;++i) first[i]=(root.possible & (1<<i)) ? -1 : 0;
            int wins = walk(root,p,protect,path,live,first);
            check(std::binary_search(root.outcomes.begin(),root.outcomes.end(),wins),
                  "deployed mask not in support");
            for (int i=0;i<N;++i) {
                check((first[i]<0) == (live[i]==group[i]), "diagnosis mismatch");
                check((first[i]<0) == bool(wins & (1<<i)), "wrong success mask");
            }
            if (p<STEP) check(protect == wins,"incorrect incumbent");
            if (p>=STEP && p<SAFE && idx<K)
                check(weight(wins)>=weight(protect),"ordinary rollout lost aggregate");
            if (p>=SAFE && p<TOTAL)
                check(!(protect & ~wins),"failed to preserve a success");
            if (p>=KEEP) {
                int kept=weight(protect & wins), total=weight(wins);
                Pair value = p<TOTAL ? Pair{kept,total} : Pair{total,kept};
                check(value == root.priority(protect,p<TOTAL), "failed to reach weighted target");
            }
            output.push_back(wins);
            output.insert(output.end(),path,path+N*horizon);
            output.insert(output.end(),live,live+N);
            output.insert(output.end(),first,first+N);
        }
        output.insert(output.end(),root.outcomes.begin(),root.outcomes.end());
        std::cout.write(reinterpret_cast<const char*>(output.data()),
                        static_cast<std::streamsize>(sizeof(std::int32_t)*output.size()));
    }
};
} // namespace

int main() {
    try {
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        int count=get(1,64), width=get(1,W), h=get(1,H);
        for (int i=0;i<count;++i) Menu(width,h).emit();
        check(std::cin.peek() == std::char_traits<char>::eof(),"unexpected trailing inputs");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "enumerate: " << e.what() << "\n";
        return 1;
    }
}
