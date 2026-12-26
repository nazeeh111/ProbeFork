// Literal useful decision trees, independently of the Python projection DP.
// Input per fixture is seven x masks followed by seven y and seven z masks.
#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using Cell = std::array<unsigned, 3>;
using Words = std::array<std::array<unsigned, 16>, 3>;

static int count(unsigned x) { return int(std::bitset<16>(x).count()); }
static int mass(Cell x) { return count(x[0]) + count(x[1]); }
static int names(Cell x, int other) { return count(x[0] | x[other]); }

static void require(bool ok) {
    if (!ok) throw std::logic_error("invalid two-arrangement cell");
}

struct Outcome {
    int a, b, assisted, joint, reveal, cost;
    std::uint32_t pa, pb;
    Outcome pair(Outcome t, int price) const {
        return {a+t.a, b+t.b, assisted+t.assisted, joint+t.joint,
                reveal+t.reveal, cost+t.cost+price, pa|t.pa, pb|t.pb};
    }
};

struct Record {
    int best=-1, cost=0, all=0, cheap=0;
    void add(int v, int c) {
        if (v>best) { best=v; cost=c; all=cheap=0; }
        if (v!=best) return;
        ++all;
        if (c<cost) { cost=c; cheap=0; }
        if (c==cost) ++cheap;
    }
    void print() const {
        std::cout << ' ' << best << ' ' << cost << ' ' << all << ' ' << cheap;
    }
};

struct Coverage {
    // For every attained count, accumulate the union of its wins and of its misses.
    std::array<std::uint32_t,33> wins{}, misses{};
    void add(int score, std::uint32_t solved) {
        wins.at(score) |= solved;
        misses.at(score) |= ~solved;
    }
    void print(int top) const {
        std::cout << ' ' << std::uint32_t(~misses.at(top));
        for (int w=0; w<32; ++w) {
            int best=top;
            while (best>=0 && !((wins.at(best)>>w)&1u)) --best;
            std::cout << ' ' << (best<0?-1:top-best);
        }
    }
};

struct Instrument {
    std::array<Cell, 7> yes{};
    Words word{};
    explicit Instrument(const std::array<unsigned,21>& masks) {
        for (int t=0;t<3;++t) for (int j=0;j<7;++j) {
            unsigned c=masks[t*7+j];
            require(c<=65535);
            yes[j][t]=c;
            for (int w=0;w<16;++w) word[t][w]|=((c>>w)&1u)<<j;
        }
    }
    Outcome stop(Cell s) const {
        require(count(s[1])==count(s[2]));
        std::bitset<128> support;
        for (int t=0;t<2;++t) for (int i=0;i<16;++i)
            if ((s[t]>>i)&1u) support.set(word[t][i]);
        int a=names(s,1)==1?mass(s):0;
        int b=names(s,2)==1?mass(s):0;
        return {a,b,(count(s[0])==1)+(count(s[1])==1),
                support.count()==1?mass(s):0,a!=b?mass(s):0,0,
                a?(s[0]|(std::uint32_t(s[1])<<16)):0,
                b?(s[0]|(std::uint32_t(s[2])<<16)):0};
    }
    Cell side(Cell s, int j, bool high) const {
        for (int i=0;i<3;++i) s[i]&=high?yes[j][i]:~yes[j][i];
        return s;
    }
    std::vector<Outcome> trees(Cell s, int budget, int root=-1) const {
        std::vector<Outcome> list;
        if (root==-1) list.push_back(stop(s));
        if (budget>0) for (int j=0;j<7;++j) {
            if (root>=0 && j!=root) continue;
            auto l=side(s,j,false), r=side(s,j,true);
            if (mass(l)==0 || mass(r)==0) continue;
            auto x=trees(l,budget-1), y=trees(r,budget-1);
            for (auto a:x) for (auto b:y) list.push_back(a.pair(b,mass(s)));
        }
        return list;
    }
    // First measurement has been bought. Independently optimize third
    // measurements for a common or a disclosed second choice.
    std::array<int,2> second(Cell s) const {
        bool different=false;
        int a=0,b=0,c=0;
        for (int j=-1;j<7;++j) {
            if (j>=0) for (bool high:{false,true}) {
                auto part=side(s,j,high);
                different|=names(part,1)!=names(part,2);
            }
            int v=0,w=0;
            auto options=j<0?std::vector<Outcome>{stop(s)}:trees(s,2,j);
            for (auto o:options) { v=std::max(v,o.a); w=std::max(w,o.b); }
            a=std::max(a,v);
            b=std::max(b,w);
            c=std::max(c,v+w);
        }
        return {c,different?a+b:c};
    }
    void run() const {
        Cell all{65535,65535,65535};
        std::array<Record,6> best{};
        Coverage left,right;
        std::array<std::array<Record,2>,7> q{};
        std::array<unsigned,33*33*9> distribution{};
        int one=0,two=0,features=0;
        unsigned total=0;
        for (int j=-1;j<7;++j) {
            auto choices=j<0?std::vector<Outcome>{stop(all)}:trees(all,3,j);
            for (auto t:choices) {
                ++total;
                left.add(t.a,t.pa); right.add(t.b,t.pb);
                best[0].add(t.a,t.cost);
                best[1].add(t.b,t.cost);
                best[2].add(t.a+t.b,2*t.cost);
                best[3].add(t.assisted,t.cost);
                best[4].add(t.joint,t.cost);
                best[5].add(t.reveal,t.cost);
                ++distribution.at((t.a*33+t.b)*9+t.reveal);
                if (j>=0) { q[j][0].add(t.a,t.cost); q[j][1].add(t.b,t.cost); }
            }
            if (j>=0) {
                auto low=second(side(all,j,false)), high=second(side(all,j,true));
                one=std::max(one,q[j][0].best+q[j][1].best);
                two=std::max(two,low[0]+high[0]);
                features=std::max(features,low[1]+high[1]);
            }
        }
        std::cout << total << ' ' << one << ' ' << two << ' ' << features;
        for (auto r:best) r.print();
        for (auto row:q) for (auto r:row) r.print();
        left.print(best[0].best); right.print(best[1].best);
        for (unsigned i=0;i<distribution.size();++i)
            if (distribution[i]) std::cout << ' ' <<i<< ' ' <<distribution[i];
        std::cout << '\n';
    }
};

int main() {
    std::array<unsigned,21> masks{};
    while (std::cin>>masks[0]) {
        for (int i=1;i<21;++i) require(bool(std::cin>>masks[i]));
        Instrument(masks).run();
    }
    return 0;
}
