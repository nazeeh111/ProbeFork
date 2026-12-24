// All matched five-test seeds from the finite enumeration, with sparse auxiliary tests.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

using U = std::uint32_t;
using Count = std::uint64_t;
using Trade = std::pair<U, U>;
using Hist = std::array<signed char, 50>;
using Cells = std::vector<std::vector<U>>;

static void require(bool valid) {
    if (!valid) {
        std::cerr << "check failed\n";
        std::exit(1);
    }
}

static int pop(U x) { return __builtin_popcount(x); }


// A mask represents a set of words. The four old tests read low bits of
// the word. The new test reads bit 4. Each of 32 words is used at most once.
static Cells partitions(int width, int lo, int hi) {
    Cells result;
    const U limit = U(1) << width;
    for (U tests = 0; tests < limit; ++tests) {
        if (pop(tests) < lo || pop(tests) > hi) continue;
        result.emplace_back();
        for (U answer = 0; answer < limit; ++answer) {
            if (answer & ~tests) continue;
            U cell = 0;
            for (U x = 0; x < limit; ++x)
                if ((x & tests) == answer) cell |= U(1) << x;
            result.back().push_back(cell);
        }
    }
    return result;
}

static const Cells old_subsets = partitions(4, 2, 3);


// All disjoint nonempty old-word sets P,Q with identical cardinality
// and one-counts in each old coordinate. Store the smaller mask first.
static std::set<Trade> trades() {
    std::map<std::array<int, 5>, std::vector<U>> groups;
    std::set<Trade> result;
    for (U x = 1; x < 65536; ++x) {
        auto &bucket = groups[{pop(x), pop(x & 0xaaaa), pop(x & 0xcccc),
                              pop(x & 0xf0f0), pop(x & 0xff00)}];
        for (U y : bucket)
            if (!(x & y)) result.emplace(y, x);
        bucket.push_back(x);
    }
    return result;
}

// Simultaneously permute and complement old tests, then forget arm order.
static std::set<Trade> orbit(Trade t) {
    std::set<Trade> result;
    std::array<int, 4> perm{0, 1, 2, 3};
    do {
        std::array<U, 16> image{};
        for (U x = 0; x < 16; ++x)
            for (int j = 0; j < 4; ++j)
                image[x] |= ((x >> perm[j]) & 1) << j;
        for (U flip = 0; flip < 16; ++flip) {
            auto act = [&](U s) {
                U r = 0;
                for (U x = 0; x < 16; ++x)
                    if (s & (U(1) << x)) r |= U(1) << (image[x] ^ flip);
                return r;
            };
            U p = act(t.first), q = act(t.second);
            result.emplace(std::min(p, q), std::max(p, q));
        }
    } while (std::next_permutation(perm.begin(), perm.end()));
    return result;
}

// For each old subset of size 2 or 3, record cell-size histogram(P + s)
// minus histogram(Q + s), including zeros. Equality of this vector for
// s=L and s=H is exactly equality of all outstanding full subset profiles.
static Hist signature(U p, U q, U s) {
    Hist delta{};
    int base = 0;
    for (const auto &part : old_subsets) {
        for (U cell : part) {
            ++delta[base + pop((p | s) & cell)];
            --delta[base + pop((q | s) & cell)];
        }
        base += 5;
    }
    return delta;
}

// State is a base-three partial assignment on the five seed bits.
// Unread tests have trit zero, answers 0 and 1 have trits 1 and 2.
struct Prefix {U cell; int d=0; std::array<int,5> step{};};
constexpr int states=243, limit=7;
static Prefix prefix[states];
static void init() {
    U test[5]={0xaaaaaaaa,0xcccccccc,0xf0f0f0f0,0xff00ff00,0xffff0000};
    for(int i=0;i<states;++i) {
        auto &p=prefix[i];
        p.cell=~U(0);
        for(int x=0,w=1;x<5;++x,w*=3) {
            int trit=(i/w)%3;
            if(trit==0) p.step[p.d++]=w;
            else p.cell&=(trit==1?~test[x]:test[x]);
        }
    }
}
struct Values {int v[2][limit+1][states]{};};
static Values pure,real;
static void score(U a,U b,U c,int cap,bool bare) {
    auto &result=bare?pure:real;
    for(int i=states-1;i>=0;--i) {
        const auto &p=prefix[i];
        int common=pop(c&p.cell),pa=pop(a&p.cell),pb=pop(b&p.cell);
        for(int r=std::max(0,2-p.d);r<=cap;++r) {
            int residual=r?((pa+pb)<<(r-1)):0;
            for(int side=0;side<2;++side) {
                int n=common+(r?residual:(side?pb:pa));
                int value=n==1;
                if (n>1&&p.d+r>2) {
                    if(r) value=result.v[side][r-1][i]+pure.v[side^1][r-1][i];
                    for(int j=0;j<p.d;++j) {
                        int t=p.step[j];
                        value=std::max(value,result.v[side][r][i+t]+result.v[side][r][i+2*t]);
                    }
                }
                result.v[side][r][i]=value;
                if (bare&&r>=2&&p.d+r>=3)
                    require(value==2*result.v[side][r-1][i]);
            }
        }
    }
}
struct Summary {
    Count pairs=0, diff[limit+1]{};
};
static Summary tally[17];
static void enumerate(Trade t, Count weight) {
    auto [p,q]=t;
    int v=pop(p|q);
    U a=p|(q<<16), b=q|(p<<16), free=65535^(p|q);
    score(a,b,0,limit,true);
    auto &res=tally[v];
    std::map<Hist,std::vector<U>> by;
    for(U s=free;s;s=(s-1)&free) {
        auto &bucket=by[signature(p,q,s)];
        res.pairs+=weight;  // s=s, equivalent by a flip of the final test
        for(U h:bucket) {
            if(!(h&s))continue;
            U c=s|(h<<16);
            res.pairs+=2*weight;
            // Minimum volume loses every gap once r >= 2 (scaling.md).
            // The independent audit still checks all volumes through 7.
            int cap=v==4?2:limit;
            score(a,b,c,cap,false);
            for(int r=0;r<=cap;++r) {
                int x=real.v[0][r][0],y=real.v[1][r][0];
                if(x==y)continue;
                if(!res.diff[r])std::cout<<"example "<<v<<" "<<r<<" "<<(a|c)<<" "<<(b|c)<<" "<<x<<" "<<y<<std::endl;
                res.diff[r]+=2*weight;
            }
        }
        bucket.push_back(s);
    }
}
int main() {
    init();
    auto pending=trades();
    while(!pending.empty()) {
        auto first=*pending.begin();
        auto family=orbit(first);
        for(auto t:family)require(pending.erase(t)==1);
        enumerate(first,2*family.size());
    }
    for(int v=0;v<=16;++v)if(tally[v].pairs) {
        std::cout<<"changed "<<v<<" pairs "<<tally[v].pairs<<" unequal";
        for(int r=0;r<=(v==4?2:limit);++r)std::cout<<" "<<tally[v].diff[r];
        std::cout<<std::endl;
    }
}
