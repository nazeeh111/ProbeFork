// k=3, m=6, budget 4, finite search up to a specified row count.
// c++ -std=c++17 -O3 -Wall -Wextra -pedantic six.cpp -o six
// ./six 18 > six.tsv
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <vector>

using U = std::uint32_t;
using W = std::uint64_t;
using Trade = std::pair<U,U>;
using R = std::array<int,6>;
using Signature = std::array<signed char,75>;
using Runs = std::vector<Trade>;
using Group = std::vector<std::array<U,32>>;

static int pop(U x) { return __builtin_popcount(x); }
static int count(W x) { return __builtin_popcountll(x); }
static int high(const R &r) { return *std::max_element(r.begin(),r.end()); }
static void require(bool v) {
    if (!v) {
        std::cerr << "check failed\n";
        std::exit(1);
    }
}

// Slice the signed change along the fifth old test. Each half cancels
// on singletons. The two signed vectors of pair moments must be opposite.
static std::set<Trade> possible(int limit) {
    std::map<std::array<int,5>, std::vector<U>> by_singles;
    std::map<R, Runs> by_pairs;
    for (U p=0; p<65536; ++p) {
        auto &bucket = by_singles[{pop(p),pop(p&0xaaaa),pop(p&0xcccc),pop(p&0xf0f0),pop(p&0xff00)}];
        bucket.push_back(p);
        for (U q : bucket) {
            if (q&p) continue;
            R coeff{};
            int pos=0;
            for (U mask : {0x8888U,0xa0a0U,0xaa00U,0xc0c0U,0xcc00U,0xf000U})
                coeff[pos++]=pop(p&mask)-pop(q&mask);
            by_pairs[coeff].emplace_back(p,q);
            if (p==q) continue;
            for (int &v : coeff) v=-v;
            by_pairs[coeff].emplace_back(q,p);
        }
    }
    std::set<Trade> trades;
    for (const auto &group : by_pairs)
        for (auto [x,y] : group.second)
            for (auto [z,t] : group.second) {
                U p=x|(t<<16), q=y|(z<<16);
                if (p<q && pop(p|q)+2<=limit)
                    trades.emplace(p,q);
            }
    return trades;
}

static std::set<Trade> orbit(Trade t,Group &stabilizer) {
    std::set<Trade> result;
    std::array<int,5> perm{0,1,2,3,4};
    do {
        U image[32]{};
        for (U x=0; x<32; ++x)
            for (int i=0; i<5; ++i)
                image[x] |= ((x>>perm[i])&1)<<i;
        for (U flip=0; flip<32; ++flip) {
            auto act = [&](U s) {
                U r=0;
                while (s) {
                    r |= U(1) << (image[__builtin_ctz(s)]^flip);
                    s &= s-1;
                }
                return r;
            };
            U p=act(t.first), q=act(t.second);
            Trade transformed{std::min(p,q),std::max(p,q)};
            result.insert(transformed);
            if (transformed==t) {
                stabilizer.emplace_back();
                for (U x=0; x<32; ++x)
                    stabilizer.back()[x]=U(1)<<(image[x]^flip);
            }
        }
    } while (std::next_permutation(perm.begin(),perm.end()));
    require(result.size()*stabilizer.size()==3840);
    return result;
}

// Count old-coordinate images of s, but return zero unless it is minimal.
static W orbit_weight(U s,const Group &stabilizer) {
    W fixed=0;
    for (const auto &perm:stabilizer) {
        U r=0;
        for (U t=s; t; t&=t-1)
            r |= perm[__builtin_ctz(t)];
        if (r<s) return 0;
        fixed+=r==s;
    }
    require(fixed && stabilizer.size()%fixed==0);
    return stabilizer.size()/fixed;
}

struct Profiles {
    struct Entry { U cell; unsigned lo,hi; };
    std::vector<Entry> entries;
    Profiles(U p,U q) {
        unsigned offset=0;
        for (U mask=0; mask<32; ++mask) {
            if (pop(mask)<3 || pop(mask)>4) continue;
            for (U out=0; out<32; ++out) {
                if (out&~mask) continue;
                U cell=0;
                for (U w=0; w<32; ++w)
                    if ((w&mask)==out) cell|=U(1)<<w;
                int a=pop(p&cell), b=pop(q&cell);
                if (a!=b) entries.push_back({cell,offset+a,offset+b});
            }
            offset+=5;
        }
        require(offset==75);
    }

    Signature operator()(U s) const {
        Signature h{};
        for (const Entry &e : entries) {
            int a=pop(e.cell&s);
            ++h[e.lo+a];
            --h[e.hi+a];
        }
        return h;
    }
};

// Drop one coordinate from a four-bit truth table. Precompute optimal
// two-query values for such tables. Extend by Bellman recursion to 6 bits.
static unsigned char crop[4][2][65536], two[65536];
static std::vector<std::array<W,16>> four;

static void prepare() {
    int one[256]{};
    for (U s=0; s<256; ++s)
        for (U col : {0xaaU,0xccU,0xf0U})
            one[s]=std::max(one[s],int(pop(s&col)==1)+int(pop(s&~col)==1));
    for (U s=0; s<65536; ++s) {
        for (int i=0; i<4; ++i) {
            for (int x=0; x<16; ++x) {
                if (!(s & (U(1)<<x))) continue;
                int after=(x&((1<<i)-1))|((x>>(i+1))<<i);
                crop[i][(x>>i)&1][s] |= 1<<after;
            }
            int v=one[crop[i][0][s]]+one[crop[i][1][s]];
            if (v>two[s]) two[s]=static_cast<unsigned char>(v);
        }
    }
    for (int mask=0; mask<64; ++mask) {
        if (pop(mask)!=4) continue;
        std::array<W,16> cells{};
        int pos=0;
        for (int o=0; o<64; ++o) {
            if (o&~mask) continue;
            for (int w=0; w<64; ++w)
                if ((w&mask)==o) cells[pos]|=W(1)<<w;
            ++pos;
        }
        four.push_back(cells);
    }
}

static U restrict5(U s, int i, int b) {
    if (i==4) return (s>>(b*16))&65535;
    return crop[i][b][s&65535] | (U(crop[i][b][s>>16])<<8);
}
static int three(U s) {
    int best=0;
    for (int i=0; i<5; ++i)
        best=std::max(best,two[restrict5(s,i,0)]+two[restrict5(s,i,1)]);
    return best;
}
static R roots(W s) {
    U lo=U(s), hi=U(s>>32);
    R v{};
    for (int i=0; i<5; ++i)
        for (int b=0; b<2; ++b)
            v[i]+=three(restrict5(lo,i,b)|(restrict5(hi,i,b)<<16));
    v[5]=three(lo)+three(hi);
    return v;
}
static int fixed(W s) {
    int best=0;
    for (const auto &cells: four) {
        int v=0;
        for (W c:cells) v+=count(c&s)==1;
        best=std::max(best,v);
    }
    return best;
}

struct Outcome {
    W pairs=0, unequal=0, discrepancy=0, disjoint=0, both=0, all=0;
    int top_gap=0, top_penalty=0, top_joint=0, top_benefit=0;
    void add(W a, W b, W weight) {
        pairs+=weight;
        if (U(a>>32)==U(b)) return; // global flip of new test
        R x=roots(a),y=roots(b);
        if (high(y)>high(x)) {
            std::swap(x,y);
            std::swap(a,b);
        }
        int gap=high(x)-high(y), best=0;
        for (int i=0; i<6; ++i) best=std::max(best,x[i]+y[i]);
        int penalty=high(x)+high(y)-best;
        if (!gap && !penalty) return;
        int f=fixed(a);
        require(f==fixed(b) && f<=high(y));
        auto save=[&](const char *name) {
            std::cout << name << '\t' << count(a) << '\t' << a << '\t' << b << '\t';
            for (int v:x) std::cout << v << ',';
            std::cout << '\t';
            for (int v:y) std::cout << v << ',';
            std::cout << '\t' << f << '\t' << gap << '\t' << penalty << '\n';
        };
        if (gap) {
            unequal+=weight;
            if (gap>top_gap) {top_gap=gap;save("gap");}
            if (f==high(y)) {
                discrepancy+=weight;
                if (gap>top_benefit) {top_benefit=gap;save("benefit");}
            }
        }
        if (penalty) {
            disjoint+=weight;
            if (penalty>top_penalty) {top_penalty=penalty;save("disjoint");}
            if (gap) {
                both+=weight;
                if (penalty>top_joint) {top_joint=penalty;save("gap_disjoint");}
                if (f==high(y)) {
                    if (!all) save("benefit_disjoint");
                    all+=weight;
                }
            }
        }
    }
};

static Outcome tally[65];

// Every common old word containing both new labels appears in L and H.
// Enumerate L,H only when |L|<=|H|, retaining both orders on ties.
// Signature equality is the only remaining constraint on the projections.
static void search(U p,U q,int limit,W weight,const Group &stabilizer) {
    int cap=limit-pop(p|q);
    Profiles sig(p,q);
    std::map<Signature,std::vector<std::pair<U,W>>> small;
    auto visit=[&](U h,int n,bool building) {
        if (building) {
            W factor=orbit_weight(h,stabilizer);
            if (factor) small[sig(h)].emplace_back(h,factor);
            return;
        }
        auto it=small.find(sig(h));
        if (it==small.end()) return;
        for (auto [l,factor]:it->second) {
            if (!(h&l) || pop(l)>n || pop(l)+n>cap) continue;
            W a=(p|l)|(W(q|h)<<32);
            W b=(q|l)|(W(p|h)<<32);
            tally[count(a)].add(a,b,weight*factor*(pop(l)==n?1:2));
        }
    };
    auto next=[&](auto &self,U free,U s,int n,int target,bool building) -> void {
        if (n==target) {
            visit(s,n,building);
            return;
        }
        while (pop(free)>=target-n) {
            U bit=free&-free;
            free^=bit;
            self(self,free,s|bit,n+1,target,building);
        }
    };
    for (int n=1; n<=cap/2; ++n)
        next(next,~(p|q),0,0,n,true);
    for (int n=1; n<cap; ++n)
        next(next,~(p|q),0,0,n,false);
}

int main(int argc,char **argv) {
    int limit=(argc>1)?std::atoi(argv[1]):14;
    require(limit>=10 && limit<=20);
    prepare();
    auto pending=possible(limit);
    W numbers[33]{}, reps[33]{};
    std::cout << "target\trows\tA\tB\troots_A\troots_B\tfixed\tgap\tpenalty\n";
    while (!pending.empty()) {
        auto t=*pending.begin();
        Group stabilizer;
        auto family=orbit(t,stabilizer);
        int v=pop(t.first|t.second);
        numbers[v]+=family.size();
        ++reps[v];
        for (auto x:family) require(pending.erase(x)==1);
        search(t.first,t.second,limit,2*family.size(),stabilizer);
        std::cout.flush();
    }
    std::cout << "changed\tunordered_trades\torbits\n";
    for (int v=0; v<=32; ++v)
        if (numbers[v]) std::cout << v << '\t' << numbers[v] << '\t' << reps[v] << '\n';
    std::cout << "rows\tmatched\tgap\tbenefit\tdisjoint\tgap_disjoint\tbenefit_disjoint\n";
    for (int n=10; n<=limit; ++n) {
        const auto &t=tally[n];
        std::cout << n << '\t' << t.pairs << '\t' << t.unequal << '\t' << t.discrepancy
                  << '\t' << t.disjoint << '\t' << t.both << '\t' << t.all << '\n';
    }
}
