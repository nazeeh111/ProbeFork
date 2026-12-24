// Independent sparse tally. Meet signed 3-cube halves by first moments,
// generate orbits by coordinate flips, adjacent transpositions and sign reversal.
// Compare whole profiles on all common layers. Optimize excess losses after
// initialization with the zero- and one-auxiliary-bit instances.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <utility>
#include <vector>
using U=std::uint32_t;
using Trade=std::pair<U,U>;
using Pair=std::array<int,2>;
int pop(U x){return __builtin_popcount(x);}
U low(U x){return x&-x;}
int index_of(U x){return __builtin_ctz(x);}
int leaf_loss(int n){return n==1 ? 0 : n;}

std::set<Trade> trades(){
    std::map<std::array<int,3>,std::vector<Trade>> halves;
    for(U code=0;code<6561;++code) {
        U p=0,q=0,c=code;
        std::array<int,3> moments{};
        for (int x=0;x<8;++x,c/=3) {
            int sign=int(c%3)-1;
            if (sign==1) p|=1u<<x;
            if (sign==-1) q|=1u<<x;
            for (int j=0;j<3;++j) if ((x>>j)&1) moments[j]+=sign;
        }
        if (pop(p)==pop(q)) halves[moments].push_back({p,q});
    }
    std::set<Trade> out;
    for (const auto& e:halves) {
        auto neg=e.first;
        for(int& x:neg) x=-x;
        for (const auto& a:e.second) for (const auto& b:halves.at(neg)) {
            U p=a.first+256*b.first, q=a.second+256*b.second;
            if(p || q) out.insert({p,q});
        }
    }
    return out;
}
U permute(U bits,int move) {
    U y=0;
    for(U v=bits;v;v-=low(v)) {
        U x=index_of(v);
        if (move<4) x^=1u<<move;
        else {
            U i=1u<<(move-4);
            if (((x^(x>>1))&i)!=0) x^=3*i;
        }
        y|=1u<<x;
    }
    return y;
}
int strip(std::set<Trade>& all,Trade rep) {
    if (all.erase(rep)!=1) std::abort();
    std::vector<Trade> todo{rep};
    for(unsigned i=0;i<todo.size();++i) {
        auto [a,b]=todo[i];
        for(int move=0;move<8;++move) {
            Trade next=(move==7 ? Trade{b,a}:Trade{permute(a,move),permute(b,move)});
            if (all.erase(next)) todo.push_back(next);
        }
    }
    return int(todo.size());
}

struct Block{U cell; int a,b;};
struct Filter{
    std::vector<std::vector<Block>> masks;
    Filter(U a,U b) {
        for(U m=0;m<31;++m) {
            std::vector<Block> test;
            for(U x=m;;x=(x-1)&m) {
                U c=0;
                for(U y=0;y<32;++y) if ((y&m)==x) c|=1u<<y;
                int av=pop(a&c), bv=pop(b&c);
                if (av!=bv) test.push_back({c,av,bv});
                if (!x) break;
            }
            if (!test.empty()) {
                assert(pop(m)==3 || pop(m)==4);
                masks.push_back(test);
            }
        }
    }
    bool matches(U common) const {
        for (const auto& test:masks) {
            int hist[5]{};
            for (auto [c,a,b]:test) {
                int add=pop(common&c);
                ++hist[a+add];
                --hist[b+add];
            }
            for (int k:hist) if (k) return false;
        }
        return true;
    }
};

struct Node{
    int d;
    U mask;
    std::array<Pair,5> child{};
    Pair rows{},seed_loss{};
    int one_loss=0;
    std::array<int,5> penalty{};
};
struct Graph{
    std::array<Node,243> nodes{};
    int start[6]{};
    Graph() {
        int ix[32][32]{};
        int n=0;
        for(int d=0;d<=5;++d) {
            start[d]=n;
            for(U free=0;free<=31;++free) if(pop(free)==d) {
                U assigned=31-free;
                for (U word=assigned;;word=(word-1)&assigned) {
                    ix[free][word]=n;
                    Node& a=nodes[n++];
                    a.d=d;
                    a.mask=0;
                    for(U w=0;w<32;++w) if ((w&assigned)==word) a.mask|=1u<<w;
                    int j=0;
                    for(U t=free;t;t-=low(t)) {
                        U v=low(t);
                        a.child[j++]={ix[free-v][word],ix[free-v][word+v]};
                    }
                    if (!word) break;
                }
            }
        }
        assert(n==243);
    }
    void prepare(U a,U b) {
        for(auto& u:nodes) {
            u.rows={pop(u.mask&a),pop(u.mask&b)};
            int total=u.rows[0]+u.rows[1];
            if (u.d>=2) {
                for (int t: {0,1}) {
                    int best=leaf_loss(u.rows[t]);
                    if (u.d>=3) for (int i=0;i<u.d;++i) {
                        auto [l,r]=u.child[i];
                        best=std::min(best,nodes[l].seed_loss[t]+nodes[r].seed_loss[t]);
                    }
                    u.seed_loss[t]=best;
                }
            }
            if (u.d==0) {
                // With no seed test left and r>=2, a surviving parity class
                // has no singleton and loses exactly 2^(r-1) rows.
                assert(total<=1);
                u.one_loss=total;
            } else if (u.d==1) {
                u.one_loss=leaf_loss(total);
            } else {
                int best=u.seed_loss[0]+u.seed_loss[1];
                for (int i=0;i<u.d;++i) {
                    auto [l,r]=u.child[i];
                    best=std::min(best,nodes[l].one_loss+nodes[r].one_loss);
                }
                u.one_loss=best;
            }
            for (int i=0;i<u.d;++i) {
                auto [l,r]=u.child[i];
                int k=nodes[l].one_loss+nodes[r].one_loss-u.one_loss;
                assert(k>=0);
                u.penalty[i]=k;
            }
        }
    }
    void tally(U common, int weight, std::array<long long,8>& unequal) const {
        Pair base[243]{};
        Pair excess[243]{};
        for (int i=start[1];i<243;++i) {
            auto& u=nodes[i];
            int h=pop(u.mask&common);
            if (u.d>=2) {
                for (int t:{0,1}) {
                    int loss=leaf_loss(u.rows[t]+h);
                    if(u.d>2) for (int j=0;j<u.d;++j) {
                        auto [l,r]=u.child[j];
                        loss=std::min(loss,base[l][t]+base[r][t]);
                    }
                    base[i][t]=loss;
                }
            }
            for (int t:{0,1}) {
                int loss=leaf_loss(u.rows[0]+u.rows[1]+h);
                if(u.d>=2) {
                    loss=base[i][t]+u.seed_loss[1-t];
                    for (int j=0;j<u.d;++j) {
                        auto [l,r]=u.child[j];
                        int trial=excess[l][t]+excess[r][t]+u.penalty[j]+u.one_loss;
                        loss=std::min(loss,trial);
                    }
                }
                excess[i][t]=loss-u.one_loss;
                assert(excess[i][t]>=0 && excess[i][t]<=2*h);
            }
        }
        if(base[242][0]!=base[242][1]) unequal[0]+=weight;
        if(excess[242][0]!=excess[242][1]) unequal[1]+=weight;
        for (int r=2;r<=7;++r) {
            for(int i=start[1];i<243;++i) {
                const auto& u=nodes[i];
                for(int t:{0,1}) {
                    int best=excess[i][t];
                    for(int j=0;j<u.d && best;++j) {
                        int penalty=u.penalty[j]<<(r-1);
                        if (penalty>=best) continue;
                        auto [p,q]=u.child[j];
                        best=std::min(best,excess[p][t]+excess[q][t]+penalty);
                    }
                    excess[i][t]=best;
                }
            }
            if(excess[242][0]!=excess[242][1]) unequal[r]+=weight;
        }
    }
};
struct Tally {long long pairs=0; std::array<long long,8> diff{};};
int main() {
    Graph g;
    auto all=trades();
    std::cout<<"signed changes "<<all.size()<<std::endl;
    assert(all.size()==2*6849);
    int orbits=0;
    Tally totals[17]{};
    while(!all.empty()) {
        auto rep=*all.begin();
        auto [p,q]=rep;
        int size=strip(all,rep);
        ++orbits;
        U a=p+65536*q,b=q+65536*p;
        int v=pop(a);
        g.prepare(a,b);
        Filter filter(a,b);
        U avail=65535-(p|q);
        auto& tally=totals[v];
        for(U x=avail; x; x=(x-1)&avail) for(U y=x; y; y=(y-1)&avail) {
            if (!(x&y)) continue;
            U c=x+65536*y;
            if (!filter.matches(c)) continue;
            int weight=size*(x==y ? 1:2);
            tally.pairs+=weight;
            g.tally(c,weight,tally.diff);
        }
    }
    std::cout<<"orbits "<<orbits<<std::endl;
    assert(orbits==71);
    long long total=0;
    for (int i=0;i<=16;++i) if (totals[i].pairs) {
        total+=totals[i].pairs;
        std::cout<<"changed "<<i<<" pairs "<<totals[i].pairs<<" unequal";
        for(auto k:totals[i].diff) std::cout<<" "<<k;
        std::cout<<std::endl;
    }
    std::cout<<"ordered total "<<total<<std::endl;
    assert(total==19590876);
}
