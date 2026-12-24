// Complete ternary partial-assignment lattice. Each trit is 0, 1 or unmeasured (2).
// No use of the project oracle, sparse compression, or the pure-lift identity.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using Pair=std::array<std::vector<unsigned>,2>;
using Scores=std::array<int,2>;
struct Result { Scores adaptive, fixed; };
using Cell=std::array<std::uint16_t,2>;
int count(unsigned x) {return __builtin_popcount(x);}
int parity(unsigned x) {return count(x)&1;}
unsigned low(unsigned x) {return x & -x;}

Result direct(const Pair& words,int m,unsigned altered,bool strict=true) {
    int q=m-2, n=int(words[0].size());
    assert(n==int(words[1].size()) && n<65536);
    unsigned full=(1u<<m)-1;
    std::vector<unsigned> code(full+1);
    for(unsigned x=1; x<=full; ++x) {
        unsigned s=low(x);
        if (s==x) code[x]=(x==1 ? 1 : 3*code[x/2]);
        else code[x]=code[s]+code[x-s];
    }
    std::vector<Cell> cells(2*code[full]+1);
    for (int t: {0,1}) for(unsigned x: words[t]) {
        assert(x<=full);
        ++cells[code[x]][t];
        assert(cells[code[x]][t]==1);
    }
    bool split=false;
    std::vector<int> diff(n+1);
    Result result{};
    for (int mask=int(full)-1; mask>=0; --mask) {
        int length=count(mask);
        unsigned missing=full-mask;
        unsigned offset=2*code[missing];
        unsigned bit=code[low(missing)];
        Scores fixed{};
        std::fill(diff.begin(),diff.end(),0);
        for (unsigned s=mask;;s=(s-1)&mask) {
            unsigned u=offset+code[s];
            auto& val=cells[u];
            for(int t: {0,1}) {
                val[t]=cells[u-bit][t]+cells[u-2*bit][t];
                fixed[t]+=val[t]==1;
            }
            ++diff[val[0]];
            --diff[val[1]];
            if (length<q || missing==altered) assert(val[0]==val[1]);
            if (missing==altered && val[0]>1) split=true;
            if (!s) break;
        }
        for (int z: diff) assert(!z);
        if (length==q) for (int t: {0,1}) result.fixed[t]=std::max(result.fixed[t],fixed[t]);
    }
    assert(split==strict);
    for (int mask=int(full)-1; mask>=0; --mask) {
        int length=count(mask);
        if (length>q) continue;
        unsigned missing=full-mask;
        unsigned offset=2*code[missing];
        for (unsigned s=mask;;s=(s-1)&mask) {
            unsigned u=offset+code[s];
            auto& val=cells[u];
            if (length==q) {
                for (int t: {0,1}) val[t]=val[t]==1;
            } else {
                Cell best{};
                for (unsigned z=missing; z; z-=low(z)) {
                    unsigned bit=code[low(z)];
                    for (int t: {0,1}) {
                       int y=cells[u-bit][t]+cells[u-2*bit][t];
                       if (y>best[t]) best[t]=y;
                    }
                }
                val=best;
            }
            if (!s) break;
        }
    }
    assert(result.fixed[0]==result.fixed[1]);
    for (int t: {0,1}) result.adaptive[t]=cells.back()[t];
    return result;
}

Pair regular(int d) {
    Pair pair;
    for (unsigned x=0;x<(1u<<d);++x) pair[parity(x)].push_back(x);
    return pair;
}
void add(Pair& v, unsigned x) {
    for (auto& side: v) side.push_back(x);
}
int check_clique(int d) {
    // I first. Use a terminal segment of I for the balancing rows.
    unsigned r=0;
    while ((r+1)*(r+2)<=2u*d) ++r;
    unsigned s=d-r, b=s-r*(r-1)/2;
    assert(s>=3 && b<=r);
    Pair v=regular(d);
    unsigned u=1u<<d, j=1u<<r;
    for (unsigned c: {1u,2u,3u}) {
        add(v,c*u);
        add(v,c*u+7*j);
    }
    for (unsigned h=j;h<u;h*=2) add(v,3*u+h);
    for (unsigned h=1;h<j;h*=2) {
        if ((h<<b)>=j) add(v,3*u+j+h);
        for (unsigned z=1;z<h;z*=2) add(v,3*u+h+z);
    }
    int n=int(v[0].size());
    assert(n==int(u/2+2*s+6));
    Result ans=direct(v,d+2,j);
    assert(ans.adaptive[0]==n-6 && ans.adaptive[1]==n-5);
    std::cout<<"value k="<<d-1<<" N="<<n<<" losses=6,5 fixed loss="<<n-ans.fixed[0]<<std::endl;
    return n;
}

void check_benefit(int d) {
    unsigned u=1u<<d;
    Pair common=regular(d);
    for (unsigned c: {1u,2u}) {
        add(common,c*u);
        add(common,c*u+13);
    }
    for (unsigned h=1;h<u;h*=2) add(common,3*u+(2|h));
    add(common,3*u+31);
    std::vector<unsigned> pool;
    for(unsigned z=4;z<u;z+=4) if (!parity(z) && z!=12) pool.push_back(z);
    std::vector<int> take(pool.size());
    std::fill(take.end()-(d-3),take.end(),1);
    int tested=0, n=int(u/2+2*d+2);
    do {
        Pair v=common;
        for (unsigned j=0;j<take.size();++j) if (take[j]) add(v,3*u+1+pool[j]);
        assert(int(v[0].size())==n);
        Result ans=direct(v,d+2,8);
        assert(ans.adaptive[0]==n-5 && ans.adaptive[1]==n-6 && ans.fixed[1]==n-6);
        ++tested;
    } while (d<=7 && std::next_permutation(take.begin(),take.end()));
    std::cout<<"benefit k="<<d-1<<" N="<<n<<" losses=5,6 fixed loss=6 Z sets="<<tested<<std::endl;
}

void check_star(int d) {
    unsigned u=1u<<d;
    Pair v=regular(d);
    for (unsigned c: {1u,2u}) {
        add(v,c*u);
        add(v,c*u+7);
    }
    for (unsigned h=1;h<u;h*=2) add(v,3*u+h);
    add(v,3*u+10);
    for (int start=0;start<d-1;++start) {
        unsigned x=1;
        for (int j=0;j<3;++j) x|=2u<<((start+j)%(d-1));
        add(v,3*u+x);
    }
    int n=int(u/2+2*d+4);
    assert(int(v[0].size())==n);
    Result ans=direct(v,d+2,8);
    assert(ans.adaptive[0]==n-5 && ans.adaptive[1]==n-6 && ans.fixed[1]==n-6);
    std::cout<<"earlier k="<<d-1<<" N="<<n<<" losses=5,6 fixed loss=6"<<std::endl;
}

using Seed=std::array<unsigned,2>;
Seed from_columns(int n,std::array<int,6> columns) {
    Seed result{};
    for(int i=0;i<n;++i) for(int t: {0,1}) {
        unsigned x=0;
        for(int j=0;j<5;++j) x|=((columns[j<4?j:4+t]>>i)&1)<<j;
        result[t]|=1u<<x;
    }
    return result;
}
Pair lift(Seed masks,int r,bool background) {
    Pair v;
    for(unsigned w=0;w<32;++w) {
        bool a=(masks[0]>>w)&1, b=(masks[1]>>w)&1;
        if (a==b) {
            if (a && background) add(v,w);
            continue;
        }
        for (unsigned z=0;z<(1u<<r);++z) v[int(b)^parity(z)].push_back(w+32*z);
    }
    return v;
}
void check_sparse(int id, Seed masks) {
    int width=count(masks[0]&~masks[1]);
    int h=count(masks[0]&masks[1]);
    for (int r=0;r<=7;++r) {
        Pair rows=lift(masks,r,true);
        auto out=direct(rows,5+r,16);
        int n=int(rows[0].size());
        assert(n==h+(width<<r));
        auto pure=direct(lift(masks,r,false),5+r,16,false);
        Scores values=out.adaptive;
        if (id==0 || id==1 || id==2) {
            if (r>=2) assert(values[0]==values[1]);
            if (id==0 && r==0) assert(values==Scores({7,6}));
            if (id==0 && r==1) assert(values==Scores({14,14}));
            if (id==1 && r==0) assert(values==Scores({5,4}));
            if (id==1 && r==1) assert(values==Scores({14,13}));
            if (id==2 && r==0) assert(values==Scores({2,1}));
            if (id==2 && r==1) assert(values==Scores({9,10}));
            if (id==2 && r==2) assert(values==Scores({26,26}));
        } else if (id==3) {
            if (r==0) assert(values==Scores({2,2}));
            else if (r==1) assert(values==Scores({11,11}));
            else assert(values==Scores({(6<<r)+4,(6<<r)+5}));
        } else {
            assert(values==Scores({(8<<r)-4,(8<<r)-5}));
        }
        std::cout<<"seed "<<id<<" r="<<r<<" N="<<n<<" counts="<<values[0]<<","<<values[1]
                 <<" pure="<<pure.adaptive[0]<<","<<pure.adaptive[1]<<std::endl;
    }
}
int main(int argc, char **argv) {
    check_sparse(0,from_columns(10,{346,57,981,666,195,780}));
    check_sparse(1,from_columns(16,{28426,46940,65200,634,7305,57478}));
    check_sparse(2,{4021742809u,4021939414u});
    check_sparse(3,{3664235964u,3644772069u});
    check_sparse(4,{3385041724u,3376194499u});
    int bound=argc>1 ? std::stoi(argv[1]) : 11;
    assert(bound>=4 && bound<=13);
    for(int k=4;k<=bound;++k) {
        if (k>=5) check_clique(k+1);
        check_benefit(k+1);
        check_star(k+1);
    }
}
