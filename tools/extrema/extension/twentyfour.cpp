// Exhaust the reduced 24-row boundary at order four. See fourth.md.
// C++17, no external library. Regular bits 0..4, flags 5 and 6.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

using U=std::uint32_t;
using W=std::uint64_t;
using Support=std::array<U,4>;
using Common=std::array<unsigned,8>;
static int pop(U x) {return __builtin_popcount(x);}
static int parity(U x) {return pop(x)&1;}
static void require(bool x) {if (!x) std::exit(2);}

static unsigned char drop[4][2][65536], two[65536];
static void prepare() {
    int one[256]{};
    for (U s=0; s<256; ++s)
        for (U c:{0xaaU,0xccU,0xf0U})
            one[s]=std::max(one[s],int(pop(s&c)==1)+int(pop(s&~c)==1));
    for (U s=0; s<65536; ++s)
        for (int j=0; j<4; ++j) {
            for (int x=0; x<16; ++x) {
                if ((s>>x)&1) {
                    int w=(x&((1<<j)-1))|((x>>(j+1))<<j);
                    drop[j][(x>>j)&1][s] |= 1<<w;
                }
            }
            int v=one[drop[j][0][s]]+one[drop[j][1][s]];
            if (v>two[s]) two[s]=v;
        }
}
static U cut5(U s,int i,int b) {
    if (i==4) return (s>>(16*b))&65535;
    return drop[i][b][s&65535]|(U(drop[i][b][s>>16])<<8);
}
static U cut6(W s,int i,int b) {
    if (i==5) return U(s>>(32*b));
    return cut5(U(s),i,b)|(cut5(U(s>>32),i,b)<<16);
}
static W cut7(const Support &s,int i,int b) {
    if (i==6) return W(s[b*2])|(W(s[b*2+1])<<32);
    if (i==5) return W(s[b])|(W(s[b+2])<<32);
    W v=0;
    for(int j=0;j<4;++j) v|=W(cut5(s[j],i,b))<<(16*j);
    return v;
}
static int three(U s) {
    int best=0;
    for(int j=0;j<5;++j)
        best=std::max(best,two[cut5(s,j,0)]+two[cut5(s,j,1)]);
    return best;
}
static int four(W s) {
    int best=0;
    for(int j=0;j<6;++j)
        best=std::max(best,three(cut6(s,j,0))+three(cut6(s,j,1)));
    return best;
}
static std::array<int,7> forced(const Support &s) {
    std::array<int,7> result{};
    for(int j=0;j<7;++j)
        result[j]=four(cut7(s,j,0))+four(cut7(s,j,1));
    return result;
}
static int high(const std::array<int,7> &v) {
    return *std::max_element(v.begin(),v.end());
}

struct Layout {
    int first,second;
    U direct=31;
    Support pure[2]{};
    struct Profile { U mask; signed char sign[128]{}; };
    std::vector<Profile> active;
    U make_word(U x, int c) const {
        U h=(first<0?0U:(x>>first)&1) | (second<0?0U:((x>>second)&1)<<1);
        return x|((h^c)<<5);
    }
    Layout(int i,int j):first(i),second(j) {
        if (i>=0) direct ^= 1U<<i;
        if (j>=0) direct &= ~(1U<<j);
        for(U x=0;x<32;++x) pure[parity(x)][make_word(x,0)>>5]|=1U<<x;
        for(U mask=0;mask<127;++mask) if (pop(mask)>=5) {
            Profile h{};
            h.mask=mask;
            for(U x=0;x<32;++x)
                h.sign[make_word(x,0)&mask]+=parity(x)?-1:1;
            bool valid=false;
            for(int n:h.sign) { require(n>=-1&&n<=1); valid|=n!=0; }
            if(valid) active.push_back(h);
        }
    }
    int changed(const Common &c) const {
        for(int i=0;i<8;++i) for(int j=i+1;j<8;++j) {
            U d=c[i]^c[j];
            if ((direct&d)&&pop(d)==1) return __builtin_ctz(d);
        }
        return -1;
    }
    // On each changing projection add one residual row at each site of
    // one sign. Compare histograms of the common multiplicities there.
    // Equal numbers of both signs determine the bin for multiplicity zero.
    bool matches(const Common &c) const {
        for(auto &h:active) {
            unsigned char counts[128]{};
            for(U x:c) ++counts[h.mask&x];
            int delta[9]{};
            for(U x:c) {
                U y=h.mask&x;
                delta[counts[y]]+=h.sign[y];
                counts[y]=0;
            }
            for(int i=1;i<9;++i) if(delta[i]) return false;
        }
        return true;
    }
};

static W candidates=0, matched=0, different=0, rootOnly=0;

static void check(const Layout &layout, const Common &c) {
    ++candidates;
    int bit=layout.changed(c);
    if (bit<0||!layout.matches(c)) return;
    ++matched;
    Support a=layout.pure[0],b=layout.pure[1];
    for(U w:c) {
        a[w>>5]|=1U<<(w&31);
        b[w>>5]|=1U<<(w&31);
    }
    auto x=forced(a),y=forced(b);
    if (x!=y) ++rootOnly;
    if (high(x)==high(y)) return;
    if (!different) {
        std::cout<<"found "<<layout.first<<" "<<layout.second<<" changed "<<bit<<" common";
        for(U w:c) std::cout<<" "<<w;
        std::cout<<" roots A";
        for(int v:x) std::cout<<" "<<v;
        std::cout<<" roots B";
        for(int v:y) std::cout<<" "<<v;
        std::cout<<"\n";
    }
    ++different;
}

int main() {
    prepare();
    // On the critical path make h=2 be at 0 and h=1 at the fifth bit.
    // Site i+1 disagrees first at query i; its later bits are arbitrary.
    for(int p=-1;p<5;++p) for(int q=p;q<5;++q) {
        Layout layout(p,q);
        for(U code=0;code<1024;++code) {
            U site[6]{};
            unsigned odd=0,pattern=code;
            for(int i=0;i<5;++i) {
                site[i+1]=(1U<<i)|((pattern&((1U<<(4-i))-1))<<(i+1));
                pattern>>=4-i;
                odd+=parity(site[i+1]);
            }
            if (odd!=3) continue;
            for(int other=1;other<=4;++other) {
                if (!parity(site[other])) continue;
                for(int colors=0;colors<729;++colors) {
                    int k=colors, n=0;
                    Common words{};
                    for(int i=0;i<6;++i) {
                        int color=k%3+1;
                        k/=3;
                        for(int c=1;c<=3;++c)
                            if ((c!=color)==(i==0||i==other))
                                words[n++]=layout.make_word(site[i],c);
                    }
                    require(n==8);
                    check(layout,words);
                }
            }
        }
        std::cout<<"layout "<<p<<" "<<q<<" running totals "<<candidates<<" "
                 <<matched<<" "<<rootOnly<<" "<<different<<std::endl;
    }
    require(candidates==11757312 && matched==475643 && !rootOnly && !different);
}
