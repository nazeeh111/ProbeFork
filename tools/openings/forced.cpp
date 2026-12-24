// Top layer is a catalogue of all subsets of a three-dimensional cube.
// Higher layers combine scores on compressed projections indexed by the
// set of physical coordinates that remain unmeasured. Keep two layers.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

using U=std::uint32_t;
using Tiny=std::array<std::uint8_t,2>;
using Cell=std::array<std::uint16_t,2>;
using Pair=std::array<int,2>;
using Layer=std::vector<std::vector<Cell>>;
int pop(U u) {return __builtin_popcount(u);}
unsigned low(U u) {return u&-u;}
void require(bool ok) {if(!ok) std::abort();}
int last[256];

void catalogue() {
    for (U h=0;h<256;++h) {
        for (U mask: {0xaaU,0xccU,0xf0U}) {
            int score=int(pop(h&mask)==1)+int(pop(h&~mask)==1);
            last[h]=std::max(last[h],score);
        }
    }
}

// Spread consecutive bits of code onto the positions chosen by where.
std::vector<U> positions(U where) {
    std::vector<U> w(1u<<pop(where));
    for (U j=where,p=1; j; j-=low(j),p*=2)
        for (U i=0;i<p;++i) w[p+i]=w[i]+low(j);
    return w;
}

void evaluate(int k,int check,int n) {
    const int m=k+3;
    require(m>=3 && m<=17 && n>0 && n<=65535);
    const U full=(1u<<m)-1;
    std::vector<Tiny> words(full+1);
    for (int side: {0,1}) for (int i=0;i<n;++i) {
        U w;
        require(bool(std::cin>>w) && w<=full && !words[w][side]);
        words[w][side]=1;
    }
    if(check>=0) {
        U bit=1u<<check;
        bool tie=false;
        for(U w=0;w<=full;++w) if (!(w&bit)) {
            int a=words[w][0]+words[w|bit][0];
            int b=words[w][1]+words[w|bit][1];
            require(a==b);
            tie|=a==2;
        }
        require(tie);
    }
    Layer old(full+1),next(full+1);
    int fixed=0;
    // Equality on all k-projections implies equality at every smaller order.
    // Larger projections are checked using their actual histograms.
    for (U unused=0;unused<=full;++unused) {
        int d=pop(unused);
        if (d>3) continue;
        std::vector<U> ext=positions(unused);
        std::vector<U> base=positions(full-unused);
        if (d==3) old[unused].reserve(base.size());
        int hist[9]{};
        int cert=0;
        for (U x:base) {
            U a=0,b=0;
            for (U j=0;j<ext.size();++j) {
                const auto& z=words[x+ext[j]];
                a|=U(z[0])<<j;
                b|=U(z[1])<<j;
            }
            if (d==3) {
                if(check>=0) require(pop(a)==pop(b));
                old[unused].push_back({std::uint16_t(last[a]),std::uint16_t(last[b])});
            }
            ++hist[pop(a)];
            --hist[pop(b)];
            cert+=pop(a)==1;
        }
        if (check>=0) for(int x:hist) require(x==0);
        if(d==2) fixed=std::max(fixed,cert);
    }
    std::array<std::vector<int>,2> forced{};
    // m=3 means that the initial problem already has depth one.
    if (m==3) {
        for (int t:{0,1}) for (int j=0;j<m;++j) {
            int ones=0;
            for (U x=0;x<=full;++x) if ((x>>j)&1) ones+=words[x][t];
            forced[t].push_back(n-int(ones==1)-int(n-ones==1));
        }
    }
    for(int d=4;d<=m;++d) {
        for(U left=1;left<=full;++left) if (pop(left)==d) {
            auto& row=next[left];
            unsigned count=1u<<(m-d);
            row.resize(count);
            for (U j=left;j; j-=low(j)) {
                U bit=low(j);
                const auto& more=old[left-bit];
                U stride=1u<<pop((bit-1)&~left);
                require(more.size()==2u*count);
                for(U start=0;start<count;start+=stride) {
                    for (U i=0;i<stride;++i) {
                        auto& gain=row[start+i];
                        auto& a=more[2*start+i];
                        auto& b=more[2*start+i+stride];
                        for (int t:{0,1}) {
                            int solved=a[t]+b[t];
                            if (solved>gain[t]) gain[t]=std::uint16_t(solved);
                            if (d==m) forced[t].push_back(n-solved);
                        }
                    }
                }
            }
        }
        old.swap(next);
        for (auto& v:next) if (!v.empty()) std::vector<Cell>().swap(v);
    }
    std::cout<<k<<" "<<n<<" "<<n-fixed;
    for (int t:{0,1}) {
        require(int(forced[t].size())==m);
        int best=*std::min_element(forced[t].begin(),forced[t].end());
        require(best==n-old[full][0][t]);
        for(int s:forced[t]) std::cout<<" "<<s;
        int total=0;
        for(int s:forced[t]) total+=s-best;
        require(total<=2*(n-best));
    }
    std::cout<<std::endl;
}
int main() {
    catalogue();
    int k,check,n;
    while(std::cin>>k>>check>>n) evaluate(k,check,n);
}
