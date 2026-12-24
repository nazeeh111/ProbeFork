// Exhaustively compare regular-tree costs and optimal losses for d=1,2,3.
// Compute each possible first observation as a separate table of subsets
// of its half-cube. Visit the 2^24 backgrounds in dimension 3 by Gray code.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

using U=std::uint32_t;
using Byte=std::uint8_t;
int pop(U x){return __builtin_popcount(x);}
U low(U x){return x&-x;}
int index_of(U x){return __builtin_ctz(x);}
U remove_axis(U w,int j){return (w&((1u<<j)-1))|((w>>(j+1))<<j);}
using Entry=std::array<Byte,3>;

std::vector<Byte> small_losses(int axes, int budget) {
    int size=1<<axes;
    std::vector<Byte> last(1u<<size),next(last);
    for (unsigned s=0;s<last.size();++s) last[s]=(pop(s)==1 ? 0 : pop(s));
    for (int t=0;t<budget;++t) {
        next=last;
        for (int bit=0;bit<axes;++bit) {
            U ones=0;
            for (int w=0;w<size;++w) if ((w>>bit)&1) ones|=1u<<w;
            for (unsigned s=0;s<last.size();++s) {
                int loss=last[s&ones]+last[s&~ones];
                if (loss<next[s]) next[s]=loss;
            }
        }
        last.swap(next);
    }
    return last;
}

struct State {
    int d,m;
    int group[5]{}, degree[3]{};
    U word[8]{}, pure[2]{};
    U all_groups, all_tests;
    std::vector<U> available;
    std::vector<Entry> side[5][2];
    U index[24][5]{}, branch[24][5]{};
    int singles=0;
    int cost(U common,U measured,U answer,U unused) const {
        int best=100;
        for (U a=unused;a;a-=low(a)) {
            int g=group[index_of(a)];
            if (g<0 || (measured&(1u<<g))) continue;
            U next=measured|(1u<<g);
            U other=unused-low(a);
            int bill=0;
            if (next==all_groups) {
                int mixed=0;
                assert(pop(other)==2);
                for (U site: {answer,answer|(1u<<g)}) {
                    U w=word[site];
                    U one=1u<<(w^low(other));
                    U two=1u<<(w^(other-low(other)));
                    mixed+=((common&one)!=0 && (common&two)!=0);
                }
                bill=2*mixed-(mixed==2 && degree[g]<3);
            } else {
                bill=cost(common,next,answer,other)+cost(common,next,answer|(1u<<g),other);
            }
            best=std::min(best,bill);
        }
        assert(best<100);
        return best;
    }
    State(int n, int a,int b,const std::vector<Byte>& smaller) : d(n), m(n+2) {
        all_tests=(1u<<m)-1;
        all_groups=(1u<<d)-1;
        for (int k=0;k<d;++k) group[k]=k;
        group[d]=a;
        group[d+1]=b;
        for (int k=0;k<m;++k) if (group[k]>=0) ++degree[group[k]];
        for (int k=0;k<d;++k) singles+=degree[k]==1;
        for (U x=0;x<=all_groups;++x) {
            for (int i=0;i<m;++i)
                if(group[i]>=0 && ((x>>group[i])&1)) word[x]|=1u<<i;
            pure[pop(x)%2]|=1u<<word[x];
        }
        for (U y=0;y<=all_tests;++y)
            if (!((pure[0]|pure[1])&(1u<<y))) available.push_back(y);
        for (int i=0;i<m;++i) for (U z: {0u,1u}) {
            U compatible[2]{};
            for (int t: {0,1}) for (U p=pure[t];p;p-=low(p)) {
                U w=index_of(p);
                if (((w>>i)&1)==z) compatible[t]|=1u<<remove_axis(w,i);
            }
            std::vector<U> selected;
            for (unsigned j=0;j<available.size();++j) {
                U w=available[j];
                if (((w>>i)&1)==z) {
                    index[j][i]=1u<<selected.size();
                    branch[j][i]=z;
                    selected.push_back(w);
                }
            }
            auto& data=side[i][z];
            data.resize(1u<<selected.size());
            for (U s=0;s<data.size();++s) {
                U compact=0, common=0;
                for (U u=s;u;u-=low(u)) {
                    U w=selected[index_of(u)];
                    compact|=1u<<remove_axis(w,i);
                    common|=1u<<w;
                }
                auto& val=data[s];
                for (int t: {0,1}) val[t]=smaller[compact|compatible[t]];
                val[2]=64;
                if (d>1 && group[i]>=0) {
                    val[2]=cost(common,1u<<group[i], z<<group[i],all_tests-(1u<<i));
                }
            }
        }
    }
    void run() const {
        U position[5][2]{};
        U common=0;
        int tight=0,gaps=0,first_gap=100,success=0;
        for (U step=0;step<(1u<<available.size());++step) {
            if (step) {
                int j=index_of(step);
                common^=1u<<available[j];
                for (int i=0;i<m;++i) position[i][branch[j][i]]^=index[j][i];
            }
            int best[3]={99,99,99};
            for (int i=0;i<m;++i) {
                const auto& no=side[i][0][position[i][0]];
                const auto& yes=side[i][1][position[i][1]];
                for (int j=0;j<3;++j) best[j]=std::min(best[j],no[j]+yes[j]);
            }
            int L=d==1 ? cost(common,0,0,all_tests):best[2];
            int h=pop(common);
            assert(L<=best[0] && L<=best[1]);
            if (L==best[0] || L==best[1] || h<=singles-2) {
                assert(L==best[0] && L==best[1]);
                ++tight;
            }
            if (best[0]!=best[1]) {
                assert(h>=d+2);
                first_gap=std::min(first_gap,h);
                ++gaps;
            }
            ++success;
        }
        std::cout<<"d="<<d<<" extras="<<group[d]<<","<<group[d+1]
                 <<" checked="<<success<<" tight="<<tight<<" gaps="<<gaps
                 <<" first gap at H="<<first_gap<<std::endl;
    }
};
int main() {
    for (int d=1;d<=3;++d) {
        auto smaller=small_losses(d+1,d-1);
        State(d,-1,-1,smaller).run();
        State(d,-1,0,smaller).run();
        State(d,0,0,smaller).run();
        if (d>=2) State(d,0,1,smaller).run();
    }
}
