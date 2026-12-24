// Price each executed decision once at its public information set.
// The inputs are stored trajectories, never unknown model parameters.
#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>

namespace {
using Set = std::uint32_t;
using Byte = std::uint8_t;
using Test = std::int8_t;
using Counts = std::array<int, 8>;

int pop(Set s) { return __builtin_popcount(s); }
int representative(Set s) { return __builtin_ctz(s); }

struct Instrument {
    int n, m, budget;
    const Set* columns;
    const Set* cells;
    std::array<std::unordered_map<Set, int>, 9> values{};

    bool validate(Set full) const {
        for (int i=0; i<n; ++i) {
            Set cell = full;
            for (int j=0; j<m; ++j) {
                const auto c=columns[j];
                if (c>full) return false;
                cell &= ((c>>i)&1) ? c : ~c;
            }
            if (cell!=cells[i]) return false;
        }
        return true;
    }

    int terminal(Set s) const {
        return s && s==cells[representative(s)] ? pop(s) : 0;
    }

    int best(Set s, int h) {
        int ans=terminal(s);
        if (ans || h==0 || s==0) return ans;
        auto &memo=values[h];
        auto prior=memo.find(s);
        if (prior!=memo.end()) return prior->second;
        for (int j=0; j<m; ++j) {
            Set y=columns[j]&s;
            if (y && y!=s) ans=std::max(ans,best(y,h-1)+best(y^s,h-1));
        }
        memo.emplace(s,ans);
        return ans;
    }

    // Return the number certified by this trace, or a negative error code.
    int visit(Set s, int depth, const Test* trace, const Set* final, Counts &lost) {
        const int remaining=budget-depth;
        int action=remaining ? trace[representative(s)*budget+depth] : -1;
        if (action< -1 || action>=m) return -4;
        if (action<0) {
            for (Set r=s; r; r &= r-1) {
                int row=representative(r);
                if (final[row]!=s) return -5;
                for (int u=depth; u<budget; ++u)
                    if (trace[row*budget+u]!=-1) return -6;
            }
            const int solved=terminal(s);
            if (remaining) lost[depth]+=best(s,remaining)-solved;
            return solved;
        }
        for (Set r=s; r; r &= r-1)
            if (trace[representative(r)*budget+depth]!=action) return -7;
        Set a=columns[action]&s,b=s^a;
        if (!a || !b) return -8;
        int delta=best(s,remaining)-best(a,remaining-1)-best(b,remaining-1);
        if (delta<0) return -9;
        lost[depth]+=delta;
        int x=visit(a,depth+1,trace,final,lost);
        if (x<0) return x;
        int y=visit(b,depth+1,trace,final,lost);
        return y<0 ? y : x+y;
    }
};
}

extern "C" int price(int n,int m,int budget,int systems,int actors,
                     const Set* columns,const Set* cells,const Test* paths,
                     const Set* terminal,const std::int32_t* forced,Byte* out) {
    if (n<1 || n>24 || m<1 || m>25 || budget<1 || budget>8 ||
        systems<1 || systems>100000 || actors<1 || actors>10000) return -1;
    Set full=(Set(1)<<n)-1;
    for (int i=0;i<systems;++i) {
        Instrument d{n,m,budget,columns+i*m,cells+i*n};
        if (!d.validate(full)) return -2;
        int optimum=d.best(full,budget);
        auto q=forced+i*(m+1);
        if (q[0]!=optimum) return -3;
        for (int j=0;j<m;++j) {
            auto a=d.columns[j];
            if (d.best(a,budget-1)+d.best(full^a,budget-1)!=q[1+j]) return -11;
        }
        for (int p=0;p<actors;++p) {
            std::size_t id=std::size_t(p)*systems+i;
            const auto trace=paths+id*n*budget;
            Counts lost{};
            int final=d.visit(full,0,trace,terminal+id*n,lost);
            if (final<0) return final;
            auto prefix=out+id*(budget+1);
            prefix[0]=Byte(optimum);
            for (int t=0;t<budget;++t) {
                if (lost[t]<0 || lost[t]>prefix[t]) return -12;
                prefix[t+1]=Byte(prefix[t]-lost[t]);
            }
            if (prefix[budget]!=final) return -13;
            if (trace[0]>=0 && prefix[1]!=q[1+trace[0]]) return -14;
        }
    }
    return 0;
}
