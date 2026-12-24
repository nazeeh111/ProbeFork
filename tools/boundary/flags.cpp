// Independent exact checks for the tolerance theorem.
// From the directory containing this file, run
//   c++ -O2 -std=c++17 flags.cpp -o flags && ./flags
// No project libraries, input data or test solvers are used.
// A support bit at position w denotes that row w is present.
#ifdef NDEBUG
#error This enumerator needs assertions enabled
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <vector>
using namespace std;
using U = uint64_t;
int wt(U x) { return __builtin_popcountll(x); }
U bit(int i) { return U(1) << i; }

struct Score {
    // Best counts of clean worlds, of one-error worlds, of both kinds together.
    int clean = 0, one = 0, both = 0;
    Score operator+(Score r) const { return {clean+r.clean,one+r.one,both+r.both}; }
    void take(Score s) { clean=max(clean,s.clean); one=max(one,s.one); both=max(both,s.both); }
};

template<int Q> struct Probe {
    static constexpr int M=Q+1, N=1<<M, FULL=N-1;
    static_assert(Q>=3 && Q<=5);
    struct Node {
        vector<array<int,2>> kids;
        U clean=0, near=0;
        int omitted=-1;
        Score best;
    };
    vector<Node> states;
    vector<int> index;
    // Build the state DAG in postorder: a state specifies only the set
    // of tests bought and their observed bits. Both children precede it.
    // Pad early successes, since more purchases only remove candidates.
    Probe() : index(N*N,-1) { add(0,0); }
    int add(int mask, int word) {
        int key=mask*N+word;
        if(index[key]>=0) return index[key];
        Node n;
        if (wt(mask)==Q) {
            n.omitted=__builtin_ctz(FULL ^ mask);
            for(int x=0;x<N;++x) {
                int distance=wt((x^word)&mask);
                if(!distance) n.clean |= bit(x);
                if(distance<=1) n.near |= bit(x);
            }
        } else {
            for(int j=0;j<M;++j) if(!((mask>>j)&1)) {
                int next=mask | (1<<j);
                int l=add(next, word);
                int r=add(next, word | (1<<j));
                n.kids.push_back({l,r});
            }
        }
        states.push_back(n);
        return index[key]=int(states.size()-1);
    }
    long long leaves=0, uniqueDirty=0, uniqueClean=0;
    Score solve(U rows,int flags) {
        for(auto &n:states) {
            Score s;
            if(n.omitted>=0) {
                ++leaves;
                U live=rows & n.near;
                if(wt(live)==1) {
                    int clean=bool(live & n.clean);
                    s={clean,1,1+clean}; // exactly one compatible single-error location
                    uniqueClean+=clean;
                    uniqueDirty+=!clean;
                    if(flags==2) assert(clean && n.omitted>=Q-1);
                    if(!clean) assert(flags==1 && n.omitted!=Q);
                }
            } else {
                for(auto [l,r]:n.kids) s.take(states[l].best + states[r].best);
            }
            n.best=s;
        }
        Score s=states.back().best;
        // The first equation tests the two endpoint optima independently.
        // The second proves some one tree attains both endpoints, hence
        // every nonnegative mixture (one-error worlds have mass eps/M).
        assert(s.clean==s.one && s.both==2*s.clean);
        return s;
    }
    U image(U rows, int omitted) {
        U ret=0;
        while(rows) {
            int w=__builtin_ctzll(rows);
            ret|=bit(w & ~(1<<omitted));
            rows&=rows-1;
        }
        return ret;
    }
    void enumerate(int flags) {
        static_assert(Q<=4);
        // For the two normal forms, projections missing an x coordinate
        // have equal labeled counts automatically. Omitting a flag can
        // create only doubletons and singletons. Check their counts directly.
        U varied[2]={0,0};
        vector<int> free;
        int n=Q+1-flags;
        for(int w=0;w<N;++w) {
            int f=w>>n, x=w&((1<<n)-1);
            if(f==0 || (flags==2 && f==3)) varied[(wt(x)+(f!=0))%2]|=bit(w);
            else free.push_back(w);
        }
        assert(free.size()==N/2 && wt(varied[0])==1<<(Q-1));
        long long matched=0, tied=0, positive=0;
        long long start=leaves, cleanStart=uniqueClean, dirtyStart=uniqueDirty;
        int best=0,den=1;
        for(U code=0;code<bit(free.size());++code) {
            U shared=0;
            for(U rest=code;rest;rest&=rest-1) shared|=bit(free[__builtin_ctzll(rest)]);
            U a=shared|varied[0], b=shared|varied[1];
            int size=wt(a);
            bool ok=true;
            for(int j=n;j<M;++j)
                ok &= wt(image(a,j))==wt(image(b,j));
            if(!ok) continue;
            ++matched;
            if(wt(image(a,n-1))==size) continue;
            ++tied;
            auto sa=solve(a,flags), sb=solve(b,flags);
            int delta=abs(sa.clean-sb.clean);
            positive+=delta>0;
            assert((Q+3)*delta<=(Q-1)*size);
            if(flags==2) assert(delta==0);
            if(delta*den>best*size) best=delta,den=size;
        }
        assert(tied==(Q==3 ? 51 : 11763));
        assert(leaves-start==2*tied*M*(1<<Q));
        assert((Q==4 && flags==1) ? best*6==den : !best);
        cout<<"q="<<Q<<" flags="<<flags<<" matched="<<matched<<" strict="<<tied
            <<" gap_pairs="<<positive<<" max="<<best<<"/"<<den
            <<" records="<<leaves-start<<" unique_clean="<<uniqueClean-cleanStart
            <<" unique_wrong="<<uniqueDirty-dirtyStart<<'\n';
    }
};

template<int Q> void witness(int e,int o,int expectedA,int expectedB) {
    // e and o encode prefix sets. Completing with even or odd parity
    // recovers E or O. The added parity bit is the changed experiment.
    int R=1<<(Q-1), f=1<<Q;
    assert(wt(e)==wt(o) && (e&o));
    U shared=0, active[2]={0,0};
    for(int x=0;x<R;++x) {
        int even=x+R*(wt(x)%2), odd=even^R;
        active[0]|=bit(even);
        active[1]|=bit(odd);
        if((e>>x)&1) shared|=bit(f+even);
        if((o>>x)&1) shared|=bit(f+odd);
    }
    Probe<Q> p;
    int a=p.solve(active[0]|shared,1).clean;
    int b=p.solve(active[1]|shared,1).clean;
    assert(a==expectedA && b==expectedB);
    cout<<"q="<<Q<<" E="<<e<<" O="<<o<<" direct_A="<<a<<" direct_B="<<b
        <<" rows="<<wt(shared)+R<<'\n';
}

long long choose(int n, int k) {
    if(k>n) return 0;
    long long result=1;
    for(int j=1;j<=k;++j) result=result*(n-j+1)/j;
    return result;
}

void single_flag_orbits(int q) {
    // Identify the two parity halves with {0,1}^{q-1} by deleting
    // the changed coordinate. A cross-edge is a closed 1-neighborhood.
    // Simultaneous isometries on E and O preserve the gap and the old tie.
    int n=q-1, R=1<<n, count=1<<R;
    vector<int> ball(R), neighbors(count), permutation(n), map(R);
    vector<vector<int>> bySize(R+1);
    for(int w=0;w<R;++w) {
        ball[w]=1<<w;
        for(int i=0;i<n;++i) ball[w]|=1<<(w^(1<<i));
    }
    for(int x=1;x<count;++x) {
        neighbors[x]=neighbors[x&(x-1)]|ball[__builtin_ctz(x)];
        bySize[wt(x)].push_back(x);
    }
    vector<bool> visited(count);
    int best=0,den=1,eBest=0,oBest=0,orbits=0;
    int zeroBest=0,zeroDen=1,zeroE=0,zeroO=0;
    long long pairs=0, reviewed=0;
    for(int e=1;e<count;++e) {
        if(visited[e]) continue;
        ++orbits;
        int size=0;
        iota(permutation.begin(),permutation.end(),0);
        do {
            for(int x=0;x<R;++x) {
                int y=0;
                for(int j=0;j<n;++j) if((x>>j)&1) y|=1<<permutation[j];
                map[x]=y;
            }
            for(int v=0;v<R;++v) {
                int t=0;
                for(int i=e;i;i&=i-1) t|=1<<(map[__builtin_ctz(i)]^v);
                if(!visited[t]) ++size,visited[t]=true;
            }
        } while(next_permutation(permutation.begin(),permutation.end()));
        // Every O for a skipped translate/permutation of E corresponds
        // bijectively to an O in this loop. The factor 'size' counts E
        // sets, not group elements. No stabilizer correction is needed.
        int rows=R+2*wt(e);
        for(int o:bySize[wt(e)]) {
            if(!(e&o)) continue;
            pairs+=size;
            ++reviewed;
            int a=R-wt(e|neighbors[o]),b=R-wt(o|neighbors[e]);
            int diff=abs(a-b);
            assert((q+3)*diff<(q-1)*rows);
            if(diff*den>best*rows) {
                best=diff;den=rows;eBest=a>b?e:o;oBest=a>b?o:e;
            }
            if(min(a,b)==0 && diff*zeroDen>zeroBest*rows) {
                zeroBest=diff;zeroDen=rows;zeroE=a>b?e:o;zeroO=a>b?o:e;
            }
        }
    }
    // For each t choose E, then choose O of equal size intersecting E
    // (the exact condition for an old tie along the changed bit).
    long long expected=0;
    for(int t=1;t<=R;++t)
        expected+=choose(R,t)*(choose(R,t)-choose(R-t,t));
    assert(expected==pairs);
    if(q==3) assert(!best);
    if(q==4) assert(6*best==den);
    if(q==5) assert(11*best==2*den);
    cout<<"q="<<q<<" E_orbits="<<orbits<<" checked="<<reviewed<<" represented="
        <<pairs<<" maximum="<<best<<"/"<<den<<" E="<<eBest<<" O="<<oBest<<'\n';
    if(zeroBest) cout<<"q="<<q<<" maximum_with_B_zero="<<zeroBest<<"/"<<zeroDen
        <<" E="<<zeroE<<" O="<<zeroO<<'\n';
}

int main() {
    Probe<3> p3;
    p3.enumerate(1);p3.enumerate(2);
    Probe<4> p4;
    p4.enumerate(1);p4.enumerate(2);
    for(int q:{3,4,5}) single_flag_orbits(q);
    witness<4>(129,9,2,0);
    witness<5>(6160,22,5,1);
    witness<5>(1680,23,4,0);
}
