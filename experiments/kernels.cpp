// Optional CPU kernels for the published experiments. No simulator state.
// Public bit columns and live sets only. See probefork/oracle.py for the
// independent, portable reference semantics. Limit 24 rows and 25 tests.
#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>
#include <cmath>

namespace {
using U = std::uint32_t;
constexpr int N = 24, M = 25;
inline int pop(U s){ return __builtin_popcount(s); }
inline U low(U s){ return s & -s; }

struct Menu {
    U col[M], block[N]{}, reps=0;
    int m, n;
    U full;
    Menu(const U *cols, int size, int width): m(width), n(size), full((U(1)<<size)-1){
        std::copy(cols,cols+m,col);
        U todo = full;
        while(todo){
            U i = low(todo), group=full;
            for(int j=0;j<m;j++) group &= i & col[j] ? col[j] : ~col[j];
            reps |= i;
            for(U s=group;s;s^=low(s)) block[__builtin_ctz(s)]=group;
            todo ^= group;
        }
    }
    bool pure(U s)const {return !(s & ~block[__builtin_ctz(s)]);}
};

// Solve against an optionally finer target. Encoded value is successes * 1024
// minus total cost. Even a full 24 x 25 rollout costs less than 1024.
struct Solve{
    Menu& t;
    int skip;
    std::unordered_map<U,int> memo;
    Solve(Menu& t, int skip=-1): t(t),skip(skip) {}
    int at(U s,int b){
        int w=pop(s);
        if(t.pure(s))return w*1024;
        if(!b)return 0;
        U key=(U(b)<<24)|s;
        auto it=memo.find(key);
        if(it!=memo.end())return it->second;
        int best=0;
        for(int i=0;i<t.m;i++){
            U a=s&t.col[i];
            if(!a||a==s||i==skip)continue;
            int cand=at(a,b-1)+at(s^a,b-1)-w;
            if(cand>best)best=cand;
            if(best==w*1023)break;
        }
        memo[key]=best;
        return best;
    }
    int force(U s, int i,int b){
        U a=t.col[i]&s;
        return (a?at(a,b-1):0)+(a==s?0:at(s^a,b-1))-pop(s);
    }
};

int fixed(const Menu& t,U s,U mask,int j,int b,int& bestmask,int& best){
    // Scored at the leaves below, using disjoint equivalence classes.
    if(!b){
        int score=0;
        for(U todo=s;todo;){
            U i=low(todo),g=s;
            for(U r=mask;r;r^=low(r)){
                U c=t.col[__builtin_ctz(r)];
                g&=(i&c)? c : ~c;
            }
            if(t.pure(g))score+=pop(g);
            todo^=g;
        }
        if(score>best){bestmask=mask;best=score;}
    }else{
        for(int k=j;k<=t.m-b&&best<t.n;k++)
            fixed(t,s,mask|(1u<<k),k+1,b-1,bestmask,best);
    }
    return best;
}

constexpr int K=16;

// Invariants of a child of a prospective probe. First ten coordinates
// depend only on the joint law of two probes stratified by class size.
// Six further coordinates inspect the geometry of whole row signatures.
using Features=std::array<float,K>;
Features describe(const Menu& t, U s, int b, const U *row) {
    Features v{};
    if(!s)return v;
    int w=pop(s);
    U reps=s&t.reps;
    int k=pop(reps);
    v[0]=float(w)/t.n;
    v[1]=float(k)/t.n;
    v[2]=float(k)/(k+(1<<(b-1)));
    int sq=0, singles=0;
    for(U r=reps;r;r^=low(r)){
        int size=pop(t.block[__builtin_ctz(r)]);
        sq+=size*size; singles+=size==1;
    }
    v[3]=float(sq)/(w*w);
    v[4]=float(singles)/k;
    int bestw=0, bestk=0, sumw=0, sumk=0, splits=0;
    U cuts[M]{};
    int distinct=0;
    for(int j=0;j<t.m;j++){
        U a=s&t.col[j];
        if(!a||a==s)continue;
        int pa=pop(a),ka=pop(a&t.reps);
        int mw=std::min(pa,w-pa),mk=std::min(ka,k-ka);
        bestw=std::max(bestw,mw);bestk=std::max(bestk,mk);
        sumw+=mw;sumk+=mk;splits++;
        U key=std::min(a,s^a);
        if(std::find(cuts,cuts+distinct,key)==cuts+distinct)cuts[distinct++]=key;
    }
    v[5]=2.f*bestw/w;
    v[6]=2.f*bestk/k;
    v[7]=2.f*sumw/(t.m*w);
    v[8]=2.f*sumk/(t.m*k);
    v[9]=float(splits)/t.m;
    v[10]=float(distinct)/t.m;
    if(k==1)return v;
    int one=0,two=0,nearest=0,isolated=0,hard=0;
    for(U r=reps;r;r^=low(r)){
        int i=__builtin_ctz(r),size=pop(t.block[i]);
        int close=M+1;
        for(U q=reps^low(r);q;q^=low(q)){
            int d=pop(row[i]^row[__builtin_ctz(q)]);
            close=std::min(close,d);
            one+=d==1;two+=d==2;
        }
        nearest+=size*close;
        int small=k;
        for(int j=0;j<distinct;++j){
            U side=(cuts[j]&low(r))?cuts[j]:(s^cuts[j]);
            small=std::min(small,pop(side&t.reps));
        }
        isolated+=size*(small==1);
        hard=std::max(hard,small);
    }
    v[11]=float(one)/(k*(k-1));
    v[12]=float(two)/(k*(k-1));
    v[13]=float(nearest)/(w*t.m);
    v[14]=float(isolated)/w;
    v[15]=float(hard)/k;
    return v;
}

void observe(const Menu& t,U s,int b,float *x,unsigned char* valid) {
    U row[N]{};
    for(int j=0;j<t.m;j++)
        for(U r=t.col[j]&s&t.reps;r;r^=low(r))
            row[__builtin_ctz(r)]|=1u<<j;
    for(int j=0;j<t.m;j++){
        U a=s&t.col[j];
        valid[j]=a&&a!=s;
        auto l=describe(t,a,b,row);
        auto r=describe(t,s^a,b,row);
        if(l>r)l.swap(r);
        for(int i=0;i<K;i++){
            *x++=l[i];
            *x++=r[i];
        }
        *x++=float(b)/8;
        *x++=float(t.m)/M;
    }
}
} // namespace

extern "C" void pf_inputs(int count,int n,int m,int b,const U* cols,
                          const U* live,float* x,unsigned char *mask) {
    for(int i=0;i<count;i++){
        Menu t(cols+i*m,n,m);
        observe(t,live[i],b,x+i*m*(2*K+2),mask+i*m);
    }
}

extern "C" void pf_oracle(int count,int n,int m,int b,const U* cols,
                          const U* live,int* out,int do_fixed,int skip){
    for(int i=0;i<count;i++){
        Menu t(cols+i*m,n,m);
        Solve solver(t,skip);
        U s=live[i];
        *out++=solver.at(s,b);
        for(int j=0;j<m;j++)*out++=solver.force(s,j,b);
        int bestmask=-1,best=-1;
        if(do_fixed)fixed(t,s,0,0,std::min(b,m),bestmask,best);
        *out++=best;*out++=bestmask;
    }
}

// Explicit reference policies for evaluating the whole decision tree.
// IDs match experiments.evaluate.CLASSICAL, excluding fixed and optimal.
namespace {
struct Policy{
    const Menu& t;
    int mode;
    int entropy(U s) const {
        int best=-1,choice=-1;
        for(int j=0;j<t.m;j++){
            U a=s&t.col[j];
            int score=std::min(pop(a),pop(s^a));
            if(score>best&&score>0){best=score;choice=j;}
        }
        return choice;
    }
    int tail(U s,int b)const{
        if(t.pure(s))return pop(s);
        if(!b)return 0;
        U a=s&t.col[entropy(s)];
        return tail(a,b-1)+tail(s^a,b-1);
    }
    int uncut(U s)const{
        int w=pop(s),sq=0;
        for(U r=s&t.reps;r;r^=low(r)){
            int k=pop(t.block[__builtin_ctz(r)]);
            sq+=k*k;
        }
        return w*(w*w-sq);
    }
    int choose(U s,int b,int fixedmask,Solve& solver)const{
        int best=-1000000,choice=-1;
        if(mode==4)best=0;
        for(int j=0;j<t.m;j++){
            U a=s&t.col[j],d=s^a;
            if(!a||!d)continue;
            int v=std::min(pop(a),pop(d));
            switch(mode){
                case 0: break;
                case 1: v=std::min(pop(a&t.reps),pop(d&t.reps)); break;
                case 2: v=-uncut(a)-uncut(d);break;
                case 3: v+=32*(tail(a,b-1)+tail(d,b-1));break;
                case 4: v=solver.force(s,j,b);break;
                case 5: if(!(fixedmask&(1<<j)))continue;v=-j;break;
            }
            if(v>best){best=v;choice=j;}
        }
        return choice;
    }

    void visit(U s,int b,int horizon,int fixedmask,Solve& solver,std::int8_t* dst)const{
        if(!b||t.pure(s))return;
        int j=choose(s,b,fixedmask,solver);
        if(j<0)return;
        for(U r=s;r;r^=low(r))dst[__builtin_ctz(r)*horizon+horizon-b]=j;
        U a=s&t.col[j];
        visit(a,b-1,horizon,fixedmask,solver,dst);
        visit(s^a,b-1,horizon,fixedmask,solver,dst);
    }
};
}

extern "C" void pf_actions(int count,int n,int m,int b,const U* cols,
                           const int* fixedmask,int mode,std::int8_t* dst) {
    for(int i=0;i<count;i++){
        Menu t(cols+i*m,n,m);
        Solve solver(t);
        Policy actor{t,mode};
        actor.visit(t.full,b,b,fixedmask[i],solver,dst+i*n*b);
    }
}

