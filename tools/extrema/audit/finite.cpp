// Independent counts for ProbeFork review e29d85d0. Standard C++17, one thread.
// d = number of old tests, m=d+1, k=d-2. One changed column, strict refinement.
// This checker neither imports the benchmark nor reuses its search/solver.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

using U = std::uint32_t;
using W = std::uint64_t;
using Trade = std::pair<U,U>;
using TradeSet = std::set<Trade>;
int bits(W a) { return __builtin_popcountll(a); }
void check(bool ok, const char* why) {
    if (!ok) { std::cerr << "failed " << why << '\n'; std::exit(1); }
}
Trade canonical(U p,U q) { return {std::min(p,q),std::max(p,q)}; }

// Multiply the signed difference on the old cube by full parity. Vanishing
// interactions of order <= d-3 are equivalent to degree <= 2 after this
// change of signs. Interpolate from values on weights 0,1,2 in {-1,0,1}.
struct Interpolate {
    int d, width, cap;
    TradeSet trades;
    std::vector<int> basis, remaining;
    int values[32]{};
    struct Form { int linear,constant; std::vector<int> first,second; };
    std::vector<Form> forms;
    explicit Interpolate(int old): d(old), width(1<<d), cap(16) {
        for (int i=0; i<width; ++i) {
            int n=bits(i);
            if (n<=2) { basis.push_back(i); continue; }
            remaining.push_back(i);
            Form h{2-n,(n-1)*(n-2)/2,{},{}};
            for(int a=1; a<width; a<<=1) if(i&a) {
                h.first.push_back(a);
                for(int b=1;b<a;b<<=1) if(i&b) h.second.push_back(a|b);
            }
            forms.push_back(h);
        }
        search(0,0);
    }
    void search(int index,int used) {
        if(index<int(basis.size())) {
            // Fix one global sign only. Both arm orderings count below.
            for(int a=used?-1:0;a<=1;++a) {
                values[basis[index]]=a;
                search(index+1,used+(a!=0));
            }
            return;
        }
        if (!used) return;
        for (int z=0;z<int(forms.size());++z) {
            const auto& h=forms[z];
            int s=0;
            for(int a:h.first) s+=values[a];
            int v=h.linear*s+h.constant*values[0];
            for(int a:h.second) v+=values[a];
            if(v<-1 || v>1) return;
            used+=(v!=0);
            if(used>cap) return;
            values[remaining[z]]=v;
        }
        U p=0,q=0;
        for(int x=0;x<width;++x) {
            int sign=(bits(x)%2)?-values[x]:values[x];
            if(sign>0) p|=U(1)<<x;
            if(sign<0) q|=U(1)<<x;
        }
        check(!(p&q) && bits(p)==bits(q) && p,"signed support");
        for(int mask=1;mask<width;++mask) if(bits(mask)==d-3) {
            int cylinder[32]{};
            for(int x=0;x<width;++x)
                cylinder[x&mask]+=int((p>>x)&1)-int((q>>x)&1);
            for(int x=0;x<width;++x) check(!cylinder[x],"labeled marginals");
        }
        check(trades.emplace(canonical(p,q)).second,"duplicate trade");
    }
};

// Reorder word positions in the truth-table bit mask by swapping two tests.
W transpose(W s,int low,int high) {
    static const W ones[]={0xaaaaaaaaaaaaaaaaULL,0xccccccccccccccccULL,
                           0xf0f0f0f0f0f0f0f0ULL,0xff00ff00ff00ff00ULL,
                           0xffff0000ffff0000ULL,0xffffffff00000000ULL};
    int shift=(1<<high)-(1<<low);
    W diff=(s^(s>>shift)) & ones[low] & ~ones[high];
    return s^diff^(diff<<shift);
}
U shift_by(U p,int delta) {
    U v=0;
    for(U t=p;t;t&=t-1) v|=U(1)<<(__builtin_ctz(t)^delta);
    return v;
}

// Generate signed coordinate permutations by adjacent interchanges and a flip.
// No layer stabilizer. Five-test scoring uses every single trade.
std::map<Trade,W> quotient(TradeSet todo,int d) {
    std::map<Trade,W> reps;
    while(!todo.empty()) {
        std::vector<Trade> orbit{*todo.begin()};
        todo.erase(todo.begin());
        auto add=[&](Trade t){if(todo.erase(t)) orbit.push_back(t);};
        for(std::size_t i=0;i<orbit.size();++i) {
            auto [p,q]=orbit[i];
            for(int j=1;j<d;++j)
                add(canonical(transpose(p,j-1,j),transpose(q,j-1,j)));
            add(canonical(shift_by(p,1),shift_by(q,1)));
        }
        reps[orbit[0]]=orbit.size();
    }
    return reps;
}

// Profile of a projection omitting one or two old columns and reading the
// new bit is determined by cell factorial moments of order 2,3,4. Compare
// mixed tuples from a common layer T and signed trade P-Q. P-only and Q-only
// contributions cancel. Compare pairs grouped by the XOR of their words,
// then triples and quadruples grouped by their unique 2-face direction.
using Key = std::array<std::int8_t,40>;
struct Hash {
    std::size_t operator()(const Key& k) const {
        W a[5]; std::memcpy(a,k.data(),sizeof a);
        W h=1;
        for(W x:a) { h=(h^x)*0x9e3779b97f4a7c15ULL; h^=h>>27; }
        return h;
    }
};
int choose(int n,int k) {
    int a=1;
    for(int j=1;j<=k;++j) a=a*(n-j+1)/j;
    return a;
}
struct Moments {
    struct Square { U cube; int offset; int triple[4],quad[4]; };
    std::vector<Trade> neighbors;
    std::vector<Square> faces;
    Moments(int d,U p,U q) {
        int w=1<<d;
        for(int z=1;z<w;++z) if(bits(z)<=2)
            neighbors.emplace_back(shift_by(p,z),shift_by(q,z));
        int index=int(neighbors.size());
        for(int z=1;z<w;++z) if(bits(z)==2) {
            for(int base=0;base<w;++base) if(!(base&z)) {
                U c=0;
                for(int x=0;x<w;++x) if((x&~z)==base) c|=U(1)<<x;
                int a=bits(c&p),b=bits(c&q);
                if(a==b || a+b==4) continue;
                Square f{c,index,{},{}};
                for(int t=0;t+a+b<=4;++t) {
                    auto mixed=[&](int r) {
                        return choose(a+t,r)-choose(b+t,r)-choose(a,r)+choose(b,r);
                    };
                    f.triple[t]=mixed(3);
                    f.quad[t]=mixed(4);
                }
                faces.push_back(f);
            }
            index+=2;
        }
        check(index<=40,"key width");
    }
    Key operator()(U t) const {
        Key out{};
        int pos=0;
        for(auto [p,q]:neighbors) out[pos++]=bits(p&t)-bits(q&t);
        for(const auto& c:faces) {
            int a=bits(t&c.cube);
            out[c.offset]+=c.triple[a];
            out[c.offset+1]+=c.quad[a];
        }
        return out;
    }
};

struct Value {
    int certified=-1, square=100000;
    W product=~W(0);
    void improve(Value v) {
        certified=std::max(certified,v.certified);
        square=std::min(square,v.square);
        product=std::min(product,v.product);
    }
    bool operator==(Value b) const {
        return certified==b.certified && square==b.square && product==b.product;
    }
};
Value join(Value a,Value b) {
    return {a.certified+b.certified,a.square+b.square,a.product*b.product};
}
Value leaf(int n) {
    constexpr W entropy[]={1,1,4,27,256};
    return {int(n==1), n*n, entropy[n]};
}
struct Forced { int scores[6]{}; Value best; };
using Tree=std::array<W,4>;
template<int D> struct Evaluator {
    static constexpr int M=D+1, R=M-2, SZ=1<<R;
    std::vector<Value> residual;
    std::vector<unsigned char> certified;
    std::vector<std::vector<W>> batches;
    Evaluator():residual(1<<SZ) {
        // Route every residual support through each of the 3 or 36 complete
        // nonrepeating suffix trees. The base masks are paths, not cylinders
        // inferred from any special facts about optimal split sizes.
        std::vector<Tree> trees;
        for(int a=0;a<R;++a) {
            for(int b=0;b<(D==4?1:R);++b) {
                if(D==5 && b==a) continue;
                for(int c=0;c<(D==4?1:R);++c) {
                    if(D==5 && c==a) continue;
                    Tree path{};
                    for(int w=0;w<SZ;++w) {
                        int v=(w>>a)&1;
                        int h=(D==4?v:2*v+((w>>(v?c:b))&1));
                        path[h]|=W(1)<<w;
                    }
                    trees.push_back(path);
                }
            }
        }
        check(trees.size()==(D==4?3:36),"tree count");
        for(int s=0;s<(1<<SZ);++s) for(auto path:trees) {
            Value score{0,0,1};
            for(W cell:path) score=join(score,leaf(bits(cell&s)));
            residual[s].improve(score);
        }
        if constexpr(D==5) for(auto score:residual) certified.push_back(score.certified);
        for(int j=0;j<(1<<M);++j) if(bits(j)==R) {
            std::vector<W> cells(1<<M);
            for(int x=0;x<(1<<M);++x) cells[x&j]|=W(1)<<x;
            cells.erase(std::remove(cells.begin(),cells.end(),W(0)),cells.end());
            batches.push_back(cells);
        }
    }
    Value fixed(W support) const {
        Value best;
        for(const auto& batch:batches) {
            Value score{0,0,1};
            for(W cell:batch) score=join(score,leaf(bits(cell&support)));
            best.improve(score);
        }
        return best;
    }
    Forced operator()(W s) const {
        Forced f;
        if constexpr(D==5) {
            // The six-test tally concerns certification alone.
            int side[6][2]{};
            for(int j=1;j<6;++j) {
                W outer=transpose(s,j,5);
                for(int i=0;i<j;++i) {
                    W v=transpose(outer,i,4);
                    int a=certified[v&65535],b=certified[(v>>16)&65535];
                    int c=certified[(v>>32)&65535],d=certified[v>>48];
                    side[i][0]=std::max(side[i][0],a+c);
                    side[i][1]=std::max(side[i][1],b+d);
                    side[j][0]=std::max(side[j][0],a+b);
                    side[j][1]=std::max(side[j][1],c+d);
                }
            }
            for(int i=0;i<6;++i) {
                f.scores[i]=side[i][0]+side[i][1];
                f.best.certified=std::max(f.best.certified,f.scores[i]);
            }
            return f;
        }
        // Each possible first pair i<j produces four residual supports.
        // Complete independently in each outcome, then optimize the second
        // purchase independently on each first response, in either order.
        Value side[M][2];
        constexpr W low=(W(1)<<SZ)-1;
        for(int j=1;j<M;++j) {
            W outer=transpose(s,j,M-1);
            for(int i=0;i<j;++i) {
                W v=transpose(outer,i,M-2);
                auto a=residual[v&low],b=residual[(v>>SZ)&low];
                auto c=residual[(v>>(2*SZ))&low],d=residual[(v>>(3*SZ))&low];
                side[i][0].improve(join(a,c)); side[i][1].improve(join(b,d));
                side[j][0].improve(join(a,b)); side[j][1].improve(join(c,d));
            }
        }
        for(int i=0;i<M;++i) {
            auto total=join(side[i][0],side[i][1]);
            f.scores[i]=total.certified;
            f.best.improve(total);
        }
        return f;
    }
};
struct Record {
    W strict=0, matched=0, unequal=0, benefit=0, disjoint=0, both=0, all=0, unique=0;
    int maxgap=0, maxbenefit=0, maxpenalty=0, jointpenalty=0;
    W entropy=0,squares=0,uncertainty=0,three=0;
};
template<int D> struct Audit {
    Evaluator<D> eval;
    Record data[65];
    std::map<std::tuple<int,W,W,int>,W> ratios;
    W calls=0;
    void observe(W a,W b,W count) {
        ++calls;
        int n=bits(a);
        auto& u=data[n];
        u.matched+=count;
        auto x=eval(a),y=eval(b);
        int A=x.best.certified,B=y.best.certified;
        int diff=std::abs(A-B),penalty=100,hitsA=0,hitsB=0;
        for(int i=0;i<=D;++i) {
            penalty=std::min(penalty,(A-x.scores[i])+(B-y.scores[i]));
            hitsA+=A==x.scores[i];
            hitsB+=B==y.scores[i];
        }
        if(D==4 || diff) {
            Value fx=eval.fixed(a), fy=eval.fixed(b);
            check(fx==fy && fx.certified<=std::min(A,B),"fixed profile costs");
            bool benefit=diff && std::min(A,B)==fx.certified;
            if(benefit) {
                u.benefit+=count;
                if(penalty) u.all+=count;
                u.maxbenefit=std::max(u.maxbenefit,diff);
            }
        }
        if(diff) {
            u.unequal+=count;
            if(penalty) u.both+=count;
            u.maxgap=std::max(u.maxgap,diff);
            u.jointpenalty=std::max(u.jointpenalty,penalty);
        }
        if(penalty) {
            u.disjoint+=count;
            u.maxpenalty=std::max(u.maxpenalty,penalty);
            if(hitsA==1 && hitsB==1) u.unique+=count;
        }
        if(D==4) {
            auto r=x.best,l=y.best;
            if(r.product<l.product) std::swap(r,l);
            if(r.product!=l.product) u.entropy+=count;
            if(r.square!=l.square) u.squares+=count;
            if(r.product!=l.product && r.square!=l.square) {
                u.uncertainty+=count;
                if(diff) u.three+=count;
            }
            if(r.product!=l.product || r.square!=l.square) {
                W g=std::gcd(r.product,l.product);
                ratios[{n,r.product/g,l.product/g,r.square-l.square}]+=count;
            }
        }
    }
    template<typename F> static void up_to(U pool,U selected,int depth,F& body) {
        if(selected) body(selected);
        if(!depth) return;
        while(pool) {
            U bit=pool&-pool;
            pool^=bit;
            up_to(pool,selected|bit,depth-1,body);
        }
    }
    void test(Trade trade,W multiplicity) {
        U p=trade.first,q=trade.second;
        int v=bits(p|q),f=(1<<D)-v;
        U free=U((W(1)<<(1<<D))-1)^(p|q);
        if(!f) return;
        if(D==4) {
            // Select old doubletons, then old singletons and their new bit.
            for(int doubles=1;doubles<=f;++doubles)
                for(int singles=0;singles+doubles<=f;++singles)
                    data[v+2*doubles+singles].strict+=multiplicity*choose(f,doubles)*
                        choose(f-doubles,singles)*(W(1)<<singles);
        }
        int cap=D==4?2*f:18-v;
        Moments signature(D,p,q);
        std::unordered_map<Key,std::vector<U>,Hash> index;
        auto build=[&](U a){index[signature(a)].push_back(a);};
        up_to(free,0,cap/2,build);
        auto pair=[&](U l,U h,W factor) {
            if(!(l&h) || bits(l)+bits(h)>cap) return;
            W a=W(p|l)|(W(q|h)<<(1<<D));
            W b=W(q|l)|(W(p|h)<<(1<<D));
            observe(a,b,multiplicity*factor);
        };
        for(const auto& group:index) for(U l:group.second)
            for(U h:group.second) {
                if(D==5 && h<l) continue;
                pair(l,h, (D==5 && h!=l)?2:1);
            }
        if(D==5 && cap>2) {
            // A large layer forces the other one small. The reverse order
            // swaps arms and complements the upgraded bit.
            auto scan=[&](U h) {
                if(bits(h)<=cap/2) return;
                auto pos=index.find(signature(h));
                if(pos!=index.end()) for(U l:pos->second) pair(l,h,2);
            };
            up_to(free,0,cap-1,scan);
        }
    }
    void run() {
        Interpolate all(D);
        auto full=quotient(all.trades,D);
        std::map<Trade,W> used;
        if(D==4) for(auto t:all.trades) used[t]=1;
        else used=full;
        std::map<int,std::array<W,3>> summary;
        for(auto t:all.trades) ++summary[bits(t.first|t.second)][0];
        for(auto [t,w]:full) ++summary[bits(t.first|t.second)][1];
        for(auto [t,w]:used) ++summary[bits(t.first|t.second)][2];
        std::cout<<"changed unordered orbits scored_trades\n";
        for(auto [v,count]:summary) std::cout<<v<<' '<<count[0]<<' '<<count[1]<<' '<<count[2]<<'\n';
        std::cout.flush();
        int done=0;
        for(auto [t,w]:used) {
            W before=calls;
            test(t,2*w);
            ++done;
            if(D==5)
                std::cerr<<"trades "<<done<<" of "<<used.size()<<" v "<<bits(t.first|t.second)
                         <<" pairs "<<(calls-before)<<" total "<<calls<<'\n';
        }
        std::cout<<"rows";
        if(D==4) std::cout<<" strict";
        std::cout<<" matched gap benefit disjoint gap_disjoint benefit_disjoint unique_disjoint max_gap max_benefit_gap max_penalty max_joint_penalty";
        if(D==4) std::cout<<" product_diff square_diff both both_and_value_gap";
        std::cout<<'\n';
        for(int n=(D==4?6:10);n<=(D==4?28:18);++n) {
            auto& a=data[n];
            std::cout<<n;
            if(D==4) std::cout<<' '<<a.strict;
            std::cout<<' '<<a.matched<<' '<<a.unequal<<' '<<a.benefit
                     <<' '<<a.disjoint<<' '<<a.both<<' '<<a.all<<' '<<a.unique
                     <<' '<<a.maxgap<<' '<<a.maxbenefit<<' '<<a.maxpenalty<<' '<<a.jointpenalty;
            if(D==4) std::cout<<' '<<a.entropy<<' '<<a.squares<<' '<<a.uncertainty<<' '<<a.three;
            std::cout<<'\n';
        }
        if(D==4) std::cout<<"changes numerator denominator delta_square pairs\n";
        for(auto [key,count]:ratios) {
            auto [n,num,den,diff]=key;
            std::cout<<n<<' '<<num<<' '<<den<<' '<<diff<<' '<<count<<'\n';
        }
        std::cout<<"evaluated "<<calls<<'\n';
    }
};
int main(int argc,char** argv) {
    check(argc==2,"specify 5 or 6");
    if(std::string(argv[1])=="5") Audit<4>().run();
    else if(std::string(argv[1])=="6") Audit<5>().run();
    else check(false,"specify 5 or 6");
}
