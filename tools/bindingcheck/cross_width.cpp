// Independent filter, using the alternative 6-test search of tools/sixlast.
// Exact characterizations via competitors rather than positive-cell singleton counts.
#define main sixlast_only
#include "../../tools/sixlast/exhaust.cpp"
#undef main
#include <cassert>

using Hist = std::array<unsigned long long, 10>;
std::array<Hist,3> tab{};
W affordable{}, triples{}, completion{};

void init() {
  for(int h=0;h<64;++h){
    W bit = W(1)<<h;
    int order=count(h);
    if(order<=3) affordable|=bit;
    if(order==3) triples|=bit;
    if(order==3 && (h&32)) completion|=bit;
  }
}

// Flag of u on query set h holds iff h meets every u-v separation set.
W good[64];  // good[d] is the bit vector of tests that meet separation set d.
void hitsets(){
  for(int d=0;d<64;++d) {
    good[d]=0;
    for(int h=1;h<64;++h) if(h&d) good[d]|=W(1)<<h;
  }
}

struct RowReports {
  W h[32]{};
  int n=0;
  explicit RowReports(W w){
    for(W rem=w&cuts[5];rem;rem&=rem-1) {
      int u=__builtin_ctzll(rem);
      W flags=~W(0);
      for(W peers=w^(W(1)<<u);peers;peers&=peers-1) flags &= good[u^__builtin_ctzll(peers)];
      h[n++]=flags;
    }
  }
  bool joint(const RowReports& b, W mask) const {
    assert(n==b.n);
    W first[32],second[32];
    for(int i=0;i<n;++i) { first[i]=h[i]&mask; second[i]=b.h[i]&mask; }
    std::sort(first,first+n);
    std::sort(second,second+n);
    return std::equal(first,first+n,second);
  }
  bool marginal(const RowReports& b, int sz) const {
    assert(n==b.n);
    for(int h=32;h<64;++h) if(count(h)==sz){
      int difference=0;
      for(int i=0;i<n;++i)
        difference += int((this->h[i]>>h)&1)-int((b.h[i]>>h)&1);
      if(difference) return false;
    }
    return true;
  }
};

void record(M d,W a,W b){
  auto [x,y]=scores(d);
  if(x==y) return;
  int bestX=*std::max_element(x.begin(),x.end()), bestY=*std::max_element(y.begin(),y.end());
  bool shared=false;
  for(int j=0;j<6;++j) shared|=(x[j]==bestX && y[j]==bestY);
  W l=a|both(d,d),r=b|both(d,d);
  int n=count(l);
  RowReports s(l),t(r);
  Hist delta{};
  delta[0]=1;
  if(s.marginal(t,3)){
    delta[1]=1;
    delta[2]=s.joint(t,completion);
    delta[3]=s.joint(t,triples);
    delta[4]=s.joint(t,affordable);
    delta[5]=s.marginal(t,4);
    delta[6]=s.joint(t,~W(0));
    delta[n<24?7:n==24?8:9]=1;
  }
  for(int j=0;j<10;++j){
    tab[0][j]+=delta[j];
    if(bestX!=bestY)tab[1][j]+=delta[j];
    if(!shared)tab[2][j]+=delta[j];
  }
}
int main(){
  init();
  hitsets();
  int patterns=0;
  M f0,f1,g0,g1;
  W coverage=0,profiles=0,alignments=0;
  while(std::cin>>f0>>f1>>g0>>g1){
    ++patterns;
    M extra=~(f0|f1|g0|g1);
    W a=both(f0|g0,f1|g1), b=both(f1|g0,f0|g1);
    Restrictions rules(f0|f1,g0|g1);
    Profiles run(a,b);
    build(a,b);
    for(M d=extra;;d=(d-1)&extra){
      ++coverage;
      if(run.accepts(d)){
        ++profiles;
        if(rules.accepts(d)){
          ++alignments;
          record(d,a,b);
        }
      }
      if(!d)break;
    }
    std::cerr<<patterns<<" "<<coverage<<" "<<alignments<<std::endl;
  }
  assert(patterns==21);
  std::cout<<coverage<<" "<<profiles<<" "<<alignments<<"\n";
  for(auto h:tab){
    for(auto t:h) std::cout<<t<<" ";
    std::cout<<"\n";
  }
}
