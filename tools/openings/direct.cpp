// Independent full-cube verifier. Input lines k changed N followed by two supports.
#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <vector>

void check(bool ok) {
    if (!ok) {
        std::cerr<<"check failed\n";
        std::exit(2);
    }
}

int main(){
    int k,changed,n;
    while(std::cin>>k>>changed>>n){
        int m=k+3;
        check(k>=2 && m<=16 && changed>=0 && changed<m && n>1 && n<(1<<m));
        std::array<std::vector<unsigned char>,2> in;
        std::array<std::vector<int>,2> old;
        for(int a:{0,1}){
            in[a].resize(1<<m);
            old[a].resize(1<<m);
            for(int i=0;i<n;i++){
                int w=0;
                check(bool(std::cin>>w) && w>=0 && w<(1<<m) && !in[a][w]);
                ++in[a][w];
                ++old[a][w&~(1<<changed)];
            }
        }
        check(old[0]==old[1] && *std::max_element(old[0].begin(),old[0].end())==2);
        int p[17]={1};
        for(int i=0;i<m;i++)p[i+1]=3*p[i];
        struct State { unsigned short count[2], loss[2]; };
        std::vector<State> cells(p[m]);
        std::vector<std::array<int,5>> profiles(1<<m);
        std::vector<std::array<int,2>> fixed(1<<m);
        for(int s=0;s<p[m];s++){
            auto &here=cells[s];
            int word=0,free=0,sc=s;
            for(int j=0;j<m;j++){
                int v=sc%3;
                if(v==2)free|=1<<j;
                if(v==1)word|=1<<j;
                sc/=3;
            }
            int d=__builtin_popcount(unsigned(free));
            if(!d){
                for(int a:{0,1}) here.count[a]=in[a][word];
            }else{
                int b=p[__builtin_ctz(unsigned(free))];
                for(int a:{0,1})here.count[a]=cells[s-b].count[a]+cells[s-2*b].count[a];
            }
            if(d>=3)check(here.count[0]==here.count[1]);
            else{
                ++profiles[free][here.count[0]];
                --profiles[free][here.count[1]];
            }
            for(int a:{0,1}){
                int v=here.count[a];
                int best=v<=1?0:v;
                if(d==2)fixed[free][a]+=best;
                if(d>2){
                    for(int left=free;left && best;left&=left-1){
                        int b=p[__builtin_ctz(unsigned(left))];
                        best=std::min(best,cells[s-b].loss[a]+cells[s-2*b].loss[a]);
                    }
                }
                here.loss[a]=static_cast<unsigned short>(best);
            }
        }
        int batch=n;
        for(int i=0;i<(1<<m);i++){
            check(profiles[i]==std::array<int,5>{});
            check(fixed[i][0]==fixed[i][1]);
            if(__builtin_popcount(unsigned(i))==2)batch=std::min(batch,fixed[i][0]);
        }
        const int root=p[m]-1;
        std::cout<<k<<" "<<n<<" "<<batch;
        for(int a:{0,1}){
            int best=n;
            for(int j=0;j<m;j++){
                int v=cells[root-p[j]].loss[a]+cells[root-2*p[j]].loss[a];
                best=std::min(best,v);
                std::cout<<" "<<v;
            }
            check(best==cells[root].loss[a]);
        }
        std::cout<<std::endl;
    }
}
