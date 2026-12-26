// Independent ternary state recursion for one known device or two possible devices.
// No package or study code. Unknown test=0, purchased answer=1+reading.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Node {
    std::uint16_t n[2]{}, solved{};
    std::uint32_t cost{};
};

int main() {
    std::string name;
    int m, h, n, arms;
    while (std::cin >> name >> m >> h >> n >> arms) {
        if (arms < 1 || arms > 2 || m<1 || m>15 || n<1 || n>32000 || h<1 || h>m)
            throw std::invalid_argument("shape");
        std::array<int,16> p{};
        p[0]=1;
        for (int i=0;i<m;++i) p[i+1]=3*p[i];
        std::vector<Node> nodes(p[m]);
        for (int k=0;k<arms;++k) {
            for (int i=0;i<n;++i) {
                int x=-1, at=0;
                if (!(std::cin>>x) || x<0 || x >= 1<<m) throw std::invalid_argument("word");
                for (int j=0;j<m;++j) at += (1+((x>>j)&1))*p[j];
                if (nodes[at].n[k]++) throw std::invalid_argument("duplicate");
            }
        }
        int history=0;
        std::array<Node,15> q{};
        for (int pos=p[m]-1;pos>=0;--pos) {
            Node &cell=nodes[pos];
            int depth=m, label=pos;
            std::array<int,15> orders;
            int selectable=0;
            for (int j=0;j<m;++j) {
                if (!(label%3)) {
                    --depth;
                    orders[selectable++]=j;
                }
                label/=3;
            }
            if (selectable) {
                const int off=p[orders[0]];
                for (int k=0;k<arms;++k)
                    cell.n[k]=nodes[pos+off].n[k]+nodes[pos+2*off].n[k];
            }
            if (depth>h) continue;
            const int pop=cell.n[0]+cell.n[1];
            if (!pop) continue;
            // The eventual reader knows the instrument. It charges the whole
            // surviving mass for any further test.
            cell.solved=(cell.n[0]==1)+(cell.n[1]==1);
            if (depth==h) continue;
            ++history;
            for (int a=0;a<selectable;++a) {
                const int j=orders[a],d=p[j];
                const Node &left=nodes[pos+d], &right=nodes[pos+2*d];
                const unsigned s=left.solved+right.solved;
                const unsigned c=pop+left.cost+right.cost;
                if (s>cell.solved || (s==cell.solved && c<cell.cost)) {
                    cell.solved=s; cell.cost=c;
                }
                if (!pos) {q[j].solved=s; q[j].cost=c;}
            }
        }
        const Node &best=nodes[0];
        if (best.n[0]!=n || best.n[1]!=n*(arms-1)) throw std::logic_error("mass");
        std::cout << name << " " << history << " " << best.solved << " " << best.cost;
        for(int j=0;j<m;++j) std::cout << " " << q[j].solved << " " << q[j].cost;
        std::cout << std::endl;
    }
}
