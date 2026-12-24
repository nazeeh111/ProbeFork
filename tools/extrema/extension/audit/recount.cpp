// Independent 24-row check. Represent candidate supports as explicit words.
// First choose the two odd satellites, then the two even ones, then choose
// occupied extensions in the ordinary two-bit alphabet at each of six sites.
// Count projected cells directly, optimize on sets of live row identities.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

using Arms = std::array<std::array<unsigned,26>,2>;
using Vector = std::array<int,7>;
static int size(unsigned mask) { return __builtin_popcount(mask); }
static unsigned low(unsigned mask) { return mask & -mask; }
static unsigned index_of(unsigned mask) { return __builtin_ctz(mask); }
static int optimum(const Vector& v) { return *std::max_element(v.begin(),v.end()); }

class Game {
    std::array<unsigned,7> yes{};
    unsigned full;
    int solve(unsigned rows, unsigned left, int budget) const {
        int n=size(rows);
        if (n<=budget+1) return n; // <=n-1 splits suffice by distinctness
        if (!budget) return 0;
        int best=0;
        for (unsigned choices=left; choices; choices-=low(choices)) {
            unsigned a=low(choices);
            unsigned y=rows & yes[index_of(a)];
            if (y && y!=rows) {
                int score=solve(y,left-a,budget-1)+solve(rows-y,left-a,budget-1);
                if (score==n) return n;
                best=std::max(best,score);
            }
        }
        return best;
    }
public:
    Game(const std::array<unsigned,26>& words, int n) : full((1u<<n)-1) {
        for (int i=0; i<n; ++i)
            for (unsigned j=words[i]; j; j-=low(j)) yes[index_of(j)] |= 1u<<i;
    }
    Vector roots() const {
        Vector v{};
        for (int i=0;i<7;++i) {
            unsigned left=127-(1u<<i);
            v[i]=solve(yes[i],left,4)+solve(full-yes[i],left,4);
        }
        return v;
    }
};

static int mask_value(const std::array<unsigned,26>& w, int n, int m) {
    int cells[128]={};
    for (int i=0;i<n;++i) ++cells[w[i]&m];
    int z=0;
    for (int ct: cells) z+=ct==1;
    return z;
}

static bool law_equal(const Arms& arms, int n, int m) {
    int diff[128]={};
    for (int i=0;i<n;++i) {
        ++diff[arms[0][i]&m];
        --diff[arms[1][i]&m];
    }
    for (int c: diff) if (c) return false;
    return true;
}

static bool profile_equal(const Arms& arms, int n, int m) {
    // A subset of five or six coordinates has cells of size at most four.
    // Record the number of cells reaching size j at least once for each j.
    std::uint8_t c[2][128]{};
    int diff[5]={};
    for (int i=0;i<n;++i) {
        ++diff[++c[0][arms[0][i]&m]];
        --diff[++c[1][arms[1][i]&m]];
    }
    return !diff[2] && !diff[3] && !diff[4] && !diff[1];
}

struct Counts {
    long long all=0, refined=0, matched=0, roots=0, gaps=0;
};

struct Shape {
    std::array<unsigned,6> at;
};
static std::vector<Shape> shapes() {
    std::vector<Shape> result;
    std::vector<unsigned> odds, evens;
    for (unsigned i=1;i<32;++i) if(i!=16) {
        if (size(i)%2) odds.push_back(i);
        else evens.push_back(i);
    }
    for (unsigned odd_double: odds) for (unsigned odd_single: odds)
      for (unsigned i: evens) for (unsigned j: evens) if (i<j) {
          if ((low(odd_double)|low(odd_single)|low(i)|low(j))==15)
              result.push_back({{0,odd_double,16,odd_single,i,j}});
      }
    return result;
}

struct Layout {
    Arms rows{};
    std::array<unsigned,32> prescribed{};
    Counts& total;
    std::vector<int> masks, old;
    Layout(int a,int b,Counts& summary) : total(summary) {
        int index[2]{};
        for (unsigned x=0; x<32; ++x) {
            unsigned y=((x&a)!=0)+2*((x&b)!=0);
            prescribed[x]=y;
            int t=size(x)%2;
            rows[t][index[t]++]=x+32*y;
        }
        for (int m=0;m<=127;++m) {
            if (size(m)<=4) assert(law_equal(rows,16,m));
            if (size(m)==6 && law_equal(rows,16,m)) old.push_back(m);
            if (size(m)==5 || size(m)==6) masks.push_back(m);
        }
        assert(!old.empty());
    }
    bool refines() const {
        // Old responses have identical laws. Check noninjectivity on one side.
        for (int mask: old) {
            std::uint8_t used[128]{};
            for (int i=0;i<24;++i) if (used[rows[0][i]&mask]++) return true;
        }
        return false;
    }
    void check() {
        ++total.all;
        if (!refines()) return;
        ++total.refined;
        for (int m: masks) if (!profile_equal(rows,24,m)) return;
        ++total.matched;
        auto x=Game(rows[0],24).roots();
        auto y=Game(rows[1],24).roots();
        total.roots+=x!=y;
        total.gaps+=optimum(x)!=optimum(y);
    }
    void extend(const Shape& shape, int site=0,int pos=16) {
        if (site==6) {
            assert(pos==24);
            check();
            return;
        }
        unsigned x=shape.at[site];
        unsigned allowed=15u-(1u<<prescribed[x]);
        for (unsigned possible=allowed; possible; possible=(possible-1)&allowed) {
            if (size(possible)!=(site<2 ? 2 : 1)) continue;
            int i=pos;
            for (unsigned t=possible;t;t-=low(t)) {
                rows[0][i]=rows[1][i]=x+32*index_of(t);
                ++i;
            }
            extend(shape,site+1,i);
        }
    }
    void positive() {
        int pos=16;
        for (int x: {32,64,33,65,34,66,76,44,112,20}) {
            rows[0][pos]=rows[1][pos]=x;
            ++pos;
        }
        int fixed[2]{};
        for (int m=0; m<128; ++m) {
            if (size(m)<=4) assert(law_equal(rows,26,m));
            else assert(profile_equal(rows,26,m));
            if (size(m)==5) for (int t: {0,1}) {
                fixed[t]=std::max(fixed[t],mask_value(rows[t],26,m));
            }
        }
        assert(law_equal(rows,26,126));
        assert(mask_value(rows[0],26,126)<26 && mask_value(rows[1],26,126)<26);
        for (int t: {0,1}) {
            assert(mask_value(rows[t],26,127)==26);
            auto v=Game(rows[t],26).roots();
            std::cout << "N=26 arm " << t << " forced";
            for (int x: v) std::cout << " " << x;
            std::cout << " fixed " << fixed[t] << std::endl;
            assert(optimum(v)==23-t && fixed[t]==22);
        }
    }
};

int main() {
    Counts all{};
    Layout(4,4,all).positive();
    auto sites=shapes();
    std::cout << "Shapes " << sites.size() << std::endl;
    std::cout << "Masks for spare tests, cumulative shapes with rows, refined, matched, different roots vector, different optima" << std::endl;
    for (int a: {0,1,2,4,8,16}) for (int b: {0,1,2,4,8,16}) if (a<=b) {
        Layout model(a,b,all);
        for (auto &s: sites) model.extend(s);
        std::cout << a << " " << b << " " << all.all << " " << all.refined << " " << all.matched
                  << " " << all.roots << " " << all.gaps << std::endl;
    }
    assert(sites.size()==768 && all.all==11757312 && all.refined==10453554);
    assert(all.matched==475643 && !all.roots && !all.gaps);
}
