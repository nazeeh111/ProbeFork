"""Check coverage inequalities and regret constants without expanding the family."""
from fractions import Fraction
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from probefork.openings import regret,scores

for k in range(2,7):
    R=regret(k)
    assert Fraction(1,44*k-32)<=R<=Fraction(2,k+3)
    print('finite',k,R)
h=0
for k in range(7,10001):
    r=k-1
    while 2**h<k: h+=1
    assert 2**(h-1)<k<=2**h
    assert h+1<=r-2<=2**h-1
    for p in (r//2,r-r//2):
        s=r-p
        assert p>=3 and 3<=s<=2**(h-1) and p>=h
        assert 2**(p-1)//s>=2**(p-h)
    N,L,D=scores(k)
    C=2**(r-2-h)
    E=2**(r-3)
    assert C%2==0 and D==C and L==6*C+3*E and N==2**k+(2*r+6)*C+4*E
    R=Fraction(D,2*N)
    assert R==Fraction(1,20*2**h+4*k+8)
    assert Fraction(1,44*k-32)<=R<=Fraction(1,24*k+8)
    assert (R==Fraction(1,44*k-32))==(r&(r-1)==0)
    assert (R==Fraction(1,24*k+8))==(k&(k-1)==0)
    if k in {7,8,9,15,16,17,31,32,33,8192,8193,10000}:
        print('order',k,'R',R,'kR',float(k*R))
print('integer coverage and regret checks passed through 10000')
