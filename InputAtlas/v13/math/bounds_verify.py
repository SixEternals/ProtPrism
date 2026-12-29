"""Offline certificate verification. Needs only bounds_pairs.csv, mpmath, numpy."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import math,csv
import mpmath as mp
import numpy as np
root=Path(__file__).resolve().parent
def orbit(d,S):
    return {tuple(sorted(min(r*a%(4*d),-r*a%(4*d)) for r in S)) for a in range(1,2*d,2)}
I=mp.iv
I.dps=60
def weights(d):
    return [[I.sqrt(2)/(2*d)*I.cos(I.pi*(2*i+1)*r/(4*d)) for i in range(d)] for r in range(1,2*d,2)]
def check(s,h):
    z=sum(w if (s>>i)&1 else -w for i,w in enumerate(h))
    f=np.float16(float(z.mid))
    val=I.mpf(float(f))
    lo=(val+I.mpf(float(np.nextafter(f,np.float16(-np.inf)))))/2
    hi=(val+I.mpf(float(np.nextafter(f,np.float16(np.inf)))))/2
    assert z>lo and z<hi and f!=0
    return float(f).hex()
with open(root/"bounds_pairs.csv") as f:
    rows=list(csv.DictReader(f))
for d,k in ((16,2),(32,3)):
    h=weights(d)
    allsets=set(combinations(range(1,2*d,2),k))
    covered=set()
    for row in rows:
        if int(row["d"])!=d:continue
        S=tuple(int(row[f"k{i+1}"]) for i in range(k))
        x,y=int(row["x"]),int(row["y"])
        assert 0<=x<1<<d and 0<=y<1<<d and x!=y
        for r in S:
            assert check(x,h[r//2])==check(y,h[r//2])
        O=orbit(d,S)
        assert O<=allsets and covered.isdisjoint(O)
        covered.update(O)
    print(d,len(covered),len(allsets),sorted({min(orbit(d,S)) for S in allsets-covered}))
    if d==32:assert covered==allsets
with (root/"bounds_groups.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["bits","d","step","number_of_in_range_encodings_upper","counting_bound","certified_bound"])
    for b,e in ((64,11),(32,8),(16,5)):
        a=0;c=0
        for d in (64,32,16,8,4,2,1):
            # Positive encodings up to 0.5 include zero. Count both signed zeros.
            M=2*((2**(e-1)-2)*2**(b-e-1)+1)
            n=next(n for n in range(1,d+1) if M**n>=2**d)
            m=max(n,4 if b==16 and d==32 else 0)
            a+=n;c+=m
            w.writerow([b,d,64//d,M,n,m])
        print(b,a,c)
