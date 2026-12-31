"""Independent exact check: every LP optimum sits on a law with at most three nonzero count cells."""
from fractions import Fraction as F; from itertools import combinations; import csv
def exact(n,p,rho):
    m=[F(1),n*p,n*(n-1)*(p*p+rho*p*(1-p))]; vals=[]
    for a,b,c in combinations(range(n+1),3):
        # factorial-moment system solved by Lagrange weights on k: E[k^2]
        e1=m[1]; e2=m[2]+m[1]
        w=lambda x,y,z:(e2-(y+z)*e1+y*z)/F((x-y)*(x-z))
        u=(w(a,b,c),w(b,a,c),w(c,a,b))
        if min(u)>=0: vals.append(sum(q for q,k in zip(u,(a,b,c)) if 2*k>n))
    return min(vals),max(vals)
rows=list(csv.DictReader(open("bounds.csv"))); worst=0
for r in rows:
    lo,hi=exact(int(r["n"]),F(r["p"]).limit_denominator(100),F(r["rho"]).limit_denominator(100))
    worst=max(worst,abs(float(lo)-float(r["lo"])),abs(float(hi)-float(r["hi"])))
print(len(rows),"cells, largest difference LP vs exact:",worst)
