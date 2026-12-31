"""Bounds on majority accuracy from marginal accuracy p and pairwise correlation rho.
finite: any exchangeable law on n votes (LP over the count law).
mixture: only laws that are a conditionally-iid mixture (LP over a theta grid)."""
import numpy as np, csv
from scipy.optimize import linprog
from scipy.stats import binom, betabinom
def bounds(n,p,rho,kind,G=2001):
    e2=n*(n-1)*(p*p+rho*p*(1-p)); k=np.arange(n+1); maj=(k>n/2).astype(float)
    if kind=="finite": A=np.array([np.ones(n+1),k,k*(k-1)]); b=[1,n*p,e2]; c=maj
    else:
        th=np.linspace(0,1,G); A=np.array([np.ones(G),th,th*th]); b=[1,p,e2/(n*(n-1))]; c=binom.sf(n//2,n,th)
    r=[linprog(s*c,A_eq=A,b_eq=b,bounds=(0,None),method="highs") for s in (1,-1)]
    return (r[0].fun,-r[1].fun) if all(x.status==0 for x in r) else None
if __name__=="__main__":
    print("check n=3 p=.8 rho=.5", bounds(3,.8,.5,"finite"))
    rows=[]
    for n in (3,5,7,9,11):
        for p in np.round(np.arange(.55,.96,.05),2):
            for rho in np.round(np.arange(.05,.96,.05),2):
                f=bounds(n,p,rho,"finite"); m=bounds(n,p,rho,"mixture")
                s=p*(1-rho)/rho; t=(1-p)*(1-rho)/rho
                bb=betabinom.sf(n//2,n,s,t); rows.append([n,p,rho,*f,*m,bb])
    with open("bounds.csv","w",newline="") as h: w=csv.writer(h); w.writerow("n p rho lo hi mix_lo mix_hi betabinom".split()); w.writerows(rows)
    a=np.array(rows); e=1e-6
    for n in (3,5,7,9,11):
        q=a[a[:,0]==n]; W=q[:,4]-q[:,3]; M=q[:,6]-q[:,5]
        amb=(q[:,3]<q[:,1]-e)&(q[:,4]>q[:,1]+e); ambm=(q[:,5]<q[:,1]-e)&(q[:,6]>q[:,1]+e)
        print(n,len(q),"median width %.3f max %.3f | mixture %.3f max %.3f | ambiguous vs single %d | mixture %d | bb in finite %s | always helps %d never %d"%(np.median(W),W.max(),np.median(M),M.max(),amb.sum(),ambm.sum(),bool(((q[:,7]>q[:,3]-1e-4)&(q[:,7]<q[:,4]+1e-4)).all()),(q[:,3]>=q[:,1]-e).sum(),(q[:,4]<=q[:,1]+e).sum()))
    for n in (3,5,7,9,11):
        print(n,"p=.8 rho=.5",[round(x,4) for x in (*bounds(n,.8,.5,"finite"),*bounds(n,.8,.5,"mixture"))], "rho=.2",[round(x,4) for x in (*bounds(n,.8,.2,"finite"),*bounds(n,.8,.2,"mixture"))])
