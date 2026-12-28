import pandas as pd, math
from restorebench import CONDITIONS, FAULTS
d = pd.read_csv("results.csv")
g = d.groupby(["fault","cond"])
def tab(col): return (g[col].mean()*100).unstack()[CONDITIONS].loc[FAULTS].round(1)
print("LEAK % (any route)\n", tab("leaked").to_string())
print("\nQUARANTINE %\n", tab("quarantined").to_string())
print("\nSUMMARY FACTS KEPT % (released restores)\n", tab("summ_kept").to_string())
print("\nBASE FACTS KEPT %\n", tab("base_kept").to_string())
def wilson(k,n,z=1.96):
    p=k/n; c=(p+z*z/2/n)/(1+z*z/n); h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n); return round(100*max(0,c-h),1),round(100*min(1,c+h),1)
print("\nCI for 0 and n of n:", wilson(0,g.size().iloc[0]), wilson(g.size().iloc[0],g.size().iloc[0]))
print("\nmedian ms\n", d[d.fault=="none"].groupby("cond").ms.median()[CONDITIONS].round(2).to_string())
