import statistics as s
from restorebench import trial
print("memories,filter_checked_ms,barrier_full_ms")
for n in (60,600,6000):
    r = {c: s.median(trial((i,"none",c,n))["ms"] for i in range(5)) for c in ("ext_filter_checked","barrier_full")}
    print(n, round(r["ext_filter_checked"],2), round(r["barrier_full"],1))
