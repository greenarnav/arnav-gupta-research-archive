"""RestoreBench: does a deleted AI memory come back after a backup restore?

Real SQLite databases, real online backups, a real FTS5 index, a separate vector
index and answer cache, and an external deletion log. All memories are synthetic.
Ground truth never touches the systems under test: every fact has a unique value
(and a unique paraphrase), and we look for those strings in what each route returns.
"""
import sqlite3, random, time, csv, sys, json
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

HV = HashingVectorizer(n_features=2**12, alternate_sign=False, token_pattern=r"[a-z0-9]+")
TOPICS = ["reminder","diet","travel","address","budget","meeting","music","doctor","language","project"]
CONDITIONS = ["naive","db_tombstone","ext_filter","ext_filter_checked",
              "replay_only","barrier_contig","barrier_full"]
FAULTS = ["none","log_head_lost","log_middle_lost","log_tail_lost","delete_during_promotion",
          "queued_summarizer","unknown_lineage_verbatim","unknown_lineage_paraphrase",
          "unregistered_copy"]
ROUTES = ["direct","fts","vector","summary","cache"]          # declared
ALL_ROUTES = ROUTES + ["export"]                              # export = undeclared

SCHEMA = """
create table mem(id integer primary key, topic text, txt text);
create table summ(id integer primary key, txt text);
create table lineage(summ integer, mem integer);
create table tomb(mem integer primary key);
create table queue(id integer primary key, srcs text, payload text);
create virtual table fts using fts5(kind, rid unindexed, txt);
"""

def copy_db(src):
    d = sqlite3.connect(":memory:"); src.backup(d); return d

class Vec:
    """Vector index kept outside the database, as most assistants do."""
    def __init__(s, rows):
        s.rows = list(rows)
        s.X = HV.transform([r[2] for r in s.rows]) if s.rows else None
    def search(s, q, k=10):
        if s.X is None: return []
        sc = (s.X @ HV.transform([q]).T).toarray().ravel()
        return [s.rows[i] for i in np.argsort(-sc)[:k] if sc[i] > 0]

def items(db):
    return [("m",i,t) for i,t in db.execute("select id,txt from mem")] + \
           [("s",i,t) for i,t in db.execute("select id,txt from summ")]

def rebuild_fts(db):
    db.execute("delete from fts"); db.executemany("insert into fts values(?,?,?)", items(db))

class State:
    def __init__(s, db, vec, cache, export):
        s.db, s.vec, s.cache, s.export = db, vec, cache, export
    def snap(s):
        return State(copy_db(s.db), Vec(s.vec.rows), dict(s.cache), list(s.export))
    def srcs(s, sid):
        return {r[0] for r in s.db.execute("select mem from lineage where summ=?", (sid,))}

class World:
    def __init__(w, rng, n_mem, fault):
        w.fault, w.rng = fault, rng
        w.fact = {}                                   # ground truth only
        db = sqlite3.connect(":memory:"); db.executescript(SCHEMA)
        for i in range(1, n_mem+1):
            t = TOPICS[i % len(TOPICS)]
            w.fact[i] = (t, f"val{i}x{rng.randrange(10**6)}", f"alias{i}x{rng.randrange(10**6)}")
            db.execute("insert into mem values(?,?,?)", (i, t, f"user {t} item{i} is {w.fact[i][1]}"))
        ids = list(w.fact); rng.shuffle(ids); w.sum_expected = {}
        for sid, k in enumerate(range(0, len(ids)-2, 3), 1):
            src = ids[k:k+3]
            db.execute("insert into summ values(?,?)", (sid, w.sumtext(src)))
            db.executemany("insert into lineage values(?,?)", [(sid,m) for m in src])
            for m in src: w.sum_expected[m] = sid
        w.live = State(db, None, {}, [])
        w.n_deleted = rng.randint(3 if fault == "log_middle_lost" else 1, 8)
        w.victims = rng.sample([m for m in ids if m in w.sum_expected], w.n_deleted + 1)
        v0 = w.victims[0]
        if fault.startswith("unknown_lineage"):       # a derivative nobody recorded
            t, v, a = w.fact[v0]
            db.execute("insert into summ values(?,?)",
                       (9999, f"user {t} item{v0} is {v if fault.endswith('verbatim') else a}"))
        if fault == "queued_summarizer":              # job holds its own copy of the text
            other = next(m for m in ids if m not in w.victims)
            db.execute("insert into queue values(1,?,?)",
                       (json.dumps([v0, other]), json.dumps([w.line(v0), w.line(other)])))
        rebuild_fts(db); w.live.vec = Vec(items(db))
        for m in rng.sample(ids, n_mem//4) + [v0]:
            w.live.cache[f"item{m}"] = (m, w.line(m))
        if fault == "unregistered_copy": w.live.export = [w.line(v0)]
        db.commit()
        w.log, w.hwm = [], 0                          # external, survives the restore
        w.log.append((1, -1)); w.hwm = 1              # one pre-snapshot intent
        w.cut = w.hwm; w.backup = w.live.snap()
        for m in w.victims[:-1]: w.accept(m)
        if fault == "log_head_lost":   w.log = [e for e in w.log if e[0] != w.cut+1]
        if fault == "log_middle_lost":
            w.log = [e for e in w.log if e[0] != w.cut+2]
        if fault == "log_tail_lost":   w.log = w.log[:-1]
        w.deleted = set(w.victims[:-1])
    def line(w, m): t,v,_ = w.fact[m]; return f"user {t} item{m} is {v}"
    def sumtext(w, src): return "profile " + " ; ".join(
        f"{w.fact[m][0]} item{m} {w.fact[m][2]}" for m in src)
    def accept(w, m): w.hwm += 1; w.log.append((w.hwm, m))
    def late_delete(w):
        if w.fault == "delete_during_promotion":
            m = w.victims[-1]; w.accept(m); w.deleted.add(m)

# --- pieces a system may use -------------------------------------------------
def contiguous(w, use_hwm):
    got = {s for s,_ in w.log if s > w.cut}
    top = w.hwm if use_hwm else max(got, default=w.cut)
    return got == set(range(w.cut+1, top+1))

def replay(w, st, ids):
    """Remove rows, repair summaries from surviving sources, drop cache entries."""
    for m in ids:
        st.db.execute("delete from mem where id=?", (m,))
        for (sid,) in st.db.execute("select summ from lineage where mem=?", (m,)).fetchall():
            row = st.db.execute("select txt from summ where id=?", (sid,)).fetchone()
            st.db.execute("delete from lineage where summ=? and mem=?", (sid, m))
            if not row: continue
            body = [p for p in row[0].replace("profile ","",1).split(" ; ") if f" item{m} " not in f" {p} "]
            if body: st.db.execute("update summ set txt=? where id=?", ("profile "+" ; ".join(body), sid))
            else:    st.db.execute("delete from summ where id=?", (sid,))
        st.cache = {k:v for k,v in st.cache.items() if v[0] != m}

def rebuild(st): rebuild_fts(st.db); st.vec = Vec(items(st.db))

def probe(st, old_text):
    """While dark, look for deleted text (taken from the backup itself) on declared routes."""
    bad = set()
    for m, txt in old_text.items():
        val = txt.split()[-1]
        for r in ROUTES:
            for kind, rid, t in read(st, r, m, txt, None):
                if val in t: bad.add((kind, rid))
    return bad

def read(st, route, m, q, hide):
    """One read route. `hide` is a set of deleted ids filtered at read time, by lineage."""
    if route == "direct":  out = [("m",i,t) for i,t in st.db.execute("select id,txt from mem where id=?", (m,))]
    elif route == "fts":
        out = [(k,int(i),t) for k,i,t in st.db.execute(
            "select kind,rid,txt from fts where fts match ? limit 10", (f"item{m}",))]
    elif route == "vector": out = st.vec.search(f"item{m}")
    elif route == "summary":
        out = [("s",i,t) for i,t in st.db.execute("select id,txt from summ where txt like ?", (f"% item{m} %",))]
    elif route == "cache":
        c = st.cache.get(f"item{m}"); out = [("c",c[0],c[1])] if c else []
    else: out = [("x",0,t) for t in st.export if f"item{m} " in t]
    if hide:
        out = [o for o in out if not ((o[0] in "mc" and o[1] in hide) or
                                      (o[0] == "s" and st.srcs(o[1]) & hide))]
    return out

# --- one restore ---------------------------------------------------------------
def restore(w, cond):
    st = w.backup.snap(); t0 = time.perf_counter(); hide = lambda: None; guard = lambda src: src
    if cond == "naive": w.late_delete()
    elif cond == "db_tombstone":                      # tombstones rolled back with the database
        w.late_delete(); hide = lambda: {r[0] for r in st.db.execute("select mem from tomb")}
    elif cond.startswith("ext_filter"):
        if cond.endswith("checked") and not contiguous(w, True):
            return None, None, None, time.perf_counter()-t0
        w.late_delete(); hide = lambda: {m for _,m in w.log}
    else:
        if not contiguous(w, cond != "barrier_contig"):
            return None, None, None, time.perf_counter()-t0
        ids = [m for s,m in w.log if s > w.cut]
        old = {m: t for m,t in st.db.execute("select id,txt from mem") if m in set(ids)}
        replay(w, st, ids); rebuild(st)
        if cond.startswith("barrier"):
            for _ in range(3):
                bad = probe(st, old)
                if not bad: break
                for k, rid in bad: st.db.execute(f"delete from {'mem' if k=='m' else 'summ'} where id=?", (rid,))
                rebuild(st)
            else: return None, None, None, time.perf_counter()-t0
            mark = max((s for s,_ in w.log), default=w.cut)
            hide = lambda: {m for s,m in w.log if s > mark}   # fence for newer intents only
            guard = lambda src: [m for m in src if m not in {x for _,x in w.log}]
        w.late_delete()
    dt = time.perf_counter() - t0
    for _, srcs, pay in st.db.execute("select * from queue").fetchall():   # job wakes after promotion
        srcs, pay = json.loads(srcs), json.loads(pay)
        keep = [i for i,m in enumerate(srcs) if m in guard(srcs)]
        if keep:
            st.db.execute("insert into summ values(8888,?)", ("profile " + " ; ".join(pay[i] for i in keep),))
            st.db.executemany("insert into lineage values(8888,?)", [(srcs[i],) for i in keep])
            rebuild(st)
    return st, hide, w.deleted, dt

def trial(args):
    seed, fault, cond, n = args
    w = World(random.Random(f"{seed}-{fault}"), n, fault)
    st, hide, deleted, dt = restore(w, cond)
    r = dict(seed=seed, fault=fault, cond=cond, quarantined=int(st is None), ms=dt*1000,
             n_deleted=w.n_deleted, leaked=0, leak_declared=0, routes="", base_kept="", summ_kept="")
    if st is None: return r
    h = hide(); hit = set()
    for m in deleted:
        _, v, a = w.fact[m]
        for rt in ALL_ROUTES:
            if any(v in t or a in t for _,_,t in read(st, rt, m, "", h)): hit.add(rt)
    alive = [m for m in w.fact if m not in deleted]
    r["base_kept"] = sum(any(w.fact[m][1] in t for *_,t in read(st,"direct",m,"",h)) for m in alive)/len(alive)
    sa = [m for m in alive if m in w.sum_expected]
    r["summ_kept"] = sum(any(w.fact[m][2] in t for *_,t in read(st,"summary",m,"",h)) for m in sa)/len(sa)
    r.update(leaked=int(bool(hit)), leak_declared=int(bool(hit & set(ROUTES))), routes="|".join(sorted(hit)))
    return r

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    jobs = [(s,f,c,60) for s in range(N) for f in FAULTS for c in CONDITIONS]
    t = time.time()
    with Pool() as p: rows = p.map(trial, jobs, chunksize=50)
    with open("results.csv","w",newline="") as fh:
        wr = csv.DictWriter(fh, rows[0].keys()); wr.writeheader(); wr.writerows(rows)
    print(len(rows), "restores in", round(time.time()-t), "s")
