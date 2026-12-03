"""Deterministic, auditable paging experiments. Python 3.14 + numpy + numba.

All arrays of predictions are indexed by request. A cached item's score is
updated only when it is accessed, as in Lykouris & Vassilvitskii (2018).
"""
from pathlib import Path
import csv, json, time, hashlib, platform, sys
from collections import defaultdict
import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)

def load_traces():
    traces=[]
    for ds,k in [('brightkite',10),('citi',100)]:
        path=ROOT/'vendor/Cache-Coliseum/traces'/ds/(ds+'_all.csv')
        grouped=defaultdict(list)
        with path.open(encoding='utf-8') as f:
            for r in csv.reader(f): grouped[int(r[0])].append(r[1].strip())
        for sid,raw in sorted(grouped.items()):
            ids={}; seq=np.array([ids.setdefault(x,len(ids)) for x in raw],dtype=np.int64)
            traces.append((ds,sid,k,seq))
    return traces

@njit(cache=True)
def next_times(seq):
    n=len(seq); last=np.full(int(seq.max())+1,n,dtype=np.int64)
    y=np.empty(n,dtype=np.float64)
    for i in range(n-1,-1,-1):
        x=seq[i]; y[i]=last[x]; last[x]=i
    return y

@njit(cache=True)
def pleco(seq):
    n=len(seq); weights=np.empty(n); denom=0.
    prev=np.full(int(seq.max())+1,-1,dtype=np.int64)
    link=np.full(n,-1,dtype=np.int64); pred=np.empty(n)
    for i in range(n):
        d=i+1; weights[i]=(d+10.)**(-1.8)*np.exp(-d/670.)
        denom+=weights[i]; x=seq[i]; link[i]=prev[x]; prev[x]=i
        score=0.; j=i
        while j>=0:
            score+=weights[i-j]; j=link[j]
        pred[i]=i+denom/score
    return pred

@njit(cache=True)
def simulate(seq,pred,k,mode=3,threshold=1e30,fallback=0,seed=0,start=0):
    """mode 0 LRU, 1 blind/OPT, 2 random Marker, 3 predictive Marker.
    fallback 0 uniform random, 1 LRU among unmarked. Increment BEFORE test.
    start: process prefix for metadata, empty cache at boundary, count suffix.
    Returns miss, fallback evictions, total evictions, max chain, phases.
    """
    np.random.seed(seed)
    d=int(seq.max())+1
    pos=np.full(d,-1,dtype=np.int64); cache=np.full(k,-1,dtype=np.int64)
    score=np.zeros(k); recent=np.zeros(k,dtype=np.int64)
    marked=np.zeros(k,dtype=np.bool_); stale=np.zeros(d,dtype=np.bool_)
    representative=np.full(d,-1,dtype=np.int64); lengths=np.zeros(k+1,dtype=np.int64)
    candidates=np.empty(k,dtype=np.int64)
    filled=0; marks=0; chains=0; misses=0; falls=0; evicts=0; maximum=0; phases=1
    for i in range(len(seq)):
        if start>0 and i==start:
            pos[:]=-1; cache[:]=-1; marked[:]=False; stale[:]=False
            representative[:]=-1; lengths[:]=0; filled=0; marks=0; chains=0
        x=seq[i]; slot=pos[x]
        if slot>=0:
            score[slot]=pred[i]; recent[slot]=i
            if mode>=2 and not marked[slot]: marked[slot]=True; marks+=1
            continue
        if i>=start: misses+=1
        if filled<k:
            slot=filled; filled+=1
        else:
            if mode>=2 and marks==k:
                marked[:]=False; marks=0; stale[:]=False
                for z in cache: stale[z]=True
                representative[:]=-1; lengths[:]=0; chains=0; phases+=1
            c=-1; use_fallback=False
            if mode==3:
                if stale[x]:
                    c=representative[x]
                    if c<0: raise ValueError('stale miss must extend a chain')
                    representative[x]=-1; lengths[c]+=1
                    use_fallback=lengths[c]>threshold
                else:
                    c=chains; chains+=1; lengths[c]=1
                if lengths[c]>maximum: maximum=lengths[c]
            nc=0
            for j in range(k):
                if mode<2 or not marked[j]: candidates[nc]=j; nc+=1
            if nc==0: raise ValueError('no legal eviction candidate')
            if mode==2 or (use_fallback and fallback==0):
                slot=candidates[np.random.randint(nc)]
            else:
                slot=candidates[0]
                for a in range(1,nc):
                    j=candidates[a]
                    if mode==0 or (use_fallback and fallback==1):
                        if recent[j]<recent[slot]: slot=j
                    elif score[j]>score[slot]: slot=j
            if i>=start:
                evicts+=1
                if use_fallback: falls+=1
            old=cache[slot]; pos[old]=-1
            if mode==3: representative[old]=c
        cache[slot]=x; pos[x]=slot; score[slot]=pred[i]; recent[slot]=i
        if mode>=2 and not marked[slot]: marked[slot]=True; marks+=1
    return misses,falls,evicts,maximum,phases

def write_csv(path,rows):
    if not rows: return
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def run_one(seq,p,k,name,seed,start=0):
    # OPT must use the true future even if a caller supplies noisy advice.
    if name=='OPT': p=next_times(seq)
    hk=sum(1/j for j in range(1,k+1))
    config={'OPT':(1,1e30,0),'LRU':(0,1e30,0),'Marker':(2,0,0),
            'Blind':(1,1e30,0),'PM-k':(3,float(k),0),
            'PM-H-rand':(3,hk,0),'PM-H-LRU':(3,hk,1),
            'PM-ln-rand':(3,np.log(k),0), 'PM-ln-LRU':(3,np.log(k),1)}
    t=time.perf_counter(); values=simulate(seq,p,k,*config[name],seed,start)
    return dict(misses=int(values[0]),fallbacks=int(values[1]),evictions=int(values[2]),
                max_chain=int(values[3]),phases=int(values[4]),seconds=time.perf_counter()-t)

def checks():
    from functools import lru_cache
    @lru_cache(None)
    def exact(s,k,i=0,c=()):
        if i==len(s): return 0
        x=s[i]
        if x in c: return exact(s,k,i+1,c)
        if len(c)<k: return 1+exact(s,k,i+1,tuple(sorted(c+(x,))))
        return 1+min(exact(s,k,i+1,tuple(sorted(tuple(y for y in c if y!=z)+(x,)))) for z in c)
    rng=np.random.default_rng(2026)
    for k in [1,2,3]:
        for _ in range(80):
            seq=rng.integers(0,5,12,dtype=np.int64); y=next_times(seq)
            opt=run_one(seq,y,k,'OPT',0)['misses']
            assert opt==exact(tuple(seq),k), (seq,k,opt)
            assert run_one(seq,rng.normal(size=len(seq)),k,'OPT',0)['misses']==opt
            assert run_one(seq,y,k,'Blind',0)['misses']==opt
            assert run_one(seq,-np.arange(len(seq),dtype=float),k,'PM-k',0)['misses']==run_one(seq,y,k,'LRU',0)['misses']
            for name in ['PM-k','PM-H-rand','PM-H-LRU','Marker']:
                v=run_one(seq,y,k,name,0)
                assert v['misses']>=opt
                if name=='PM-k': assert v['fallbacks']==0
    # Independent slow simulator, including phase/chain events, on random scores.
    from reference import reference
    for k in [1,2,3,5]:
        for _ in range(30):
            seq=rng.integers(0,8,40,dtype=np.int64); p=rng.normal(size=40)
            got=run_one(seq,p,k,'PM-H-LRU',0)
            assert got['misses']==reference(seq,p,k,sum(1/j for j in range(1,k+1)),True)[0]
    # Expected sensitivity to fallback: count nonzero even on short phase chains.
    seq=np.tile(np.arange(11,dtype=np.int64),30); p=-np.arange(len(seq),dtype=float)
    assert run_one(seq,p,10,'PM-H-rand',0)['fallbacks']>0
    # Direct all-history reference, independent of linked occurrence implementation.
    seq=rng.integers(0,12,150,dtype=np.int64); got=pleco(seq)
    for t in range(len(seq)):
        d=t+1-np.arange(t+1); weights=(d+10.)**(-1.8)*np.exp(-d/670.)
        expected=t+weights.sum()/weights[seq[:t+1]==seq[t]].sum()
        assert np.isclose(got[t],expected,rtol=1e-12,atol=1e-10)
    (OUT/'correctness.json').write_text(json.dumps({'exact_OPT_cases':240,'independent_PM_cases':120,'independent_PLECO_predictions':150,'passed':True},indent=2))
    print('Correctness: 240 exact OPT cases, 120 independent PM cases passed.',flush=True)

def main():
    checks(); traces=load_traces(); rows=[]; stats=[]; total=time.perf_counter()
    for ds,sid,k,seq in traces:
        y=next_times(seq)
        stats.append(dict(dataset=ds,sequence=sid,length=len(seq),unique=int(seq.max())+1))
        for name in ['OPT','LRU','Marker']:
            for seed in (range(5) if name=='Marker' else [0]):
                rows.append(dict(dataset=ds,sequence=sid,k=k,predictor='none',sigma=-1,algorithm=name,seed=seed,n=len(seq),**run_one(seq,y,k,name,seed)))
        ps=pleco(seq)
        for kind,sigma in [('pleco',-1)]+[('oracle',s) for s in [0,1,2,3,4,5]]:
            for seed in range(5):
                if kind=='pleco': p=ps
                elif sigma==0: p=y.copy() # explicitly exact, not lognormal sigma=0 (+1).
                else:
                    rng=np.random.default_rng(100000+sid*100+seed)
                    p=y+rng.lognormal(0,sigma,len(seq))
                mae=float(np.abs(p-y).mean())
                for name in ['Blind','PM-k','PM-H-rand','PM-H-LRU']:
                    if seed and name in ['Blind','PM-k','PM-H-LRU'] and kind=='pleco': continue
                    v=run_one(seq,p,k,name,seed)
                    rows.append(dict(dataset=ds,sequence=sid,k=k,predictor=kind,sigma=sigma,algorithm=name,seed=seed,n=len(seq),**v))
        if sid%10==0 or ds=='citi':
            print(f'{ds} {sid}: {len(rows)} runs, elapsed {time.perf_counter()-total:.1f}s',flush=True)
            write_csv(OUT/'stage1.csv',rows)
    write_csv(OUT/'stage1.csv',rows); write_csv(OUT/'data_stats.csv',stats)
    meta={'python':sys.version,'platform':platform.platform(),'elapsed_seconds':time.perf_counter()-total,'runs':len(rows),
          'data_sha256':{ds:hashlib.sha256((ROOT/'vendor/Cache-Coliseum/traces'/ds/(ds+'_all.csv')).read_bytes()).hexdigest() for ds in ['brightkite','citi']}}
    (OUT/'stage1_meta.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta),flush=True)

if __name__=='__main__': main()
