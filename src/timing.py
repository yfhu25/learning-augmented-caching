"""Single-process, JIT-warmed, repeated CPU replay timing. Not production I/O."""
from experiment import *
from learned import simulate_model

@njit(cache=True)
def lru_fast(seq,k,start=0):
    d=int(seq.max())+1; resident=np.zeros(d,dtype=np.bool_)
    prev=np.full(d,-1,dtype=np.int64); nxt=np.full(d,-1,dtype=np.int64)
    head=-1; tail=-1; size=0; misses=0
    for i in range(len(seq)):
        if start>0 and i==start:
            resident[:]=False; prev[:]=-1; nxt[:]=-1; head=-1; tail=-1; size=0
        x=seq[i]
        if resident[x]:
            a=prev[x]; b=nxt[x]
            if a>=0: nxt[a]=b
            else: head=b
            if b>=0: prev[b]=a
            else: tail=a
        else:
            if i>=start: misses+=1
            if size==k:
                z=head; head=nxt[z]; resident[z]=False
                if head>=0: prev[head]=-1
                else: tail=-1
            else: size+=1
            resident[x]=True
        prev[x]=tail; nxt[x]=-1
        if tail>=0: nxt[tail]=x
        else: head=x
        tail=x
    return misses

def main():
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--fast-only',action='store_true'); args=parser.parse_args()
    fast={'LRU-fast','LRU-scan','PLECO-PM-k','PLECO-PM-H-LRU'}
    rows=[]
    if args.fast_only:
        with (OUT/'timing.csv').open(encoding='utf-8-sig') as f:
            rows=[dict(r,batch=int(r.get('batch',1))) for r in csv.DictReader(f) if r['component'] not in fast]
    traces=load_traces(); meta=json.loads((OUT/'models.json').read_text())
    for ds in ['brightkite','citi']:
        subset=[v for v in traces if v[0]==ds]
        # Keep all sequences, including repeated-location heavy users.
        pred={sid:pleco(s) for _,sid,k,s in subset}
        def execute(kind,model=None,prefix=False):
            total_m=0
            for _,sid,k,s in subset:
                start=int(.8*len(s))
                if prefix: s=s[:start]
                if kind=='LRU-fast': total_m+=lru_fast(s,k,start)
                elif kind=='PLECO-predict': pleco(s)
                elif kind=='LRU-scan': total_m+=run_one(s,pred[sid],k,'LRU',0,start)['misses']
                elif kind=='PLECO-PM-k': total_m+=run_one(s,pred[sid],k,'PM-k',0,start)['misses']
                elif kind=='PLECO-PM-H-LRU': total_m+=run_one(s,pred[sid],k,'PM-H-LRU',0,start)['misses']
                else:
                    mode=0 if kind.endswith('Blind') else (1 if kind.endswith('PM-k') else 2)
                    m=model; total_m+=simulate_model(s,k,np.asarray(m['weights']),m['bias'],np.asarray(m['mean']),np.asarray(m['scale']),mode,1,0,start)[0]
            return total_m
        kinds=[('LRU-fast',None),('LRU-scan',None),('PLECO-predict',None),('PLECO-PM-k',None),('PLECO-PM-H-LRU',None)]
        for loss in ['regression','ranking']:
            m=next(x for x in meta if x['dataset']==ds and x['loss']==loss)
            for fw in ['Blind','PM-k','PM-H-LRU']: kinds.append((loss+'-'+fw,m))
        for kind,m in kinds:
            if args.fast_only and kind not in fast: continue
            execute(kind,m); execute(kind,m,True) # compile/warm
            batch=25 if kind in fast else 1
            def measure(prefix):
                t=time.perf_counter(); misses=0
                for _ in range(batch): misses=execute(kind,m,prefix)
                return (time.perf_counter()-t)/batch,misses
            for repeat in range(7):
                # Paired subtraction removes prefix replay while retaining its history.
                if repeat%2:
                    full_seconds,misses=measure(False); prefix_seconds,_=measure(True)
                else:
                    prefix_seconds,_=measure(True); full_seconds,misses=measure(False)
                elapsed=full_seconds-prefix_seconds
                test_n=sum(len(v[3])-int(.8*len(v[3])) for v in subset)
                rows.append(dict(dataset=ds,component=kind,repeat=repeat,seconds=elapsed,full_seconds=full_seconds,prefix_seconds=prefix_seconds,requests=test_n,test_requests=test_n,test_misses=misses,batch=batch))
        # O(1) reference must agree with scan implementation.
        assert execute('LRU-fast')==execute('LRU-scan')
    write_csv(OUT/'timing.csv',rows)
    print('Timing completed',len(rows),flush=True)

if __name__=='__main__': main()
