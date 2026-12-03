"""Follow-up: stronger noise, threshold/capacity sweep, adversarial trace."""
from experiment import *

def main():
    rows=[]; traces=load_traces(); t=time.perf_counter()
    for ds,sid,base,seq in traces:
        y=next_times(seq); ps=pleco(seq)
        ks=[5,10,20] if ds=='brightkite' else [50,100,200]
        for k in ks:
            hk=sum(1/j for j in range(1,k+1))
            for name in ['OPT','LRU','Marker']:
                for seed in (range(10) if name=='Marker' else [0]):
                    rows.append(dict(dataset=ds,sequence=sid,k=k,predictor='none',sigma=-1,algorithm=name,threshold=-1,seed=seed,n=len(seq),**run_one(seq,y,k,name,seed)))
            for kind,sigma in [('pleco',-1),('oracle',6),('oracle',8),('oracle',10)]:
                if kind=='oracle' and k!=base: continue
                for seed in range(10):
                    if kind=='pleco': p=ps
                    else: p=y+np.random.default_rng(100000+sid*100+seed).lognormal(0,sigma,len(seq))
                    for name in ['Blind','PM-k']:
                        if seed and kind=='pleco': continue
                        rows.append(dict(dataset=ds,sequence=sid,k=k,predictor=kind,sigma=sigma,algorithm=name,threshold=-1,seed=seed,n=len(seq),**run_one(seq,p,k,name,seed)))
                    for label,threshold in [('0',0.),('1',1.),('2',2.),('ln',np.log(k)),('H',hk)]:
                        if kind=='oracle' and label not in ['H','ln']: continue
                        for fb in [0,1]:
                            if seed and kind=='pleco' and fb==1: continue
                            tt=time.perf_counter(); v=simulate(seq,p,k,3,threshold,fb,seed)
                            rows.append(dict(dataset=ds,sequence=sid,k=k,predictor=kind,sigma=sigma,algorithm='T'+label+('-rand' if fb==0 else '-LRU'),threshold=threshold,seed=seed,n=len(seq),misses=int(v[0]),fallbacks=int(v[1]),evictions=int(v[2]),max_chain=int(v[3]),phases=int(v[4]),seconds=time.perf_counter()-tt))
        if sid%20==0 or ds=='citi': print(ds,sid,len(rows),round(time.perf_counter()-t,1),flush=True)
    write_csv(OUT/'stage2.csv',rows)
    adversarial()
    print('Stage2 completed',len(rows),time.perf_counter()-t,flush=True)

def adversarial():
    # A is persistently predicted imminent but never returns. B/C alternate.
    adversary=[]
    for n in [100,1000,10000]:
        seq=np.array([0,1]+[2,1]*(n//2),dtype=np.int64); y=next_times(seq); p=y.copy(); p[0]=0.
        for name in ['OPT','LRU','Blind','PM-k','PM-H-rand','PM-H-LRU']:
            for seed in (range(20) if name=='PM-H-rand' else [0]):
                v=run_one(seq,y if name=='OPT' else p,2,name,seed)
                expected=3 if name in ['OPT','LRU'] else (len(seq) if name=='Blind' else 4)
                assert v['misses']==expected, (name,len(seq),v)
                adversary.append(dict(n=len(seq),algorithm=name,seed=seed,**v))
    write_csv(OUT/'adversarial.csv',adversary)
    print('Adversarial checks completed',len(adversary),flush=True)

if __name__=='__main__':
    if '--adversary-only' in sys.argv: adversarial()
    else: main()
