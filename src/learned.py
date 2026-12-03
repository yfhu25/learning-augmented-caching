"""Matched eight-feature linear regression vs pairwise ranking.
Models refresh candidate scores on eviction. This is an extension, not an NRT
oracle and not covered by the 2018 absolute-prediction-error theorem.
"""
from experiment import *
from scipy.optimize import minimize

@njit(cache=True)
def features(x,t,last,gaps,count,edc):
    a=t-last[x]; f=np.empty(8)
    f[0]=np.log1p(a)
    for j in range(3): f[j+1]=np.log1p(gaps[x,j])
    f[4]=np.log1p(count[x]); f[5]=np.log1p((t+1.)/max(count[x],1))
    f[6]=np.log1p(edc[x,0]*np.exp(-a/50.))
    f[7]=np.log1p(edc[x,1]*np.exp(-a/500.))
    return f

@njit(cache=True)
def update(x,t,last,gaps,count,edc):
    a=t-last[x]
    if last[x]>=0:
        gaps[x,2]=gaps[x,1]; gaps[x,1]=gaps[x,0]; gaps[x,0]=a
        edc[x,0]*=np.exp(-a/50.); edc[x,1]*=np.exp(-a/500.)
    edc[x,:]+=1.; last[x]=t; count[x]+=1

def collect(seq,k,seed):
    """LRU behaviour states. Train/valid labels must resolve inside their split."""
    n=len(seq); d=int(seq.max())+1; y=next_times(seq)
    last=np.full(d,-1,dtype=np.int64); gaps=np.zeros((d,3)); count=np.zeros(d,dtype=np.int64); edc=np.zeros((d,2))
    future=np.full(d,n); cache={}; rng=np.random.default_rng(seed)
    samples=[[],[]]; targets=[[],[]]; diffs=[[],[]]
    for t,x in enumerate(seq):
        if x not in cache and len(cache)==k:
            split=0 if t<int(.6*n) else (1 if t<int(.8*n) else 2)
            if split<2:
                horizon=int((.6 if split==0 else .8)*n)
                pool=list(cache); sel=rng.choice(pool,min(8,k),replace=False)
                fs=[]; ys=[]
                for z in sel:
                    if future[z]>=horizon: continue # right-censored, no label crossing split
                    fs.append(features(z,t,last,gaps,count,edc)); ys.append(np.log1p(future[z]-t))
                samples[split].extend(fs); targets[split].extend(ys)
                for j in range(0,len(fs)-1,2):
                    if ys[j]==ys[j+1]: continue
                    diffs[split].append((fs[j]-fs[j+1])*(1 if ys[j]>ys[j+1] else -1))
            del cache[min(cache,key=cache.get)]
        update(x,t,last,gaps,count,edc); future[x]=y[t]; cache[x]=t
    return [(np.asarray(samples[j]).reshape(-1,8),np.asarray(targets[j]),np.asarray(diffs[j]).reshape(-1,8)) for j in range(2)]

@njit(cache=True)
def simulate_model(seq,k,w,b,mean,scale,marked_mode=0,fallback=1,seed=0,start=0):
    np.random.seed(seed); n=len(seq); d=int(seq.max())+1
    last=np.full(d,-1,dtype=np.int64); gaps=np.zeros((d,3)); count=np.zeros(d,dtype=np.int64); edc=np.zeros((d,2))
    pos=np.full(d,-1,dtype=np.int64); cache=np.full(k,-1,dtype=np.int64)
    marked=np.zeros(k,dtype=np.bool_); stale=np.zeros(d,dtype=np.bool_)
    rep=np.full(d,-1,dtype=np.int64); lengths=np.zeros(k+1,dtype=np.int64)
    hk=0.
    for j in range(1,k+1): hk+=1./j
    filled=0; marks=0; chains=0; misses=0; falls=0; evictions=0
    for t in range(n):
        if start>0 and t==start:
            pos[:]=-1; cache[:]=-1; marked[:]=False; stale[:]=False
            rep[:]=-1; lengths[:]=0; filled=0; marks=0; chains=0
        x=seq[t]; slot=pos[x]
        if slot<0:
            if t>=start: misses+=1
            if filled<k: slot=filled; filled+=1
            else:
                c=-1; fb=False
                if marked_mode:
                    if marks==k:
                        marked[:]=False; marks=0; stale[:]=False; rep[:]=-1; lengths[:]=0; chains=0
                        for z in cache: stale[z]=True
                    if stale[x]:
                        c=rep[x]; rep[x]=-1; lengths[c]+=1
                        fb=marked_mode==2 and lengths[c]>hk
                    else: c=chains; chains+=1; lengths[c]=1
                best=-1e300; slot=-1; nc=0
                for j in range(k):
                    if marked_mode and marked[j]: continue
                    z=cache[j]
                    if fb and fallback==1: s=-last[z]
                    elif fb and fallback==0: s=np.random.random() # iid uniforms -> uniform argmax
                    else:
                        f=features(z,t,last,gaps,count,edc); s=b
                        for h in range(8): s+=w[h]*(f[h]-mean[h])/scale[h]
                    if s>best: best=s; slot=j
                old=cache[slot]; pos[old]=-1
                if marked_mode: rep[old]=c
                if t>=start:
                    evictions+=1
                    if fb: falls+=1
            cache[slot]=x; pos[x]=slot
        update(x,t,last,gaps,count,edc)
        if marked_mode and not marked[slot]: marked[slot]=True; marks+=1
    return misses,falls,evictions

def train():
    traces=load_traces(); rows=[]; model_meta=[]; models={}
    for ds in ['brightkite','citi']:
        subset=[t for t in traces if t[0]==ds]; data=[[],[]]; targets=[[],[]]; diffs=[[],[]]
        for _,sid,k,seq in subset:
            cs=collect(seq,k,2026+sid)
            for j,(x,y,d) in enumerate(cs):
                data[j].append(x); targets[j].append(y); diffs[j].append(d)
        X=np.concatenate(data[0]); Y=np.concatenate(targets[0]); D=np.concatenate(diffs[0])
        mean=X.mean(0); scale=X.std(0)+1e-6; Z=(X-mean)/scale; DD=D/scale
        V=(np.concatenate(data[1])-mean)/scale; VY=np.concatenate(targets[1]); VD=np.concatenate(diffs[1])/scale
        print(ds,'train',X.shape,'pairs',DD.shape,flush=True)
        for loss in ['regression','ranking']:
            candidates=[]; train_start=time.perf_counter()
            for reg in [.0001,.01,1.]:
                if loss=='regression':
                    b=Y.mean(); w=np.linalg.solve(Z.T@Z/len(Z)+reg*np.eye(8),Z.T@(Y-b)/len(Z)); objective=float(np.mean((Z@w+b-Y)**2))
                else:
                    def obj(w):
                        a=DD@w; val=np.logaddexp(0,-a).mean()+reg*np.dot(w,w)/2
                        from scipy.special import expit
                        grad=-(DD.T@expit(-a))/len(a)+reg*w
                        return val,grad
                    res=minimize(obj,np.zeros(8),jac=True,method='L-BFGS-B',options={'maxiter':200,'ftol':1e-10})
                    w=res.x; b=0.; objective=float(res.fun)
                # Select regularization on validation cache misses, unmarked/global model policy.
                vm=0
                for _,sid,k,seq in subset:
                    n=len(seq); vm+=simulate_model(seq[:int(.8*n)],k,w,b,mean,scale,0,1,0,int(.6*n))[0]
                candidates.append((vm,reg,w,b,objective))
            vm,reg,w,b,objective=min(candidates,key=lambda q:q[0])
            training_seconds=time.perf_counter()-train_start
            model=dict(dataset=ds,loss=loss,features=8,parameters=9 if loss=='regression' else 8,stored_score_scalars=9,reg=reg,validation_misses=int(vm),
                       train_examples=len(X),train_pairs=len(D),objective=objective,training_seconds=training_seconds,
                       weights=w.tolist(),bias=float(b),mean=mean.tolist(),scale=scale.tolist(),
                       validation_log_MSE=float(np.mean((V@w+b-VY)**2)) if loss=='regression' else None,
                       validation_pair_accuracy=float(np.mean(VD@w>0)))
            model_meta.append(model); models[ds,loss]=(w,b,mean,scale)
            for _,sid,k,seq in subset:
                start=int(.8*len(seq)); y=next_times(seq)
                for framework,mode,fb in [('Blind',0,1),('PM-k',1,1),('PM-H-LRU',2,1),('PM-H-rand',2,0)]:
                    for seed in (range(5) if fb==0 else [0]):
                        tt=time.perf_counter(); v=simulate_model(seq,k,w,b,mean,scale,mode,fb,seed,start)
                        rows.append(dict(dataset=ds,sequence=sid,k=k,predictor=loss,algorithm=framework,seed=seed,n=len(seq)-start,misses=int(v[0]),fallbacks=int(v[1]),evictions=int(v[2]),seconds=time.perf_counter()-tt))
            print(ds,loss,'val',vm,'reg',reg,'pair_acc',model['validation_pair_accuracy'],flush=True)
        for _,sid,k,seq in subset:
            start=int(.8*len(seq)); y=next_times(seq); p=pleco(seq)
            for predictor,names,pred in [('none',['OPT','LRU','Marker'],y),('pleco',['Blind','PM-k','PM-H-LRU','PM-H-rand'],p)]:
                for name in names:
                    for seed in (range(5) if name in ['Marker','PM-H-rand'] else [0]):
                        v=run_one(seq,pred,k,name,seed,start)
                        rows.append(dict(dataset=ds,sequence=sid,k=k,predictor=predictor,algorithm=name,seed=seed,n=len(seq)-start,misses=v['misses'],fallbacks=v['fallbacks'],evictions=v['evictions'],seconds=v['seconds']))
    write_csv(OUT/'learned.csv',rows); (OUT/'models.json').write_text(json.dumps(model_meta,indent=2))
    print('Training and held-out evaluation complete',len(rows),flush=True)

if __name__=='__main__': train()
