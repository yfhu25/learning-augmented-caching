"""Select regularization separately for Blind and PM-k policies."""
from experiment import *
from learned import collect, simulate_model
from scipy.optimize import minimize
from scipy.special import expit

REGS = [.0001, .01, 1.]

def fit(loss, reg, Z, Y, DD):
    if loss == 'regression':
        b = Y.mean()
        w = np.linalg.solve(Z.T @ Z / len(Z) + reg * np.eye(8), Z.T @ (Y - b) / len(Z))
        objective = float(np.mean((Z @ w + b - Y) ** 2))
    else:
        def objective_fn(w):
            a = DD @ w
            value = np.logaddexp(0, -a).mean() + reg * np.dot(w, w) / 2
            grad = -(DD.T @ expit(-a)) / len(a) + reg * w
            return value, grad
        result = minimize(objective_fn, np.zeros(8), jac=True, method='L-BFGS-B', options={'maxiter': 200, 'ftol': 1e-10})
        if not result.success:
            raise RuntimeError(result.message)
        w, b, objective = result.x, 0., float(result.fun)
    return w, b, objective

def main():
    traces = load_traces(); rows=[]; model_meta=[]; validation_grid=[]
    for ds in ['brightkite','citi']:
        subset=[t for t in traces if t[0]==ds]
        data,targets,diffs=[[],[]],[[],[]],[[],[]]
        for _,sid,k,seq in subset:
            for j,value in enumerate(collect(seq,k,2026+sid)):
                data[j].append(value[0]); targets[j].append(value[1]); diffs[j].append(value[2])
        X,Y,D=np.concatenate(data[0]),np.concatenate(targets[0]),np.concatenate(diffs[0])
        mean,scale=X.mean(0),X.std(0)+1e-6; Z=(X-mean)/scale; DD=D/scale
        V=(np.concatenate(data[1])-mean)/scale; VY=np.concatenate(targets[1]); VD=np.concatenate(diffs[1])/scale
        for _,sid,k,seq in subset:
            start=int(.8*len(seq))
            value=run_one(seq,next_times(seq),k,'OPT',0,start)
            rows.append(dict(dataset=ds,sequence=sid,k=k,predictor='none',algorithm='OPT',seed=0,n=len(seq)-start,misses=int(value['misses']),fallbacks=0,evictions=0,seconds=value['seconds'],tuned_for='reference',reg=''))
        for loss in ['regression','ranking']:
            for target,mode in [('Blind',0),('PM-k',1)]:
                candidates=[]; started=time.perf_counter()
                for reg in REGS:
                    w,b,objective=fit(loss,reg,Z,Y,DD); vm=0
                    for _,sid,k,seq in subset:
                        n=len(seq); vm+=simulate_model(seq[:int(.8*n)],k,w,b,mean,scale,mode,1,0,int(.6*n))[0]
                    candidates.append((vm,reg,w,b,objective))
                vm,reg,w,b,objective=min(candidates,key=lambda x:x[0])
                validation_grid.extend(dict(dataset=ds,loss=loss,tuned_for=target,reg=candidate[1],validation_misses=int(candidate[0]),selected=candidate[1]==reg) for candidate in candidates)
                label=f'{loss}_{"BlindTuned" if target=="Blind" else "PMTuned"}'
                model_meta.append(dict(dataset=ds,loss=loss,tuned_for=target,features=8,parameters=9 if loss=='regression' else 8,reg=reg,validation_misses=int(vm),train_examples=len(X),train_pairs=len(D),objective=objective,training_seconds=time.perf_counter()-started,weights=w.tolist(),bias=float(b),mean=mean.tolist(),scale=scale.tolist(),validation_log_MSE=float(np.mean((V@w+b-VY)**2)) if loss=='regression' else None,validation_pair_accuracy=float(np.mean(VD@w>0))))
                frameworks=[('Blind',0,1)] if target=='Blind' else [('PM-k',1,1),('PM-H-LRU',2,1),('PM-H-rand',2,0)]
                for _,sid,k,seq in subset:
                    start=int(.8*len(seq))
                    for framework,policy_mode,fallback in frameworks:
                        for seed in (range(5) if fallback==0 else [0]):
                            replay_started=time.perf_counter()
                            value=simulate_model(seq,k,w,b,mean,scale,policy_mode,fallback,seed,start)
                            rows.append(dict(dataset=ds,sequence=sid,k=k,predictor=label,algorithm=framework,seed=seed,n=len(seq)-start,misses=int(value[0]),fallbacks=int(value[1]),evictions=int(value[2]),seconds=time.perf_counter()-replay_started,tuned_for=target,reg=reg))
                print(ds,loss,target,'validation',vm,'lambda',reg,flush=True)
    write_csv(OUT/'learned_tuned.csv',rows); (OUT/'models_tuned.json').write_text(json.dumps(model_meta,indent=2),encoding='utf8')
    write_csv(OUT/'validation_grid_tuned.csv',validation_grid)
    print('Policy-specific tuning complete',len(rows),flush=True)

if __name__=='__main__': main()
