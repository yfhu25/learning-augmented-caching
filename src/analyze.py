from experiment import *
import statistics

def read(name):
    with (OUT/name).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def summarize(rows,keys):
    # Average seeds within trace first; traces, not seeds, are statistical units.
    opt={(r['dataset'],r['sequence'],r['k']):float(r['misses']) for r in rows if r['algorithm']=='OPT'}
    per=defaultdict(list)
    for r in rows: per[tuple(r[x] for x in keys)+(r['sequence'],)].append(r)
    groups=defaultdict(list)
    for key,rs in per.items():
        m=np.mean([float(r['misses']) for r in rs]); falls=np.mean([float(r['fallbacks']) for r in rs]); ev=np.mean([float(r['evictions']) for r in rs])
        r=rs[0]; o=opt[r['dataset'],r['sequence'],r['k']]
        groups[key[:-1]].append(dict(sequence=r['sequence'],misses=m,opt=o,n=int(r['n']),ratio=m/o if o else np.nan,fallbacks=falls,evictions=ev))
    result=[]; rng=np.random.default_rng(20261128)
    for key,vs in groups.items():
        ratios=np.array([v['ratio'] for v in vs]); finite=ratios[np.isfinite(ratios)]
        boot=np.mean(rng.choice(finite,(3000,len(finite))),axis=1)
        result.append(dict(zip(keys,key),traces=len(vs),macro_ratio=float(finite.mean()),ci_lo=float(np.quantile(boot,.025)),ci_hi=float(np.quantile(boot,.975)),
                           misses=float(sum(v['misses'] for v in vs)),requests=sum(v['n'] for v in vs),
                           miss_rate=float(sum(v['misses'] for v in vs)/sum(v['n'] for v in vs)),
                           fallback_fraction=float(sum(v['fallbacks'] for v in vs)/max(sum(v['evictions'] for v in vs),1)),
                           fallback_events=float(sum(v['fallbacks'] for v in vs))))
    return result,groups

def compare(groups,keys,ds,left,right):
    # left/right tuples excluding ds. improvement positive = fewer misses for right.
    a={v['sequence']:v for v in groups[(ds,)+left]}; b={v['sequence']:v for v in groups[(ds,)+right]}
    ids=sorted(a.keys()&b.keys()); av=np.array([a[i]['misses'] for i in ids]); bv=np.array([b[i]['misses'] for i in ids])
    rng=np.random.default_rng(20261128); ix=rng.integers(0,len(ids),(5000,len(ids)))
    boot=1-bv[ix].sum(1)/av[ix].sum(1)
    return dict(dataset=ds,baseline=str(left),candidate=str(right),traces=len(ids),relative_miss_reduction=float(1-bv.sum()/av.sum()),
                ci_lo=float(np.quantile(boot,.025)),ci_hi=float(np.quantile(boot,.975)),
                wins=int(np.sum(bv<av)),ties=int(np.sum(bv==av)),losses=int(np.sum(bv>av)))

def main():
    s1,g1=summarize(read('stage1.csv'),['dataset','predictor','sigma','algorithm'])
    s2,g2=summarize(read('stage2.csv'),['dataset','k','predictor','sigma','algorithm'])
    sl,gl=summarize(read('learned.csv'),['dataset','predictor','algorithm'])
    st,gt=summarize(read('learned_tuned.csv'),['dataset','predictor','algorithm'])
    write_csv(OUT/'summary_stage1.csv',s1); write_csv(OUT/'summary_stage2.csv',s2); write_csv(OUT/'summary_learned.csv',sl)
    write_csv(OUT/'summary_learned_tuned.csv',st)
    comparisons=[]
    for ds in ['brightkite','citi']:
        comparisons.append(compare(g1,None,ds,('pleco','-1','PM-H-rand'),('pleco','-1','PM-H-LRU')))
        comparisons.append(compare(gl,None,ds,('regression','Blind'),('ranking','Blind')))
        for loss in ['regression','ranking']:
            comparisons.append(compare(gl,None,ds,('none','LRU'),(loss,'Blind')))
        for loss in ['regression','ranking']:
            comparisons.append(compare(gt,None,ds,(loss+'_PMTuned','PM-k'),(loss+'_BlindTuned','Blind')))
            comparisons.append(compare({**gl,**gt},None,ds,(loss,'PM-k'),(loss+'_PMTuned','PM-k')))
        comparisons.append(compare(gt,None,ds,('regression_BlindTuned','Blind'),('ranking_BlindTuned','Blind')))
        comparisons.append(compare(gt,None,ds,('regression_PMTuned','PM-k'),('ranking_PMTuned','PM-k')))
    write_csv(OUT/'comparisons.csv',comparisons)
    tgroups=defaultdict(list)
    for r in read('timing.csv'): tgroups[r['dataset'],r['component']].append(r)
    times=[]
    for (ds,name),rs in tgroups.items():
        v=np.array([float(r['seconds'])*1e6/int(r['requests']) for r in rs]); r=rs[0]
        times.append(dict(dataset=ds,component=name,us_per_request_median=float(np.median(v)),min=float(v.min()),max=float(v.max()),repeats=len(v),test_miss_rate=int(r['test_misses'])/int(r['test_requests'])))
    write_csv(OUT/'summary_timing.csv',times)
    (OUT/'summary.json').write_text(json.dumps(dict(stage1=s1,stage2=s2,learned=sl,learned_tuned=st,comparisons=comparisons,timing=times),indent=2))
    for r in comparisons: print(r)
    for r in times: print(r)

if __name__=='__main__': main()
