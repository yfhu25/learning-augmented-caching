"""Independent readable PM implementation, used to validate fast simulator."""
def reference(seq,p,k,threshold,lru=True):
    cache={}; marked=set(); previous=set(); reps={}; lengths=[]; misses=0
    for t,x in enumerate(seq):
        x=int(x)
        if x in cache:
            cache[x]=(p[t],t); marked.add(x); continue
        misses+=1
        if len(cache)<k:
            cache[x]=(p[t],t); marked.add(x); continue
        if len(marked)==k:
            previous=set(cache); marked=set(); reps={}; lengths=[]
        if x not in previous:
            c=len(lengths); lengths.append(1)
        else:
            c=reps.pop(x); lengths[c]+=1
        candidates=sorted(set(cache)-marked, key=lambda z: cache[z][1])
        # Random reference intentionally unnecessary: compare deterministic LRU fallback.
        if lengths[c]>threshold:
            victim=min(candidates,key=lambda z:cache[z][1])
        else:
            victim=max(candidates,key=lambda z:cache[z][0])
        reps[victim]=c; del cache[victim]
        cache[x]=(p[t],t); marked.add(x)
    return misses,
