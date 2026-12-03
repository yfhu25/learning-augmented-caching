"""Finite verification of the handout's Bellman argument, not a replacement for proof."""
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
import json

def main():
    universe=tuple(range(4)); transitions=0; wrong=0; nonzero=0
    for k in (1,2,3):
        @lru_cache(None)
        def value(suffix,cache):
            if not suffix: return 0
            x,tail=suffix[0],suffix[1:]
            if x in cache: return value(tail,cache)
            if len(cache)<k: return 1+value(tail,tuple(sorted(cache+(x,))))
            return 1+min(value(tail,tuple(sorted(tuple(a for a in cache if a!=v)+(x,)))) for v in cache)
        states=list(combinations(universe,k))
        for length in range(1,8):
            for suffix in product(universe,repeat=length):
                x,tail=suffix[0],suffix[1:]
                for cache in states:
                    if x in cache: continue
                    nxt={a:tail.index(a) if a in tail else len(tail) for a in cache}
                    far=max(nxt.values()); before=value(suffix,cache)
                    for v in cache:
                        after=tuple(sorted(tuple(a for a in cache if a!=v)+(x,)))
                        advantage=1+value(tail,after)-before
                        assert 0<=advantage<=1
                        if nxt[v]==far: assert advantage==0
                        else: wrong+=1
                        transitions+=1; nonzero+=advantage
        value.cache_clear()
    result=dict(passed=True,alphabet=4,capacities=[1,2,3],max_suffix_length=7,
                action_transitions=transitions,non_furthest_actions=wrong,
                positive_bellman_advantages=nonzero,
                statement='Each eviction contributes Bellman disadvantage in {0,1}; farthest-future eviction contributes 0.')
    path=Path(__file__).resolve().parents[1]/'results/order_theory_check.json'
    path.write_text(json.dumps(result,indent=2),encoding='utf8'); print(json.dumps(result))

if __name__=='__main__':main()
