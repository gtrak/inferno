import pickle, sys
sys.setrecursionlimit(1000000)
DATA={}
for name in ['A','B','structured']:
    arms=[]
    for k in [1,2,3,4,8]:
        trs=pickle.load(open(f'/tmp/chooser-sim/tr-{name}-k{k}.pkl','rb'))
        arms.append((f'k{k}',trs))
    trs=pickle.load(open(f'/tmp/chooser-sim/tr-{name}-adapt.pkl','rb'))
    arms.append(('adapt',trs))
    arms.sort(key=lambda kv: len(kv[1]))
    DATA[name]=arms
CACHE={}
def compatible(tr, assign):
    for k,v in tr.items():
        if k in assign and assign[k]!=v: return False
    return True
def feasible(name, base):
    key=(name, tuple(sorted(base.items())))
    if key in CACHE: return CACHE[key]
    arms=DATA[name]
    # filter candidates per arm by base
    cand=[ [tr for tr in trs if compatible(tr, base)] for nm,trs in arms ]
    if any(len(c)==0 for c in cand):
        CACHE[key]=False; return False
    # order arms by candidate count ascending
    order=sorted(range(len(arms)), key=lambda i: len(cand[i]))
    def rec(pos, assign):
        if pos==len(order): return True
        idx=order[pos]
        for tr in cand[idx]:
            if not compatible(tr, assign): continue
            merged=dict(assign); merged.update(tr)
            if rec(pos+1, merged): return True
        return False
    res=rec(0, dict(base))
    CACHE[key]=res
    return res
if __name__=='__main__':
    for name in ['A','B']:
        print("====",name,"baseline feasible:",feasible(name,{}))
        for s in range(0,12):
            row=''
            for i in range(4):
                t=feasible(name,{(s,i):True}); f=feasible(name,{(s,i):False})
                row+= '1' if (t and not f) else ('0' if (f and not t) else ('?' if t and f else 'X'))
            print(f"  s{s:02d} {row}")
