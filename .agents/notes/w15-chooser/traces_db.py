import sys, json, os
sys.setrecursionlimit(1000000)
ARMS={
 'A':dict(tokens=24, walls={1:26.20,2:32.09,3:37.34,4:44.11,8:73.59}, arms=[
    ('k1',1,13,[13],[11],24),('k2',2,10,[10,8],[8,6],24),('k3',3,8,[8,6,5],[6,5,5],24),
    ('k4',4,8,[8,6,4,4],[6,4,4,4],26),('k8',8,6,[6,4,3,3,3,3,2,1],[4,3,3,3,3,2,1,1],26)],
    adapt_k=[1,1,1,1,1,2,2,2,2,2], adapt_t=[10,5], adapt_a=[8,5], adapt_e=23),
 'B':dict(tokens=24, walls={1:26.05,2:32.01,3:37.90,4:44.42,8:74.37}, arms=[
    ('k1',1,13,[13],[11],24),('k2',2,8,[8,8],[8,7],23),('k3',3,8,[8,7,5],[7,5,4],24),
    ('k4',4,8,[8,6,4,4],[6,4,4,3],25),('k8',8,6,[6,5,4,4,3,3,1],[5,4,4,3,3,1,0],26)],
    adapt_k=[1,1,2,1,2,2,2,2,2,2], adapt_t=[10,5], adapt_a=[8,5], adapt_e=23),
 'structured':dict(tokens=32, walls={1:28.46,2:36.12,3:43.00,4:49.71,8:82.79}, arms=[
    ('k1',1,17,[17],[14],31),('k2',2,14,[14,11],[11,6],31),('k3',3,11,[11,9,7],[9,7,6],33),
    ('k4',4,11,[11,8,6,5],[8,6,5,5],35),('k8',8,10,[10,8,5,4,4,2,2,2],[8,5,4,4,2,2,2,2],39)],
    adapt_k=[1,1,2,2,2,2,2,2,2,2,2,2,1,1,1], adapt_t=[15,7], adapt_a=[11,5], adapt_e=31),
}
def enum_traces_fixed(name, k, max_out=20000):
    spec=ARMS[name]; tokens=spec['tokens']
    exp=[a for a in spec['arms'] if a[1]==k][0]
    nm,kk,rt,tt,ac,em=exp
    out=[]
    def rec(s,gen,rounds,emitted,tested,accepted,seq):
        if len(out)>=max_out: return
        if gen>=tokens:
            if rounds==rt and emitted==em and tested[:len(tt)]==tt and not any(tested[len(tt):]) and accepted[:len(ac)]==ac and not any(accepted[len(ac):]):
                base={}; s2=0
                for (kk2,r2) in seq:
                    for j in range(r2): base[(s2,j)]=True
                    if r2<kk2: base[(s2,r2)]=False
                    s2+=r2+1
                out.append(base)
            return
        if rounds>rt or emitted>em: return
        for r in range(k+1):
            nt=tested[:];na=accepted[:]
            for j in range(min(r+1,k)): nt[j]+=1
            for j in range(r): na[j]+=1
            if nt[0]>tt[0] or na[0]>ac[0]: continue
            if len(tt)>1 and (nt[1]>tt[1] or na[1]>ac[1]): continue
            seq.append((k,r)); rec(s+r+1,gen+r+1,rounds+1,emitted+r+1,nt,na,seq); seq.pop()
    rec(0,1,0,0,[0]*k,[0]*k,[])
    return out
def enum_traces_adapt(name, max_out=20000):
    spec=ARMS[name]; tokens=spec['tokens']; ak=spec['adapt_k']; at=spec['adapt_t']; aa=spec['adapt_a']; ae=spec['adapt_e']
    out=[]
    def rec(idx,s,gen,rounds,emitted,tested,accepted,base):
        if len(out)>=max_out: return
        if gen>=tokens:
            if rounds==len(ak) and emitted==ae and tested[:2]==at and accepted[:2]==aa:
                out.append(base)
            return
        if idx>=len(ak): return
        k=ak[idx]
        for r in range(k+1):
            nt=tested[:];na=accepted[:]
            for j in range(min(r+1,k)): nt[j]+=1
            for j in range(r): na[j]+=1
            if nt[0]>at[0] or na[0]>aa[0] or nt[1]>at[1] or na[1]>aa[1]: continue
            nb=dict(base)
            for j in range(r): nb[(s,j)]=True
            if r<k: nb[(s,r)]=False
            rec(idx+1,s+r+1,gen+r+1,rounds+1,emitted+r+1,nt,na,nb)
    rec(0,0,1,0,0,[0,0],[0,0],{})
    return out
