import sys
sys.setrecursionlimit(1000000)
ARMS={
 'A':dict(tokens=24, walls={1:26.20,2:32.09,3:37.34}, arms=[
    ('k1',1,13,[13],[11],24),('k2',2,10,[10,8],[8,6],24),('k3',3,8,[8,6,5],[6,5,5],24),
    ('k4',4,8,[8,6,4,4],[6,4,4,4],26),('k8',8,6,[6,4,3,3,3,3,2,1],[4,3,3,3,3,2,1,1],26)],
    adapt_k=[1,1,1,1,1,2,2,2,2,2], adapt_t=[10,5], adapt_a=[8,5], adapt_e=23),
 'B':dict(tokens=24, walls={1:26.05,2:32.01,3:37.90}, arms=[
    ('k1',1,13,[13],[11],24),('k2',2,8,[8,8],[8,7],23),('k3',3,8,[8,7,5],[7,5,4],24),
    ('k4',4,8,[8,6,4,4],[6,4,4,3],25),('k8',8,6,[6,5,4,4,3,3,1],[5,4,4,3,3,1,0],26)],
    adapt_k=[1,1,2,1,2,2,2,2,2,2], adapt_t=[10,5], adapt_a=[8,5], adapt_e=23),
}
# Served cost: fixed 19.9 + advance .96 + draft 1.42 + row 6.5*decay1.0 -> R(k)=20.86+7.92k
def rn(k): return 20.86 + 7.92*k
C = rn(2)/rn(1) - 1.0
print("cost R1 %.3f R2 %.3f c=%.5f"%(rn(1),rn(2),C))
PRIOR=[0.5,0.74,0.74,0.74,0.74,0.74,0.74,0.74]
RATE=0.25
def et(a,k):
    tot=1.0;reach=1.0
    for i in range(k): reach*=a[i]; tot+=reach
    return tot
def depth(a,kmax=2):
    best=1;bv=rn(1)/et(a,1)
    for k in range(2,kmax+1):
        v=rn(k)/et(a,k)
        if v<bv: best=k;bv=v
    return best
def obs(a,drafts,drafted):
    for i in range(min(drafted+1,drafts)):
        o=1.0 if i<drafted else 0.0
        a[i]=(1-RATE)*a[i]+RATE*o

def feasible(name, base, memo=None):
    spec=ARMS[name]; tokens=spec['tokens']
    key0=tuple(sorted(base.items()))
    if memo is not None and key0 in memo: return memo[key0]
    assign=dict(base)
    def check_fixed(arm):
        nm,kk,rt,tt,ac,em=arm
        s=0;gen=1;rounds=0;emitted=0
        tested=[0]*kk;accepted=[0]*kk
        while gen<tokens:
            r=0
            for i in range(kk):
                tested[i]+=1
                if tested[i]>tt[i]: return ('bad',)
                key=(s,i)
                if key not in assign: return ('need',key)
                if assign[key]:
                    accepted[i]+=1;r+=1
                    if accepted[i]>ac[i]: return ('bad',)
                else: break
            emitted+=r+1;gen+=r+1;s+=r+1;rounds+=1
            if rounds>rt or emitted>em: return ('bad',)
        if rounds!=rt or emitted!=em: return ('bad',)
        if tested[:len(tt)]!=tt or any(tested[len(tt):]): return ('bad',)
        if accepted[:len(ac)]!=ac or any(accepted[len(ac):]): return ('bad',)
        return ('ok',)
    def check_adapt():
        ak=spec['adapt_k']; at=spec['adapt_t']; aa=spec['adapt_a']; ae=spec['adapt_e']
        s=0;gen=1;rounds=0;emitted=0
        tested=[0]*8;accepted=[0]*8
        while gen<tokens:
            if rounds>=len(ak): return ('bad',)
            kk=ak[rounds];r=0
            for i in range(kk):
                tested[i]+=1;key=(s,i)
                if key not in assign: return ('need',key)
                if assign[key]: accepted[i]+=1;r+=1
                else: break
            emitted+=r+1;gen+=r+1;s+=r+1;rounds+=1
            if emitted>ae: return ('bad',)
        if rounds!=len(ak) or emitted!=ae: return ('bad',)
        for i in range(2):
            if tested[i]!=at[i] or accepted[i]!=aa[i]: return ('bad',)
        return ('ok',)
    def dfs():
        need=None
        for arm in spec['arms']:
            st=check_fixed(arm)
            if st[0]=='bad': return False
            if st[0]=='need' and need is None: need=st[1]
        st=check_adapt()
        if st[0]=='bad': return False
        if st[0]=='need' and need is None: need=st[1]
        if need is None: return True
        for val in (True,False):
            assign[need]=val
            if dfs(): return True
            del assign[need]
        return False
    res=dfs()
    if memo is not None: memo[key0]=res
    return res

def chooser_traces(name):
    spec=ARMS[name]; tokens=spec['tokens']
    traces=[]
    memo={}
    calls=[0]
    def rec(s,gen,seq,base,a):
        if gen>=tokens:
            calls[0]+=1
            if feasible(name,base,memo):
                traces.append((list(seq),dict(base)))
            return
        k=depth(a,2)
        for r in range(k+1):
            nb=dict(base); ok=True
            for j in range(r):
                key=(s,j)
                if nb.get(key,True) is False: ok=False;break
                nb[key]=True
            if not ok: continue
            if r<k:
                key=(s,r)
                if nb.get(key,False) is True: ok=False
                nb[key]=False
            if not ok: continue
            a2=a[:]; obs(a2,k,r)
            seq.append((s,k,r))
            rec(s+r+1,gen+r+1,seq,nb,a2)
            seq.pop()
    rec(0,1,[],{},PRIOR[:])
    return traces,calls[0]

if __name__=='__main__':
    for name in ['A','B']:
        trs,calls=chooser_traces(name)
        print("====",name,"feasible chooser traces",len(trs),"leaf calls",calls)
        rates={}
        for seq,base in trs:
            sumR=sum(ARMS[name]['walls'][k] for s,k,r in seq)
            rounds=len(seq)
            rate=1000*(ARMS[name]['tokens']-1)/sumR
            kseq=tuple(k for s,k,r in seq)
            key=(rounds,kseq,round(rate,1))
            rates.setdefault(key,0); rates[key]+=1
        for key,cnt in sorted(rates.items())[:40]:
            print("  ",key,"count",cnt)
