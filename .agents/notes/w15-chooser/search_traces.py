import sys
sys.setrecursionlimit(1000000)
# Measured arms per prompt (per-request totals derived from W13-KDEPTH / W15-SERVED tables).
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
def feasible(name, base):
    spec=ARMS[name]; tokens=spec['tokens']; assign=dict(base)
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
    return dfs()

def find_traces(name, budget, maxk, startk=None):
    spec=ARMS[name]; tokens=spec['tokens']; walls=spec['walls']
    out=[]
    seen=set()
    def rec(s,gen,sumR,seq,base):
        if sumR>budget: return
        if gen>=tokens:
            key=(tuple((k,r) for k,r in seq))
            if key in seen: return
            seen.add(key)
            if feasible(name, base):
                out.append((list(seq),sumR))
            return
        # bound: remaining tokens gen..tokens need at least ceil((tokens-gen)/(maxk+1)) rounds
        kchoices=range(1,maxk+1)
        if len(seq)==0 and startk is not None: kchoices=[startk]
        for k in kchoices:
            if sumR + walls[k] > budget and gen < tokens:
                # maybe still needed; if adding exceeds budget prune
                pass
            for r in range(k+1):
                if sumR+walls[k] > budget: continue
                nb=dict(base)
                ok=True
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
                seq.append((k,r))
                rec(s+r+1,gen+r+1,sumR+walls[k],seq,nb)
                seq.pop()
    rec(0,1,0.0,[],{})
    return out

if __name__=='__main__':
    name=sys.argv[1]; budget=float(sys.argv[2]); maxk=int(sys.argv[3])
    trs=find_traces(name,budget,maxk)
    print(name,"budget",budget,"maxk",maxk,"feasible traces:",len(trs))
    from collections import Counter
    kc=Counter()
    for seq,sumR in trs:
        kseq=tuple(k for k,r in seq)
        kc[kseq]+=1
    for kseq,cnt in kc.most_common(25):
        sumR=sum(ARMS[name]['walls'][k] for k in kseq)
        print("  rounds",len(kseq),"rate %.2f"%(1000*(ARMS[name]['tokens']-1)/sumR),"kseq",kseq,"count",cnt)
