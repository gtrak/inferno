import itertools, sys
sys.setrecursionlimit(1000000)
exec(open('/tmp/chooser-sim/trace.py').read().split("AGG={")[0])

PROMPTS = {}
PROMPTS['A'] = dict(tokens=24, arms=[
    ('k1',1,13,[13],[11],24),
    ('k2',2,10,[10,8],[8,6],24),
    ('k3',3,8,[8,6,5],[6,5,5],24),
    ('k4',4,8,[8,6,4,4],[6,4,4,4],26),
    ('k8',8,6,[6,4,3,3,3,3,2,1],[4,3,3,3,3,2,1,1],26),
])
PROMPTS['B'] = dict(tokens=24, arms=[
    ('k1',1,13,[13],[11],24),
    ('k2',2,8,[8,8],[8,7],23),
    ('k3',3,8,[8,7,5],[7,5,4],24),
    ('k4',4,8,[8,6,4,4],[6,4,4,3],25),
    ('k8',8,6,[6,5,4,4,3,3,1],[5,4,4,3,3,1,0],26),
])
PROMPTS['structured'] = dict(tokens=32, arms=[
    ('k1',1,17,[17],[14],31),
    ('k2',2,14,[14,11],[11,6],31),
    ('k3',3,11,[11,9,7],[9,7,6],33),
    ('k4',4,11,[11,8,6,5],[8,6,5,5],35),
    ('k8',8,10,[10,8,5,4,4,2,2,2],[8,5,4,4,2,2,2,2],39),
])
AGG={'A':([10,5],[8,5]),'B':([10,5],[8,5]),'structured':([15,7],[11,5])}
AK={'A':[1,1,1,1,1,2,2,2,2,2],'B':[1,1,2,1,2,2,2,2,2,2],'structured':[1,1,2,2,2,2,2,2,2,2,2,2,1,1,1]}

def trace_assignments(seq):
    asg={}
    for s,k,r in seq:
        for i in range(r): asg[(s,i)]=True
        if r<k: asg[(s,r)]=False
    return asg

def feasible(name, base_assign):
    spec=PROMPTS[name]; tokens=spec['tokens']; arms=spec['arms']
    assign=dict(base_assign)
    def arm_status(arm):
        nm,k,rt,tt,ac,em=arm
        s=0;gen=1;rounds=0;emitted=0
        tested=[0]*k;accepted=[0]*k
        while gen<tokens:
            r=0
            for i in range(k):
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
        if (tested[:len(tt)]!=tt) or any(tested[len(tt):]) or (accepted[:len(ac)]!=ac) or any(accepted[len(ac):]): return ('bad',)
        if rounds!=rt or emitted!=em: return ('bad',)
        return ('ok',)
    def dfs(depth=0):
        need=None
        for arm in arms:
            st=arm_status(arm)
            if st[0]=='bad': return False
            if st[0]=='need' and need is None: need=st[1]
        if need is None: return True
        for val in (True,False):
            assign[need]=val
            if dfs(depth+1): return True
            del assign[need]
        return False
    ok=dfs()
    return ok, assign

for name in ['A','B','structured']:
    res=[]
    # regenerate traces (reuse enumerate_traces by importing its code)
    AGG_=AGG[name]
    # inline enumerate
    def enumerate_traces2():
        ak=AK[name]; n=len(ak); out=[]
        agg_t, agg_a = AGG[name]
        def rec(idx,a,tested,accepted,seq,s):
            if idx==n:
                out.append(list(seq)); return
            if depth(a,2)!=ak[idx]: return
            k=ak[idx]
            for r in range(k+1):
                nt=tested[:]; na=accepted[:]
                for i in range(min(r+1,k)): nt[i]+=1
                for i in range(r): na[i]+=1
                if nt[0]>agg_t[0] or na[0]>agg_a[0]: continue
                if nt[1]>agg_t[1] or na[1]>agg_a[1]: continue
                a2=a[:]; obs(a2,k,r); seq.append((s,k,r))
                rec(idx+1,a2,nt,na,seq,s+r+1)
                seq.pop()
        rec(0,[0.5]*8,[0]*8,[0]*8,[],0)
        return out
    candidates=[]
    for seq in enumerate_traces2():
        tested=[0,0];acc=[0,0]
        for s,k,r in seq:
            for i in range(min(r+1,k)): tested[i]+=1
            for i in range(r): acc[i]+=1
        if tested==AGG[name][0] and acc==AGG[name][1]:
            candidates.append(seq)
    ok_candidates=[]
    for seq in candidates:
        base=trace_assignments(seq)
        ok,_=feasible(name,base)
        if ok: ok_candidates.append(seq)
    print("====",name,"candidates",len(candidates),"feasible with fixed arms",len(ok_candidates))
    for seq in ok_candidates[:8]:
        print("  r:",[r for s,k,r in seq],"states:",[s for s,k,r in seq])
