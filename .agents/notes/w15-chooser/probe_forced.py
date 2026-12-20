import sys, itertools
sys.setrecursionlimit(1000000)
ARMS={
 'A':dict(tokens=24, arms=[
    ('k1',1,13,[13],[11],24),
    ('k2',2,10,[10,8],[8,6],24),
    ('k3',3,8,[8,6,5],[6,5,5],24),
    ('k4',4,8,[8,6,4,4],[6,4,4,4],26),
    ('k8',8,6,[6,4,3,3,3,3,2,1],[4,3,3,3,3,2,1,1],26),
 ], adapt_k=[1,1,1,1,1,2,2,2,2,2], adapt_t=[10,5], adapt_a=[8,5], adapt_e=23),
 'B':dict(tokens=24, arms=[
    ('k1',1,13,[13],[11],24),
    ('k2',2,8,[8,8],[8,7],23),
    ('k3',3,8,[8,7,5],[7,5,4],24),
    ('k4',4,8,[8,6,4,4],[6,4,4,3],25),
    ('k8',8,6,[6,5,4,4,3,3,1],[5,4,4,3,3,1,0],26),
 ], adapt_k=[1,1,2,1,2,2,2,2,2,2], adapt_t=[10,5], adapt_a=[8,5], adapt_e=23),
}
def feasible(name, base, collect=None):
    spec=ARMS[name]; tokens=spec['tokens']
    assign=dict(base)
    def check_fixed(arm):
        nm2,kk,rt2,tt2,ac2,em2=arm
        s=0;gen=1;rounds=0;emitted=0
        tested=[0]*kk;accepted=[0]*kk
        while gen<tokens:
            r=0
            for i in range(kk):
                tested[i]+=1
                if tested[i]>tt2[i]: return ('bad',)
                key=(s,i)
                if key not in assign: return ('need',key)
                if assign[key]:
                    accepted[i]+=1;r+=1
                    if accepted[i]>ac2[i]: return ('bad',)
                else: break
            emitted+=r+1;gen+=r+1;s+=r+1;rounds+=1
            if rounds>rt2 or emitted>em2: return ('bad',)
        if rounds!=rt2 or emitted!=em2: return ('bad',)
        if tested[:len(tt2)]!=tt2 or any(tested[len(tt2):]): return ('bad',)
        if accepted[:len(ac2)]!=ac2 or any(accepted[len(ac2):]): return ('bad',)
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
        if need is None:
            if collect is not None: collect.update(assign.items())
            return True
        for val in (True,False):
            assign[need]=val
            if dfs(): return True
            del assign[need]
        return False
    return dfs()

def arm_trace_vars(name):
    # collect vars from all feasible traces of each arm? expensive; instead sample: collect from one feasible solution per arm with different branch orders.
    spec=ARMS[name]
    return set()

for name in ['A','B']:
    ok=feasible(name,{})
    print(name,"feasible baseline:",ok)
    # discover which variables are forced by testing a grid of plausible vars (s up to 24, i up to 4) that appear in short paths
    forced={}
    # First gather candidate vars from successful solutions found by greedy variants: run feasible with collect for several variable orderings
    coll=set()
    feasible(name, {}, coll)
    # Also collect from extreme assignments for each position? Instead test every (s,i) s in 0..24 i in 0..3 for whether either value is infeasible
    for s in range(0,25):
        for i in range(0,4):
            canT=feasible(name,{(s,i):True})
            canF=feasible(name,{(s,i):False})
            if not canT and not canF:
                forced[(s,i)]='CONTRA'
            elif canT and not canF:
                forced[(s,i)]=True
            elif canF and not canT:
                forced[(s,i)]=False
            # else free or irrelevant
    print("forced values among s<25,i<4:")
    for s in range(0,25):
        vals=[]
        for i in range(4):
            v=forced.get((s,i),'?')
            vals.append({True:'1',False:'0','CONTRA':'X','?':'?'}[v])
        print('  s%02d %s'%(s,''.join(vals)))
