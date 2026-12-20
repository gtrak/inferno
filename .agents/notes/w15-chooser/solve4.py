import sys
sys.setrecursionlimit(1000000)
PROMPTS = {}
PROMPTS['A'] = dict(tokens=24, arms=[
    ('k1',1,13,[13],[11],24),
    ('k2',2,10,[10,8],[8,6],24),
    ('k3',3,8,[8,6,5],[6,5,5],24),
    ('k4',4,8,[8,6,4,4],[6,4,4,4],26),
    ('k8',8,6,[6,4,3,3,3,3,2,1],[4,3,3,3,3,2,1,1],26),
], adapt_k=[1,1,1,1,1,2,2,2,2,2], adapt_tested=[10,5], adapt_acc=[8,5], adapt_emitted=23)
PROMPTS['B'] = dict(tokens=24, arms=[
    ('k1',1,13,[13],[11],24),
    ('k2',2,8,[8,8],[8,7],23),
    ('k3',3,8,[8,7,5],[7,5,4],24),
    ('k4',4,8,[8,6,4,4],[6,4,4,3],25),
    ('k8',8,6,[6,5,4,4,3,3,1],[5,4,4,3,3,1,0],26),
], adapt_k=[1,1,2,1,2,2,2,2,2,2], adapt_tested=[10,5], adapt_acc=[8,5], adapt_emitted=23)
PROMPTS['structured'] = dict(tokens=32, arms=[
    ('k1',1,17,[17],[14],31),
    ('k2',2,14,[14,11],[11,6],31),
    ('k3',3,11,[11,9,7],[9,7,6],33),
    ('k4',4,11,[11,8,6,5],[8,6,5,5],35),
    ('k8',8,10,[10,8,5,4,4,2,2,2],[8,5,4,4,2,2,2,2],39),
], adapt_k=[1,1,2,2,2,2,2,2,2,2,2,2,1,1,1], adapt_tested=[15,7], adapt_acc=[11,5], adapt_emitted=31)

def solve(name):
    spec=PROMPTS[name]; tokens=spec['tokens']; arms=spec['arms']
    ak=spec['adapt_k']; at=spec['adapt_tested']; aa=spec['adapt_acc']; ae=spec['adapt_emitted']
    assign={}; calls=[0]
    def sim_fixed_status(arm):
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
        if (rounds,emitted,tested,accepted)!=(rt,em,tt,ac): return ('bad',)
        return ('ok',)
    def sim_adapt_status():
        s=0;gen=1;rounds=0;emitted=0
        tested=[0]*8;accepted=[0]*8
        while gen<tokens:
            if rounds>=len(ak): return ('bad',)
            k=ak[rounds];r=0
            for i in range(k):
                tested[i]+=1;key=(s,i)
                if key not in assign: return ('need',key)
                if assign[key]:
                    accepted[i]+=1;r+=1
                else: break
            emitted+=r+1;gen+=r+1;s+=r+1;rounds+=1
            if emitted>ae: return ('bad',)
        if rounds!=len(ak) or emitted!=ae: return ('bad',)
        for i in range(2):
            if tested[i]!=at[i] or accepted[i]!=aa[i]: return ('bad',)
        return ('ok',)
    def dfs():
        calls[0]+=1
        need=None
        for arm in arms:
            st=sim_fixed_status(arm)
            if st[0]=='bad': return False
            if st[0]=='need' and need is None: need=st[1]
        st=sim_adapt_status()
        if st[0]=='bad': return False
        if st[0]=='need' and need is None: need=st[1]
        if need is None: return True
        for val in (True,False):
            assign[need]=val
            if dfs(): return True
            del assign[need]
        return False
    ok=dfs()
    return ok,assign,calls[0]

for name in ['A','B','structured']:
    ok,assign,calls=solve(name)
    print('====',name,'solved' if ok else 'FAILED','calls',calls,'known',len(assign))
    if ok:
        with open(f'/tmp/chooser-sim/accept-{name}.txt','w') as f:
            for (s,i),v in sorted(assign.items()): f.write(f'{s} {i} {1 if v else 0}\n')
        maxs=max(s for s,i in assign)
        for s in range(maxs+1):
            vals=''.join('1' if assign.get((s,i),False) else ('0' if (s,i) in assign else '?') for i in range(8))
            print(' s%02d %s' % (s,vals))
