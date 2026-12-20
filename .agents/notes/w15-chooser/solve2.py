import sys
sys.setrecursionlimit(100000)

PROMPTS = {}
PROMPTS['A'] = dict(tokens=24, arms=[
    ('k1', 1, 13, [13], [11], 24),
    ('k2', 2, 10, [10,8], [8,6], 24),
    ('k3', 3, 8, [8,6,5], [6,5,5], 24),
    ('k4', 4, 8, [8,6,4,4], [6,4,4,4], 26),
    ('k8', 8, 6, [6,4,3,3,3,3,2,1], [4,3,3,3,3,2,1,1], 26),
])
PROMPTS['B'] = dict(tokens=24, arms=[
    ('k1', 1, 13, [13], [11], 24),
    ('k2', 2, 8, [8,8], [8,7], 23),
    ('k3', 3, 8, [8,7,5], [7,5,4], 24),
    ('k4', 4, 8, [8,6,4,4], [6,4,4,3], 25),
    ('k8', 8, 6, [6,5,4,4,3,3,1], [5,4,4,3,3,1,0], 26),
])
PROMPTS['structured'] = dict(tokens=32, arms=[
    ('k1', 1, 17, [17], [14], 31),
    ('k2', 2, 14, [14,11], [11,6], 31),
    ('k3', 3, 11, [11,9,7], [9,7,6], 33),
    ('k4', 4, 11, [11,8,6,5], [8,6,5,5], 35),
    ('k8', 8, 10, [10,8,5,4,4,2,2,2], [8,5,4,4,2,2,2,2], 39),
])
ADAPT = {
 'A': dict(rounds=10, emitted=23, tested=[10,5], accepted=[8,5]),
 'B': dict(rounds=10, emitted=23, tested=[10,5], accepted=[8,5]),
 'structured': dict(rounds=15, emitted=31, tested=[15,7], accepted=[11,5]),
}
# also the auto arm structured constraint: 13 rounds, suffix rounds 30/78 total -> per req 5 suffix rounds, 13 rounds.
# We don't have suffix attention; ignore for now.

FIXED=41.7; ROW=13.2; DECAY=0.73; DRAFT=1.46; ADV=0.87
def added_rows(rows):
    t=0.0; row=ROW
    for _ in range(1,rows):
        t+=row; row*=DECAY
    return t
def round_ns(k):
    return FIXED + added_rows(k+1) + ADV + k*DRAFT
def expected_tokens(alphas, k):
    total=1.0; reach=1.0
    for i in range(k):
        reach*=alphas[i]; total+=reach
    return total
def depth_min(alphas, k_max, cost=round_ns):
    best=1; bestv=cost(1)/expected_tokens(alphas,1)
    for k in range(2,k_max+1):
        v=cost(k)/expected_tokens(alphas,k)
        if v < bestv:
            best=k; bestv=v
    return best
def chooser_current(k_max):
    def choose(st):
        return depth_min(st.get('alphas',[0.5]*8), k_max)
    return choose
def obs_current(st, drafts, drafted):
    if 'alphas' not in st: st['alphas']=[0.5]*8
    tested=min(drafted+1,drafts)
    for i in range(tested):
        o=1.0 if i<drafted else 0.0
        st['alphas'][i]=0.75*st['alphas'][i]+0.25*o

def simulate_known(accept, k, tokens):
    s=0; gen=1; rounds=0; emitted=0
    tested=[0]*k; accepted=[0]*k
    while gen < tokens:
        r=0
        for i in range(k):
            tested[i]+=1
            if accept[(s,i)]:
                accepted[i]+=1; r+=1
            else: break
        emitted+=r+1; gen+=r+1; s+=r+1; rounds+=1
        if rounds>10000: raise RuntimeError('loop')
    return rounds, emitted, tested, accepted

def solve(prompt_name):
    spec=PROMPTS[prompt_name]; tokens=spec['tokens']; arms=spec['arms']
    assign={}; calls=[0]

    def arm_status(arm):
        """returns ('need', key) or ('ok',) or ('bad',)"""
        name,k,rounds_t,tested_t,acc_t,emitted_t = arm
        s=0; gen=1; rounds=0; emitted=0
        tested=[0]*k; accepted=[0]*k
        while gen < tokens:
            r=0
            for i in range(k):
                tested[i]+=1
                key=(s,i)
                if key not in assign:
                    return ('need', key)
                if assign[key]:
                    accepted[i]+=1; r+=1
                else: break
            emitted+=r+1; gen+=r+1; s+=r+1; rounds+=1
            if rounds>10000: return ('bad',)
        if (rounds,emitted,tested,accepted)!=(rounds_t,emitted_t,tested_t,acc_t):
            return ('bad',)
        return ('ok',)

    def policy_status(chooser, obs, tokens, expected):
        s=0; gen=1; rounds=0; emitted=0
        tested=[0]*8; accepted=[0]*8; st={}
        while gen < tokens:
            k=chooser(st)
            r=0
            for i in range(k):
                tested[i]+=1
                key=(s,i)
                if key not in assign:
                    return ('need', key)
                if assign[key]:
                    accepted[i]+=1; r+=1
                else: break
            obs(st,k,r)
            emitted+=r+1; gen+=r+1; s+=r+1; rounds+=1
            if rounds>10000: return ('bad',)
        if expected is None: return ('ok',)
        if rounds!=expected['rounds'] or emitted!=expected['emitted']: return ('bad',)
        if tested[:len(expected['tested'])]!=expected['tested']: return ('bad',)
        if accepted[:len(expected['accepted'])]!=expected['accepted']: return ('bad',)
        return ('ok',)

    def dfs():
        calls[0]+=1
        # check all arms; collect first need
        need_key=None
        for arm in arms:
            st=arm_status(arm)
            if st[0]=='bad': return False
            if st[0]=='need' and need_key is None:
                need_key=st[1]
        # check current adaptive chooser as constraint
        pst=policy_status(chooser_current(2), obs_current, tokens, ADAPT[prompt_name])
        if pst[0]=='bad': return False
        if pst[0]=='need' and need_key is None:
            need_key=pst[1]
        if need_key is None:
            return True
        for val in (True, False):
            assign[need_key]=val
            if dfs(): return True
            del assign[need_key]
        return False

    ok=dfs()
    return ok, assign, calls[0]

if __name__=='__main__':
    for name in ['A','B','structured']:
        ok,assign,calls=solve(name)
        print(name, 'solved' if ok else 'FAILED', 'calls', calls, 'known', len(assign))
        if ok:
            with open(f'/tmp/chooser-sim/accept-{name}.txt','w') as f:
                for (s,i),v in sorted(assign.items()):
                    f.write(f'{s} {i} {1 if v else 0}\n')
            maxs=max(s for s,i in assign)
            for s in range(maxs+1):
                vals=''.join('1' if assign.get((s,i),False) else '?' for i in range(8))
                print(' s%02d %s' % (s, vals))
