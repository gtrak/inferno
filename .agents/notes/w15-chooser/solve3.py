import sys
sys.setrecursionlimit(1000000)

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

FIXED=41.7; ROW=13.2; DECAY=0.73; DRAFT=1.46; ADV=0.87
def added_rows(rows):
    t=0.0; row=ROW
    for _ in range(1,rows): t+=row; row*=DECAY
    return t
def round_ns(k): return FIXED + added_rows(k+1) + ADV + k*DRAFT
def expected_tokens(alphas,k):
    total=1.0; reach=1.0
    for i in range(k): reach*=alphas[i]; total+=reach
    return total
def chooser_current(k_max):
    def choose(st):
        alphas=st.get('alphas',[0.5]*8)
        best=1; bestv=round_ns(1)/expected_tokens(alphas,1)
        for k in range(2,k_max+1):
            v=round_ns(k)/expected_tokens(alphas,k)
            if v<bestv: best=k; bestv=v
        return best
    return choose
def obs_current(st,drafts,drafted):
    if 'alphas' not in st: st['alphas']=[0.5]*8
    for i in range(min(drafted+1,drafts)):
        o=1.0 if i<drafted else 0.0
        st['alphas'][i]=0.75*st['alphas'][i]+0.25*o

def solve(prompt_name, use_adaptive=True):
    spec=PROMPTS[prompt_name]; tokens=spec['tokens']; arms=spec['arms']
    assign={}; calls=[0]
    ad=ADAPT[prompt_name]

    def arm_status(arm):
        name,k,rounds_t,tested_t,acc_t,emitted_t=arm
        s=0; gen=1; rounds=0; emitted=0
        tested=[0]*k; accepted=[0]*k
        while gen < tokens:
            r=0
            for i in range(k):
                tested[i]+=1
                if tested[i] > tested_t[i]: return ('bad',)
                key=(s,i)
                if key not in assign: return ('need',key)
                if assign[key]:
                    accepted[i]+=1; r+=1
                    if accepted[i] > acc_t[i]: return ('bad',)
                else:
                    break
            emitted+=r+1; gen+=r+1; s+=r+1; rounds+=1
            if rounds>rounds_t or emitted>emitted_t: return ('bad',)
        if (rounds,emitted,tested,accepted)!=(rounds_t,emitted_t,tested_t,acc_t):
            return ('bad',)
        return ('ok',)

    def policy_status(chooser, obs, expected):
        s=0; gen=1; rounds=0; emitted=0
        tested=[0]*8; accepted=[0]*8; st={}
        while gen < tokens:
            k=chooser(st)
            r=0
            for i in range(k):
                tested[i]+=1
                if i<2 and tested[i] > expected['tested'][i]: return ('bad',)
                key=(s,i)
                if key not in assign: return ('need',key)
                if assign[key]:
                    accepted[i]+=1; r+=1
                    if i<2 and accepted[i]>expected['accepted'][i]: return ('bad',)
                else: break
            obs(st,k,r)
            emitted+=r+1; gen+=r+1; s+=r+1; rounds+=1
            if rounds>expected['rounds'] or emitted>expected['emitted']: return ('bad',)
        if rounds!=expected['rounds'] or emitted!=expected['emitted']: return ('bad',)
        for i in range(2):
            if tested[i]!=expected['tested'][i] or accepted[i]!=expected['accepted'][i]:
                return ('bad',)
        return ('ok',)

    def dfs():
        calls[0]+=1
        need_key=None
        for arm in arms:
            st=arm_status(arm)
            if st[0]=='bad': return False
            if st[0]=='need' and need_key is None: need_key=st[1]
        if use_adaptive:
            pst=policy_status(chooser_current(2), obs_current, ad)
            if pst[0]=='bad': return False
            if pst[0]=='need' and need_key is None: need_key=pst[1]
        if need_key is None: return True
        for val in (True,False):
            assign[need_key]=val
            if dfs(): return True
            del assign[need_key]
        return False

    ok=dfs()
    return ok, assign, calls[0]

if __name__=='__main__':
    name=sys.argv[1] if len(sys.argv)>1 else 'A'
    use_ad = (len(sys.argv)<3 or sys.argv[2]!='noad')
    ok,assign,calls=solve(name, use_ad)
    print(name, 'solved' if ok else 'FAILED', 'calls', calls, 'known', len(assign), 'use_adaptive', use_ad)
    if ok:
        with open(f'/tmp/chooser-sim/accept-{name}.txt','w') as f:
            for (s,i),v in sorted(assign.items()):
                f.write(f'{s} {i} {1 if v else 0}\n')
        maxs=max(s for s,i in assign)
        for s in range(maxs+1):
            vals=''.join('1' if assign.get((s,i),False) else ('0' if (s,i) in assign else '?') for i in range(8))
            print(' s%02d %s' % (s, vals))
