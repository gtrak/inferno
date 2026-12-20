import sys
sys.setrecursionlimit(100000)

# Per-prompt, per-arm expected per-request totals derived from W13-KDEPTH / W15-SERVED tables.
# Each arm: name, fixed_k (or None for current adaptive), rounds, tested list, accepted list, emitted
# (all per request; counters are 6 identical samples).
def parse(prompt):
    ...
PROMPTS = {}

# A: tokens 24 (streamed after first 23)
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
# current adaptive arm constraints: per-request (tested p1, acc p1, tested p2, acc p2, rounds, emitted)
ADAPT = {
 'A': dict(rounds=10, emitted=23, tested=[10,5], accepted=[8,5]),
 'B': dict(rounds=10, emitted=23, tested=[10,5], accepted=[8,5]),
 'structured': dict(rounds=15, emitted=31, tested=[15,7], accepted=[11,5]),
}

def run_fixed(accept, k, tokens):
    s = 0
    gen = 1  # first token from prefill
    rounds = 0
    tested = [0]*(k)
    accepted = [0]*(k)
    emitted = 0
    visited = []
    while gen < tokens:
        # round at state s with depth k
        r = 0
        for i in range(k):
            tested[i] += 1
            a = accept[(s,i)]
            if a:
                accepted[i] += 1
                r += 1
            else:
                break
        visited.append((s,k,r))
        emitted += r+1
        gen += r+1
        s += r+1
        rounds += 1
        if rounds > 1000:
            raise RuntimeError('loop')
    return dict(rounds=rounds, tested=tested, accepted=accepted, emitted=emitted, visited=visited)

def run_policy(accept, chooser, tokens):
    # chooser(state) -> k ; state is a dict we maintain
    s = 0
    gen = 1
    rounds = 0
    tested = [0]*8
    accepted = [0]*8
    emitted = 0
    visited = []
    st = {}
    while gen < tokens:
        k = chooser(st)
        r = 0
        for i in range(k):
            tested[i] += 1
            a = accept[(s,i)]
            if a:
                accepted[i] += 1
                r += 1
            else:
                break
        visited.append((s,k,r))
        # observe (k, r) into chooser state
        chooser_observe(st, k, r)
        emitted += r+1
        gen += r+1
        s += r+1
        rounds += 1
        if rounds > 1000: raise RuntimeError('loop')
    return dict(rounds=rounds, tested=tested, accepted=accepted, emitted=emitted, visited=visited)

# ---- current adaptive chooser, mirror of speculate.rs ----
import math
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
        reach*=alphas[i]
        total+=reach
    return total
def depth_current(alphas, k_max):
    best=1; bestv=round_ns(1)/expected_tokens(alphas,1)
    for k in range(2,k_max+1):
        v=round_ns(k)/expected_tokens(alphas,k)
        if v < bestv:
            best=k; bestv=v
    return best
def chooser_current_new(k_max):
    def choose(st):
        alphas = st.get('alphas', [0.5]*8)
        return depth_current(alphas, k_max)
    return choose
def chooser_observe(st, drafts, drafted):
    if 'alphas' not in st: st['alphas']=[0.5]*8
    tested = min(drafted+1, drafts)
    for i in range(tested):
        obs = 1.0 if i < drafted else 0.0
        st['alphas'][i] = 0.75*st['alphas'][i] + 0.25*obs

# verify constants
print("round_ns(1)=%.4f ns(2)=%.4f ratio=%.5f thresh(a1=.5)=%.5f" % (round_ns(1)/1e6, round_ns(2)/1e6, round_ns(2)/round_ns(1), (round_ns(2)/round_ns(1)-1)/ (1-(round_ns(2)/round_ns(1)-1)) if False else 0))

# ---- solver ----
def solve(prompt_name):
    spec = PROMPTS[prompt_name]
    tokens = spec['tokens']
    arms = spec['arms']
    memo = {}
    assign = {}
    call_count = [0]

    def arm_ok_or_need(arm):
        name,k,rounds,tested_t,acc_t,emitted_t = arm
        # simulate asking for unknowns
        def query(key):
            if key in assign: return assign[key]
            raise KeyError(key)
        s=0; gen=1; rounds=0; emitted=0
        tested=[0]*k; accepted=[0]*k
        while gen < tokens:
            r=0
            for i in range(k):
                tested[i]+=1
                a=query((s,i))
                if a:
                    accepted[i]+=1; r+=1
                else: break
            emitted += r+1; gen += r+1; s += r+1; rounds += 1
            if rounds>1000: return False
        # compare
        if rounds != rounds_t: return False
        if emitted != emitted_t: return False
        if tested != tested_t: return False
        if accepted != acc_t: return False
        return True

    def constraints_hold():
        # also check current adaptive arm with the current chooser
        try:
            out = run_policy_query(chooser_current_new(2), tokens, assign)
        except KeyError:
            return None  # unknown pending
        if out is None: return None
        ad = ADAPT[prompt_name]
        if out['rounds'] != ad['rounds'] or out['emitted'] != ad['emitted']: return False
        if out['tested'][:2] != ad['tested'] or out['accepted'][:2] != ad['accepted']: return False
        return True

    def run_policy_query(chooser, tokens, assign):
        s=0; gen=1; rounds=0; emitted=0
        tested=[0]*8; accepted=[0]*8
        st={}
        while gen < tokens:
            k=chooser(st)
            r=0
            for i in range(k):
                key=(s,i)
                if key not in assign:
                    raise KeyError(key)
                tested[i]+=1
                if assign[key]:
                    accepted[i]+=1; r+=1
                else: break
            chooser_observe(st,k,r)
            emitted+=r+1; gen+=r+1; s+=r+1; rounds+=1
            if rounds>1000: return None
        return dict(rounds=rounds,tested=tested,accepted=accepted,emitted=emitted)

    def step():
        call_count[0]+=1
        # find an unknown needed by an arm
        for arm in arms:
            name,k,rounds,tested_t,acc_t,emitted_t=arm
            # simulate up to unknown or end
            s=0; gen=1; rounds=0; emitted=0
            tested=[0]*k; accepted=[0]*k
            unknown=None
            failed=False
            while gen < tokens:
                r=0
                for i in range(k):
                    tested[i]+=1
                    key=(s,i)
                    if key not in assign:
                        unknown=key; break
                    if assign[key]:
                        accepted[i]+=1; r+=1
                    else: break
                if unknown: break
                emitted += r+1; gen += r+1; s += r+1; rounds += 1
                if rounds>1000: failed=True; break
            if failed: return None
            if unknown:
                # branch
                for val in (True, False):
                    assign[unknown]=val
                    if check_partial_arms(unknown) and solve_recurse():
                        return True
                    del assign[unknown]
                return False
            else:
                # completed this arm; verify
                if rounds != rounds_t or emitted != emitted_t or tested != tested_t or accepted != acc_t:
                    return False
        # all arms complete; check adaptive
        try:
            out = run_policy_query(chooser_current_new(2), tokens, assign)
        except KeyError as e:
            key = e.args[0]
            for val in (True, False):
                assign[key]=val
                if solve_recurse(): return True
                del assign[key]
            return False
        ad=ADAPT[prompt_name]
        if out['rounds']!=ad['rounds'] or out['emitted']!=ad['emitted']:
            return False
        if out['tested'][:2]!=ad['tested'] or out['accepted'][:2]!=ad['accepted']:
            return False
        return True

    def check_partial_arms(_key):
        # quick check: for each arm, simulate until unknown/end and if end verify
        for arm in arms:
            name,k,rounds_t,tested_t,acc_t,emitted_t=arm
            s=0; gen=1; rounds=0; emitted=0
            tested=[0]*k; accepted=[0]*k
            while gen < tokens:
                r=0
                unknown=False
                for i in range(k):
                    tested[i]+=1
                    key=(s,i)
                    if key not in assign:
                        unknown=True; break
                    if assign[key]:
                        accepted[i]+=1; r+=1
                    else: break
                if unknown: break
                emitted += r+1; gen += r+1; s += r+1; rounds += 1
            else:
                if rounds!=rounds_t or emitted!=emitted_t or tested!=tested_t or accepted!=acc_t:
                    return False
        return True

    def solve_recurse():
        return step()

    ok = step()
    return ok, assign, call_count[0]

for name in ['A','B','structured']:
    ok, assign, calls = solve(name)
    print(name, 'solved' if ok else 'FAILED', 'calls', calls, 'known', len(assign))
    if ok:
        with open(f'/tmp/chooser-sim/accept-{name}.txt','w') as f:
            for (s,i),v in sorted(assign.items()):
                f.write(f'{s} {i} {1 if v else 0}\n')
        # print per-state accepted prefix
        maxs=max(s for s,i in assign)
        for s in range(maxs+1):
            vals=''.join('1' if assign.get((s,i),False) else '0' for i in range(8))
            print(' s%02d %s' % (s, vals))
