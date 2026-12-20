import itertools
FIXED=41.7; ROW=13.2; DECAY=0.73; DRAFT=1.46; ADV=0.87
def added_rows(rows):
    t=0.0;row=ROW
    for _ in range(1,rows): t+=row;row*=DECAY
    return t
def rn(k): return FIXED+added_rows(k+1)+ADV+k*DRAFT
def et(a,k):
    tot=1.0;reach=1.0
    for i in range(k): reach*=a[i];tot+=reach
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
        a[i]=0.75*a[i]+0.25*o

def enumerate_traces(name, ak, agg_r_choices, kmax=2):
    # agg_r_choices: list per round-index of allowed r sets based on k; we'll filter by aggregate counts
    n=len(ak)
    # build allowed r per round from k
    allowed=[list(range(0,k+1)) for k in ak]
    results=[]
    # DFS over rounds, tracking chooser alphas + aggregate tested/accepted p1,p2
    def dfs(idx,a,tested,accepted,seq,states):
        if idx==n:
            return tested, accepted
        return None
    # Instead generate per-round r choices and prune by chooser k
    def rec(idx,a,tested,accepted,seq,s):
        if idx==n:
            results.append((list(seq), tested[:], accepted[:]))
            return
        if depth(a,kmax)!=ak[idx]:
            return
        k=ak[idx]
        for r in range(0,k+1):
            # update tested/accepted
            nt=tested[:]; na=accepted[:]
            for i in range(min(r+1,k)):
                nt[i]+=1
            for i in range(r):
                na[i]+=1
            if nt[0]>agg_tested[0] or na[0]>agg_accepted[0]: continue
            if len(nt)>1 and (nt[1]>agg_tested[1] or na[1]>agg_accepted[1]): continue
            a2=a[:]; obs(a2,k,r)
            seq.append((s,k,r))
            rec(idx+1,a2,nt,na,seq,s+r+1)
            seq.pop()
    agg_tested, agg_accepted = AGG[name]
    rec(0,[0.5]*8,[0]*8,[0]*8,[],0)
    return results

AGG={
 'A': ([10,5],[8,5]),
 'B': ([10,5],[8,5]),
 'structured': ([15,7],[11,5]),
}
AK={
 'A':[1,1,1,1,1,2,2,2,2,2],
 'B':[1,1,2,1,2,2,2,2,2,2],
 'structured':[1,1,2,2,2,2,2,2,2,2,2,2,1,1,1],
}
for name in ['A','B','structured']:
    res=enumerate_traces(name,AK[name],AGG)
    # filter exact aggregates and count exact len
    good=[]
    for seq,t,a in res:
        if t[:2]==AGG[name][0] and a[:2]==AGG[name][1]:
            # also check emitted = sum(r+1) matches? for adaptive emitted per req = 23/31
            emitted=sum(r+1 for s,k,r in seq)
            good.append((seq,t,a,emitted))
    print("====",name,"traces matching chooser k-seq + aggregates:",len(good))
    for seq,t,a,em in good[:10]:
        print("  emitted",em,"r:",[r for s,k,r in seq],"states:",[s for s,k,r in seq])
