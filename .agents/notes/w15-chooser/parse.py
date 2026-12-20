import re, gzip, sys
ARM_PROMPT = re.compile(r'^\s+(.+?)\s+(A|B|structured)\s+\((\d+) tok\):\s+TTFT\s+([\d.]+) ms\s+TPOT\s+([\d.]+) ms\s+decode\s+([\d.]+) tok/s')
COUNTERS = re.compile(r'^\s+(.+?)\s+(A|B|structured) timed counters:\s*(.*)$')
ARM = re.compile(r'^=== arm: (.*?) \(load')
def parse(path):
    opener = gzip.open if path.endswith('.gz') else open
    rows={}; arms=[]; counters={}; load_marker=[]
    with opener(path,'rt',errors='replace') as f:
        for line in f:
            m=ARM.match(line)
            if m:
                arms.append(m.group(1)); continue
            m=ARM_PROMPT.match(line)
            if m:
                arm,prompt,tok,ttft,tpot,tps=m.groups()
                rows[(arm.strip(),prompt)]=dict(tokens=int(tok),ttft=float(ttft),tpot=float(tpot),tps=float(tps))
                continue
            m=COUNTERS.match(line)
            if m:
                arm,prompt,rest=m.groups()
                c={}
                for key,pat in [
                    ('rounds',r'rounds ([\d.]+)'),('rounds_per_req',r'\(([\d.]+)/req\)'),
                    ('drafts',r'drafts (\d+)'),('accepted',r'accepted (\d+)'),('emitted',r'emitted (\d+)'),
                    ('accept',r'accept ([\d.]+)'),('depth',r'depth ([\d.]+)'),
                    ('T_stream',r'T_stream ([\d.]+)'),('T_count',r'T_count ([\d.]+)'),
                    ('T_model',r'T_model ([\d.]+)'),('round_ms',r'round ([\d.]+) ms'),
                    ('draft_rd',r'draft/rd ([\d.]+) ms'),('verify_rd',r'verify/rd ([\d.]+) ms'),
                    ('suffix',r'suffix rounds (\d+)/(\d+)'),('depth_rounds',r'depth rounds([^;]*)'),
                    ('positions',r'positions(.*)$')]:
                    mm=re.search(pat,rest)
                    if mm: c[key]=mm.group(1) if mm.lastindex is None or mm.lastindex==1 else mm.groups()
                counters[(arm.strip(),prompt)]=c
    return rows,counters,arms
if __name__=='__main__':
    rows,counters,arms=parse(sys.argv[1])
    for arm in arms:
        print("ARM",arm)
        for p in ['A','B','structured']:
            r=rows.get((arm,p)); c=counters.get((arm,p),{})
            if r:
                print("  %-10s %.2f t/s  T %s  round %s ms  depth_rounds%s  p %s" % (p,r['tps'],c.get('T_stream'),c.get('round_ms'),c.get('depth_rounds'),c.get('positions')))
