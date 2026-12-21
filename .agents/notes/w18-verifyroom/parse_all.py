#!/usr/bin/env python3
"""W18-VERIFYROOM parser: fresh tokens=3 verify room table, family deltas,
paired mtp_verify walls, gate summaries."""
import collections, glob, os, re, statistics, sys

LOGS = '/tmp/w18-verifyroom/logs'
BRK = 0.00285
CEIL = 474.3
# Kernel -> MB per launch or family total formula from the config dims.
def bytes_map(kn, n, family):
    # kn: kernel name, n: launches, family: phase label
    MB = {
        'gemv_q8_rows_shared_f16': None,  # 36*(10240*2560+6144*2560+2560*6144)*1.0625/1e6
        'gemv_q8_rows_shared_m3_f16': None,
        'gemv_q8_rows_shared_m3_16_f16': None,
        'gemv_q8_rows_shared_f32_f16': None,
        'gemv_nvfp4_f32_split_grouped_gate_up_rows': 1074 * 2 * 640 * 2560 * 0.5625 / 1e6,
        'gemv_nvfp4_f32_split_grouped_rows': 1074 * 640 * 2560 * 0.5625 / 1e6,
        'ew_hyper_up_bf16_rows_streams4': n * 10240 * 320 * 2 / 1e6,
        'ew_hyper_up_bf16_rows3_streams4': n * 10240 * 320 * 2 / 1e6,
        'ew_hyper_down_bf16_rows3': n * 324 * 10240 * 2 / 1e6,
        'gemv_q8_rows_f32x_f16': (48 * 2560 * 640 + 12 * 2560 * 6144) * 1.0625 / 1e6,
        'gemv_q8_rows_f32x_shared_rows2_f16': (48 * 2560 * 640 + 12 * 2560 * 6144) * 1.0625 / 1e6,
        'gemv_q8_qsplit_f32x_shared_rows2_f16': 12 * 12288 * 2560 * 1.0625 / 1e6,
        'gemv_q8_rows_f32x_split_f16': 24 * 512 * 2560 * 1.0625 / 1e6,
        'gemv_q8_pair_f32x_rows_split_f16': 48 * 2 * 640 * 2560 * 1.0625 / 1e6,
        'moe_router_rows_topk': 48 * 512 * 2560 * 2 / 1e6,
        'gdn_decode_reg_state_rows': 226.5,
        'gemv_q8_rows_shared_f32_f16': 4 * 62080 * 2560 * 1.0625 / 1e6,
        'gemv_bf16_rows_split': 36 * 96 * 2560 * 2 / 1e6,
        'attn_prefill_row': 12 * 2048 * 512 * 2 * 2 / 1e6,
        'model_moe_combine': 48 * 30 * 2560 * 4 / 1e6,
        'ew_hyper_norm_bf16_rows': 97 * 122880 / 1e6,
        'indexer_project_staged': 12 * 640 * 2560 * 2 / 1e6,
        'model_gdn_decode_prologue_rows': 36 * 0.08 * 4 * 3 / 1e6,
    }
    if kn in MB:
        if kn == 'gemv_q8_rows_shared_f16' or kn.startswith('gemv_q8_rows_shared_m3'):
            return (36 * 10240 * 2560 + 36 * 6144 * 2560 + 36 * 2560 * 6144) * 1.0625 / 1e6
        if kn == 'gemv_q8_rows_shared_f32_f16':
            # 4 launches run in parallel across ranks: wall share is one band.
            return 62080 * 2560 * 1.0625 / 1e6
        return MB[kn]
    return 0.0

def parse_families(fn):
    k = collections.defaultdict(lambda: [0, 0.0, ''])
    for line in open(fn, errors='replace'):
        m = re.match(r'layer cost kernel rank=(\d+) family=(\w+) name=(\S+) launches=(\d+) device_ms=([\d.]+)', line)
        if m:
            e = k[m.group(3)]
            e[0] += int(m.group(4)); e[1] += float(m.group(5)); e[2] = m.group(2)
    return k

def recorded_forward_ms(fn):
    lines = open(fn, errors='replace').read().splitlines()
    out = {}
    for i, l in enumerate(lines):
        m = re.match(r'layer cost families rank=(\d+) recorded_forward=(\d+) launches=(\d+)', l)
        if m:
            for j in range(i - 1, max(-1, i - 4), -1):
                mm = re.match(r'layer cost rank=(\d+) family: tokens=(\d+) device_ms=([\d.]+)', lines[j])
                if mm and mm.group(1) == m.group(1):
                    out[int(m.group(1))] = (float(mm.group(3)), int(m.group(2)))
                    break
    return out

def room_table(fn, label):
    k = parse_families(fn)
    print(f"\n== room table {label} ({fn})")
    print(f"{'family/kernel':46s} {'family':18s} {'n':>4} {'brk':>8} {'net':>8} {'MB':>8} {'floor':>7} {'room':>7} {'GB/s':>7} {'%ceil':>6}")
    rows = []
    for name, (n, ms, fam) in k.items():
        net = ms - n * BRK
        mb = bytes_map(name, n, fam)
        floor = mb / CEIL if mb else 0.0
        rows.append((net, name, fam, n, ms, mb))
    rows.sort(reverse=True)
    tot_net = tot_mb = 0.0; tot_brk = 0.0
    for net, name, fam, n, ms, mb in rows:
        floor = mb / CEIL if mb else 0.0
        room = net - floor
        rate = mb / net if net > 0 and mb else 0.0
        pct = rate / CEIL * 100 if rate else 0.0
        if net >= 0.03:
            print(f"{name:46s} {fam:18s} {n:4d} {ms:8.3f} {net:8.3f} {mb:8.1f} {floor:7.3f} {room:+7.3f} {rate:7.1f} {pct:5.1f}%")
        tot_net += net; tot_mb += mb; tot_brk += ms
    print(f"{'TOTAL (4-rank sum; head band overcounts wall 3x)':46s} {'':18s} {sum(v[0] for v in k.values()):4d} {tot_brk:8.3f} {tot_net:8.3f} {tot_mb:8.1f} {tot_mb/CEIL:7.3f} {tot_net-tot_mb/CEIL:+7.3f} {tot_mb/tot_net:7.1f} {tot_mb/tot_net/CEIL*100:5.1f}%")
    rf = recorded_forward_ms(fn)
    print(" recorded forward device_ms per rank:", rf, "sum", round(sum(v[0] for v in rf.values()), 3))

def family_delta(fa, fb, la, lb, only_mech=False):
    a = parse_families(fa); b = parse_families(fb)
    print(f"\n== family delta {la} -> {lb}")
    print(f"{'kernel':46s} {'n_a':>4} {'a_net':>8} {'b_net':>8} {'d_net':>8}")
    ma = mb = 0.0
    for name in sorted(set(a) | set(b)):
        na, msa, _ = a.get(name, [0, 0.0, ''])
        nb, msb, _ = b.get(name, [0, 0.0, ''])
        dna = msa - na * BRK; dnb = msb - nb * BRK
        ma += dna; mb += dnb
        d = dnb - dna
        if abs(d) >= 0.001:
            print(f"{name:46s} {na:4d} {dna:8.3f} {dnb:8.3f} {d:+8.3f}")
    print(f"{'total':46s} {'':4s} {ma:8.3f} {mb:8.3f} {mb-ma:+8.3f}")

VERIFY = re.compile(r"rank (\d+): step ([\d.]+) ms unassisted; verify (\d+) rows ([\d.]+) ms")
def walls():
    print("\n== mtp_verify walls (ms, medians of 4 ranks)")
    def load(name):
        t = open(f'{LOGS}/{name}', errors='replace').read()
        v = {int(m.group(1)): float(m.group(4)) for m in VERIFY.finditer(t)}
        s = {int(m.group(1)): float(m.group(2)) for m in VERIFY.finditer(t)}
        return v, s
    # final arm k=2: pairs (ctl_f1,arm_f1) C-A, (arm_f2,ctl_f2) A-C, (ctl_f3,arm_f3) C-A
    pairs = [('ctl_f1', 'arm_f1', 'C-A'), ('arm_f2', 'ctl_f2', 'A-C'), ('ctl_f3', 'arm_f3', 'C-A')]
    ds = []
    for ctag, atag, order in pairs:
        if not (os.path.exists(f'{LOGS}/wall_{ctag}_k2.log') and os.path.exists(f'{LOGS}/wall_{atag}_k2.log')):
            continue
        cv, cs = load(f'wall_{ctag}_k2.log'); av, as_ = load(f'wall_{atag}_k2.log')
        mc, ma = statistics.median(cv.values()), statistics.median(av.values())
        d = ma - mc
        ds.append(d)
        per = {r: round(av[r] - cv[r], 3) for r in sorted(cv)}
        print(f" k=2 {order} ctl={ctag} {mc:.3f} arm={atag} {ma:.3f} arm-ctl={d:+.3f} per-rank {per} step ctl {statistics.median(cs.values()):.2f} arm {statistics.median(as_.values()):.2f}")
    if ds:
        print(f" k=2 final pairs {['%+.3f' % d for d in ds]} mean {statistics.mean(ds):+.3f} median {statistics.median(ds):+.3f}")
    for k, steps in ((1, 48), (4, 24)):
        cf, af = f'wall_ctl_f1_k{k}.log', f'wall_arm_f1_k{k}.log'
        if os.path.exists(f'{LOGS}/{cf}') and os.path.exists(f'{LOGS}/{af}'):
            cv, cs = load(cf); av, as_ = load(af)
            mc, ma = statistics.median(cv.values()), statistics.median(av.values())
            per = {r: round(av[r] - cv[r], 3) for r in sorted(cv)}
            print(f" k={k} C-A ctl {mc:.3f} arm {ma:.3f} arm-ctl={ma-mc:+.3f} per-rank {per}")
    # item1-only walls (ctl vs arm1)
    for k, pairs2 in ((2, [('ctl_a', 'arm_a'), ('arm_b', 'ctl_b')]), (1, [('ctl_a', 'arm_a')]), (4, [('ctl_a', 'arm_a')])):
        ds1 = []
        for ctag, atag in pairs2:
            cf, af = f'wall_{ctag}_k{k}.log', f'wall_{atag}_k{k}.log'
            if not (os.path.exists(f'{LOGS}/{cf}') and os.path.exists(f'{LOGS}/{af}')):
                continue
            cv, _ = load(cf); av, _ = load(af)
            mc, ma = statistics.median(cv.values()), statistics.median(av.values())
            ds1.append(ma - mc)
        if ds1:
            print(f" item1-only k={k} arm-ctl pairs {['%+.3f' % d for d in ds1]} mean {statistics.mean(ds1):+.3f}")

def gates():
    print("\n== gates")
    for name in ['test_gemv_shard3.log', 'test_elementwise_shard3.log', 'test_gdn_shard.log', 'test_moe_shard.log']:
        p = f'{LOGS}/{name}'
        if os.path.exists(p):
            lines = open(p, errors='replace').read().splitlines()
            tail = [l for l in lines if 'passed' in l or 'FAIL' in l]
            print(f" {name}: {tail[-1] if tail else '?'}  (FAIL lines {sum(1 for l in lines if l.startswith('FAIL'))})")
    for name in ['det_arm2.log', 'verify_arm_k3_identity2.log', 'test_gemv_shard.log']:
        pass

if __name__ == '__main__':
    room_table(f'{LOGS}/diag_ctl_s2.log', 'trunk 68010cd (session 2a ctl)')
    room_table(f'{LOGS}/diag_ctl_k2.log', 'trunk 68010cd (session 1 ctl)')
    family_delta(f'{LOGS}/diag_ctl_s2.log', f'{LOGS}/diag_arm2_s3.log', 'trunk', 'final arm2')
    family_delta(f'{LOGS}/diag_arm1_s3.log', f'{LOGS}/diag_arm2_s3.log', 'arm1 (item1)', 'arm2 (items 2+3)')
    walls()
