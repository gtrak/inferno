import re, random
log = open('/tmp/w18-baseroom/logs/audit_base.log').read().splitlines()
pat = re.compile(r'^([a-z0-9_]+)\s+grid\s+(\d+)x(\d+)x(\d+)\s+block\s+(\d+)x(\d+)x(\d+)\s+n=\s*(\d+)\s+total=\s*([\d.-]+)ms\s+each=\s*([\d.-]+)ms')
rows = []
for line in log:
    m = pat.match(line)
    if m:
        name = m.group(1)
        gx,gy,gz = int(m.group(2)),int(m.group(3)),int(m.group(4))
        bx,by,bz = int(m.group(5)),int(m.group(6)),int(m.group(7))
        n = int(m.group(8)); ems = float(m.group(10))
        net_ns = max(ems*1e6 - 2850.0, 350.0)
        rows.append((name,n,gx,gy,gz,bx,by,bz,int(round(net_ns))))
by = {}
for r in rows:
    by.setdefault(r[0], []).append(r)
def pick(name, gx=None, n=None):
    cands = by[name]
    if gx is not None: cands = [c for c in cands if c[2] == gx]
    if n is not None: cands = [c for c in cands if c[1] == n]
    assert len(cands) >= 1, (name, gx, n)
    return cands[0]
used = {id(r):0 for r in rows}
chain = []
def emit(r):
    used[id(r)] += 1
    assert used[id(r)] <= r[1], ('overuse', r[0], used[id(r)], r[1])
    chain.append((r[2],r[3],r[4],r[5],r[6],r[7],r[8]))
def hyper():
    emit(pick('ew_hyper_norm_bf16')); emit(pick('ew_hyper_down_bf16', gx=324)); emit(pick('ew_hyper_up_bf16'))
def moe():
    emit(pick('moe_router_row_topk')); emit(pick('moe_route_resolve'))
    emit(pick('gemv_q8_pair_f32x_f16', gx=20)); emit(pick('moe_silu_mul'))
    emit(pick('gemv_q8_rows_f32x_f16')); emit(pick('gemv_nvfp4_f32_split_grouped_gate_up'))
    emit(pick('gemv_nvfp4_f32_split_grouped')); emit(pick('model_moe_combine'))
def qsa():
    emit(pick('gemv_q8_qsplit_f32x_f16')); emit(pick('gemv_q8_pair_f32x_f16', gx=16))
    emit(pick('ew_rmsnorm_grouped_pair')); emit(pick('rope_apply_rotary_pair'))
    emit(pick('indexer_project_staged')); emit(pick('indexer_norm_rope_q_append_key'))
    emit(pick('indexer_pool_blocks')); emit(pick('indexer_block_scores_tc'))
    emit(pick('indexer_group_topk')); emit(pick('indexer_expand'))
    emit(pick('model_gather_key_value_bf16')); emit(pick('attn_prefill_row'))
    emit(pick('model_sigmoid_mul_bf16')); emit(pick('gemv_q8_rows_f32x_f16'))
def gdn():
    emit(pick('gemv_q8_rows_f16', gx=320)); emit(pick('gemv_q8_rows_f16', gx=192))
    emit(pick('gemv_bf16_rows_split')); emit(pick('model_gdn_decode_prologue'))
    emit(pick('gemv_q8_rows_f16', gx=80)); emit(pick('gdn_decode_reg_state'))
def ple():
    emit(pick('ple_cast_rows')); emit(pick('ple_project_bf16', gx=1280))
    emit(pick('ple_project_bf16', gx=320)); emit(pick('ple_gate'))
    emit(pick('ple_norm_conv')); emit(pick('ple_conv_apply')); emit(pick('ple_conv_state'))
ranges = [(0,14),(14,26),(26,36),(36,48)]
for _ in range(4): emit(pick('moe_convert_f32_rows'))
for rank,(lo,hi) in enumerate(ranges):
    for l in range(lo,hi):
        if rank == 0 and l == 1: ple()
        hyper()
        if (l+1) % 4 == 0: qsa()
        else: gdn()
        hyper(); moe()
    if rank == 3:
        emit(pick('ew_hyper_norm_bf16')); emit(pick('ew_hyper_down_bf16', gx=320)); emit(pick('ew_hyper_up_bf16'))
        emit(pick('model_cast_f32_bf16'))
        for _ in range(4): emit(pick('gemv_q8_rows_f32_f16'))
        for _ in range(4):
            emit(pick('ew_argmax_partials')); emit(pick('ew_argmax_pairs'))
rem = [(r[0], r[1]-used[id(r)], r[1]) for r in rows if r[1]-used[id(r)] != 0]
print('launches', len(chain), 'sum ns', sum(c[6] for c in chain)/1e6, 'unused', rem)
rnd = random.Random(20261221); shuf = chain[:]; rnd.shuffle(shuf)
with open('/tmp/w19-graph2/chain.h','w') as f:
    for name, c in [('mixed_chain', chain), ('mixed_chain_shuf', shuf)]:
        f.write('static const LaunchSpec %s[%d] = {\n' % (name, len(c)))
        for t in c: f.write('  {%d,%d,%d, %d,%d,%d, %dULL},\n' % t)
        f.write('};\nstatic const int %s_n = %d;\nstatic const unsigned long long %s_sum_ns = %dULL;\n' % (name, len(c), name, sum(x[6] for x in c)))
print('ok')
