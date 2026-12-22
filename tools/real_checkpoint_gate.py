#!/usr/bin/env python3
"""The real-checkpoint test suite's gate (I-066, I-101).

**Why this step exists.** `host/tests/real_*.rs` read the 132 GB checkpoint, so
every one of them is behind `INFERNO_SHARD_LOAD=1` and a bare `cargo test`
returns from the test body with one printed line and exit status 0. A skipped
test is indistinguishable from a passing one in the gate's summary, so
`real_layers` failed its routed-expert assertion on main for a day while
`tools/gate.sh` reported green. That is the blind spot this step closes.

**The core has the same blind spot, and it had the same consequence.** Zig's
real-checkpoint tests (`core/src/**/*.zig`) gate themselves on
`INFERNO_MODEL_DIR` and return `error.SkipZigTest`, so `zig build test` — which
the gate runs without a checkpoint — counts them as skipped. I-101 was filed
against a "real-checkpoint walk" that was really the *plan* test
`weights/load_api.zig` failing its own byte arithmetic; it had been red since
the dense-E4M3 conversion became the shipped default (I-089), and nothing in
the gate could see it because nothing in the gate handed the suite a
checkpoint. So this step covers both languages now, with one vocabulary.

Four mechanisms, each of which fails rather than decorates:

1. **Discovery, not a wish list.** Every `host/tests/*.rs` that gates itself on
   the checkpoint (it names `INFERNO_SHARD_LOAD` and has a `shard_load_enabled`)
   is found by scanning the directory; every `core/src/**/*.zig` that does the
   same (it names `INFERNO_MODEL_DIR` and skips) is found by scanning the core.
   A new real-checkpoint test therefore appears here on the day it is added; it
   cannot be skipped by being forgotten.
2. **Run or name, never ignore.** Every discovered file is in exactly one of
   `RUN` (this step runs it) or `NAMED_SKIP` (nothing in the gate runs it, and
   the reason names why). A file in neither, or a table entry whose file no
   longer exists, fails the gate. A core file is *run* by the shard its tests
   live in, read out of `core/build.zig` rather than restated here, so the
   shard table stays the one statement of which tests run where.
3. **A skip is loud.** With the checkpoint absent the step prints one
   `SKIP real checkpoint suite: ...` line naming every file that did NOT run.
   With it present the `RUN` files run, and a skip marker in their output is a
   failure: this step sets the flag itself, so a skip means something else
   broke.
4. **A refusal is a failure, not a number.** A gated run that exits non-zero is
   named with its own output. The old blind spot had two halves — never run,
   and run-and-refused — and both look like "green" to a summary that only
   counts.

The checkpoint is not a build input, so a machine without weights still gates -
it just says out loud what it did not run.
"""

import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TESTS = ROOT / "host" / "tests"
CORE = ROOT / "core"
CORE_SRC = CORE / "src"
BUILD_ZIG = CORE / "build.zig"

#: Files this step runs against the checkpoint, in order.
#:
#: `load_conformance` is the file this step could not see until I-103: it gated
#: itself on `INFERNO_MODEL_DIR` alone, so `discover()` — which looks for the
#: load marker, because that is what makes a real-checkpoint test a *decision*
#: rather than an accident of the environment — never listed it, and no gate step
#: ran it. It had two stale device constants the whole time. It costs two plans
#: (~38 s, dominated by the dense-E4M3 conversion preview), reads headers only,
#: and is the only test that checks the plan the loader is handed extent by
#: extent against the Rust parse of the same files.
#:
#: `real_layers` is the one that was invisible: it asserts the loaded layer's
#: routed experts against `ref/`, so it is the only test that can disagree with
#: the engine at *layer* granularity, and it was the one failing. It costs one
#: 52 GB load (~25 s) and needs the four cards the probe step already requires.
#:
#: `real_head_bands` is here because it holds the head's band seam by byte: the
#: logits window is 66 rows, so a wider forward hands its rows back in bands, and
#: `qualitygate --kld-t 512` (one forward per 512-token chunk instead of eight)
#: rests on a band being the same arithmetic as the window it replaces. One load
#: plus a 66- and a 512-token forward, 80 s measured 2026-12-08.
#:
#: `vision_encode` is here because the CPU vision tower (P4) reads the
#: checkpoint's `model.visual.*` tensors and gates them against HF's float32
#: `Qwen3VLVisionModel`; it needs no GPU and no load into a card, only the
#: 0.90 GB of visual tensors out of one shard: ~3 s measured 2026-12-21
#: (W20-VISION), so it belongs in the merge check rather than NAMED_SKIP.
RUN = ["load_conformance", "real_head_bands", "real_layers", "vision_encode"]

#: Files nothing in the gate runs, with the reason and the issue that owns it.
#:
#: These are not "known failures": they pass when they are run by hand. They are
#: out of the gate because each one loads the checkpoint again and then runs
#: minutes of measurement, and a gate that takes that long is a gate lanes route
#: around (plan.md 7d). Naming them here is what stops them being invisible.
NAMED_SKIP = {
    "mtp_draft": "MTP draft pass identity gate (four-rank load, teacher-forced "
    "draft steps against tools/mtp/mtp_acceptance.py); run by hand when the "
    "MTP draft path changes",
    "mtp_measure": "MTP speculative decoding measurement driver (MTP off vs "
    "k = 1/2/3 or adaptive on the loaded model); minutes per run, run by hand",
    "prefix_cache_identity": "SRV-5 prefix-cache identity gate on the real "
    "checkpoint (four-rank load); run by hand when the prefix cache changes",
    "suffix_measure": "suffix-drafter measurement driver on the registered "
    "prompts (W9-SUFFIX); minutes per run, run by hand",
    "load_real": "I-038: repeats the load pipeline's byte-for-byte baseline; "
    "run by hand when the load path changes",
    "real_decode": "I-045: an 8+8-step decode plus the TP=4 gather "
    "(INFERNO_TP4=1); minutes per run",
    "real_generate": "I-050: greedy generation through the loaded forward; "
    "minutes per run",
    "real_logits": "I-017c: per-position logit dumps against the reference "
    "trace; superseded as a gate by real_quality",
    "real_quality": "I-031: the published-trace KL/dPPL rows; minutes per run "
    "(I-134 measured 226-236 s with the 2,103-id arm on), run by hand for every "
    "quality claim. I-102: once INFERNO_SHARD_LOAD=1 asks for the comparison it "
    "FAILS - rather than skipping - when the generated row set "
    "(tools/ref-trace/traces/.../quality/) is absent, because a run that "
    "compares 0 rows must not report a pass. I-134: the same rule now covers "
    "sample.txt/sampled.f32, because the 2,103-id arm is the one that forwards "
    "longer than the 64-token dense prefill tile and therefore the one that can "
    "see a tensor-core kernel; INFERNO_LONG_CONTEXT=0 is the documented way to "
    "run the short arms only.",
    "real_int8_tiles": "I-148: the int8 prefill arm's per-tile row store, "
    "measured as chunk-size invariance at the shipped 4,096-token chunk (every "
    "expert ~80 rows, so its rows 64.. cross the kernel's 64-row tile) against "
    "4 x 1,024 (~20 rows, the safe side). One load plus three forwards, ~2 min, "
    "and it has to be run once per arm (INFERNO_INT8_PREFILL=1 and =0) with "
    "INFERNO_CHUNK_TOKENS=4096; run by hand for any int8 prefill claim, the "
    "same bargain as real_quality",
    "real_determinism": "the repeated-forward determinism check at the shipped "
    "chunk: one load plus three 16,384-token forwards, 172 s measured "
    "2026-12-09. It is the file that found the staging-window race (two runs of "
    "one binary differed in 247,194 of 248,320 logits values at chunk 16,384 "
    "and in none at 8,192), so it is run by hand for any change to the "
    "upload/download seam, the arena sizing, the fetch pool or the walk split; "
    "the deterministic regression test for that hazard itself is "
    "`model.exec`'s `an upload that reuses the staging window waits for the "
    "copy that reads it`, which runs in the gpu-support shard on every gate",
    "real_tp4_dense": "TP4 dense (2026-12-08): the replica reference and the "
    "tensor-parallel deployment loaded one after the other, four arenas and a "
    "132 GB mapping each, plus a 16-token prefill and 7 single-token steps per "
    "phase; ~4 min measured. It is the only test that exercises the GG dense "
    "gather (`model/collective.zig`) inside a real forward, and the only one "
    "that compares a **split** `out_proj`'s assembled row against the "
    "single-device row byte for byte: run it by hand with INFERNO_SHARD_LOAD=1 "
    "INFERNO_TP=1 before any change to the dense placement or the collectives",
    "real_layer_split": "layer-split step 2 (2026-12-09): the replica reference "
    "and the four-stage layer split loaded one after the other - five arenas, a "
    "132 GB mapping each - plus one 4,096-token chunk per phase and a 66-row "
    "logits window compared over 16,389,120 f32. It is the only test that runs "
    "the residual handoff (`model.exec`'s `Stage`) inside a real forward, and it "
    "is the bit-identity gate the split's safety rests on: run it by hand with "
    "INFERNO_SHARD_LOAD=1 INFERNO_LAYER_SPLIT=1 INFERNO_CHUNK_TOKENS=4096 "
    "before any change to the layer placement, the walk's scope or the prefill "
    "criteria",
    "real_micro_batch": "layer-split M7 (2026-12-10): is a micro-batched chunk the \
    same model? Two replica loads (four arenas and a 132 GB mapping each) and one \
    16,384-token chunk per phase, walked as one slice (m=1) and as four (m=4), \
    with the chunk's last 66 logits rows compared as bits -- 16,389,120 f32. It \
    is the comparison every number measured above 1,037 t/s depends on, and it \
    costs ~4 min: run it by hand with INFERNO_SHARD_LOAD=1 \
    INFERNO_MICRO_BATCH_ARM=1 INFERNO_CHUNK_TOKENS=16384 after any change to the \
    walk split, the arena sizing or a router/batch-boundary kernel",
    "mtp_verify": "I-058: the speculative verify gate on four ranks in the layer "
    "split - three arms of the same procedure (control, teacher-forced, one wrong "
    "draft) comparing ids and the recurrent-state digest at every position, one "
    "52 GB load plus up to `INFERNO_MTP_VERIFY_STEPS` (default 48) steps and a "
    "~30 MB/rank digest per position. It needs `INFERNO_MTP_K=k` (1..=4) and its "
    "own run per k, so it is run by hand before any change to the verify path, "
    "the sequence snapshot/restore or `engine::speculate`'s accept rule: "
    "`INFERNO_SHARD_LOAD=1 INFERNO_MTP_K=3 INFERNO_MODEL_DIR=... cargo test "
    "--release --test mtp_verify -- --nocapture`",
    "real_stream_chunks": "the cross-chunk prefill stream against the per-chunk "
    "path (layer split, no per-chunk host barrier): both phases load the "
    "`layer_split` plan and walk one prompt of `INFERNO_STREAM_CHUNKS` (default "
    "3) full 16,384-token chunks, comparing every chunk's finiteness mask, "
    "argmax and head window as bits. Minutes per run and it needs "
    "`INFERNO_LAYER_SPLIT=1`, so it is run by hand before any change to the walk "
    "split, the hop ring or a chunk boundary: `INFERNO_SHARD_LOAD=1 "
    "INFERNO_LAYER_SPLIT=1 INFERNO_MODEL_DIR=... cargo test --release --test "
    "real_stream_chunks -- --nocapture`",
    "real_ep": "I-105/I-106: four ranks times four arms (replica/EP x BF16/E4M3), "
    "four arenas and four 132 GB mappings in one process; 237 s measured on "
    "2026-12-04. It is the only test that joins an **E4M3** head cluster, so it "
    "is the one that fails if `connect`'s converted-head refusal returns: run "
    "it by hand with INFERNO_SHARD_LOAD=1 INFERNO_EP=1 before any head-gather "
    "or expert-parallel change. I-106 found it invisible to `discover()` (it "
    "named INFERNO_SHARD_LOAD without a `shard_load_enabled` marker, the same "
    "class as the `real_pool_split` blind spot), so it was in no table at all",
}

#: What a real-checkpoint test prints when it does not run.
SKIP_MARKER = "SKIP real-checkpoint"

#: Core test names that gate themselves on the checkpoint and that the sharded
#: suite still cannot run, with the reason. Named, not invisible — the same
#: bargain `NAMED_SKIP` makes for the host. Every name here must appear in a
#: gated core file or `check_core_tables` fails, so the table cannot rot.
CORE_NAMED_SKIP = {
    "the real checkpoint's shard plan is sized against measured VRAM":
        "measures free VRAM on all four cards, and `weights.shard.` runs in "
        "the single-device shard that I-088 pinned to one card; run it by "
        "hand: (cd core && INFERNO_MODEL_DIR=... zig build test-whole)",
    "the real shard plan loads into the four cards and reports headroom":
        "needs all four cards in one process, and `weights.shard.` runs in the "
        "single-device shard that I-088 pinned to one card; run it by hand: "
        "(cd core && INFERNO_MODEL_DIR=... INFERNO_SHARD_LOAD=1 zig build "
        "test-whole)",
}

#: What a core real-checkpoint test prints when *the checkpoint* was missing.
#: Both spellings in the tree ("SKIP: set INFERNO_MODEL_DIR to ..." and "SKIP:
#: no checkpoint (set INFERNO_MODEL_DIR)") name the variable, which is the
#: marker: a line that says SKIP and names the checkpoint variable is this
#: step's failure, and a device-count skip is not that line.
CORE_SKIP_VARIABLE = "INFERNO_MODEL_DIR"

#: One shard line of `core/build.zig`'s shard table, e.g.
#:
#:     .{ .name = "gpu-support", .device = "3", .filters = &.{ "hw." } },
#:
#: Read rather than restated here: which tests run in which shard is
#: `core/build.zig`'s statement, and a second copy would drift.
SHARD_PATTERN = re.compile(
    r'\.\{\s*\.name\s*=\s*"([^"]+)"\s*,\s*\.device\s*=\s*[^,]+,\s*'
    r'\.filters\s*=\s*&\.\{([^}]*)\}\s*\}'
)

SHARD_FILTER_PATTERN = re.compile(r'"([^"]+)"')


def discover() -> list[str]:
    """Every test file that gates itself on the checkpoint."""
    found = []
    for path in sorted(TESTS.glob("*.rs")):
        text = path.read_text(encoding="utf-8")
        if "INFERNO_SHARD_LOAD" in text and "shard_load_enabled" in text:
            found.append(path.stem)
    return found


def discover_core() -> list[pathlib.Path]:
    """Every core file whose tests gate themselves on the checkpoint."""
    found = []
    for path in sorted(CORE_SRC.rglob("*.zig")):
        text = path.read_text(encoding="utf-8")
        if CORE_SKIP_VARIABLE in text and "SkipZigTest" in text:
            found.append(path)
    return found


def core_prefix(path: pathlib.Path) -> str:
    """The shard filter a core file's tests are named under, e.g.
    `weights/load_api.zig` -> `weights.load_api.`."""
    relative = path.relative_to(CORE_SRC)
    return relative.with_suffix("").as_posix().replace("/", ".") + "."


def core_shards() -> dict[str, list[str]]:
    """Shard name -> its filter prefixes, from `core/build.zig`."""
    table: dict[str, list[str]] = {}
    text = BUILD_ZIG.read_text(encoding="utf-8")
    for match in SHARD_PATTERN.finditer(text):
        name = match.group(1)
        table[name] = SHARD_FILTER_PATTERN.findall(match.group(2))
    return table


def check_core_tables(found: list[pathlib.Path]) -> dict[str, list[str]]:
    """Which gated core files run, which shard runs each, and which are named.

    Returns the shard names that hold at least one gated file, in build order.
    """
    shards = core_shards()
    if not shards:
        print(
            "FAIL real checkpoint coverage: no shard table found in "
            "core/build.zig; the discovery below would run nothing",
            file=sys.stderr,
        )
        sys.exit(1)
    problems = []
    owners: dict[str, str] = {}
    for path in found:
        prefix = core_prefix(path)
        holders = [name for name, filters in shards.items() if prefix in filters]
        if len(holders) != 1:
            problems.append(
                "%s is in %s shard(s); a gated file must be in exactly one, "
                "or this step cannot run it"
                % (prefix, "no" if not holders else len(holders))
            )
            continue
        owners[prefix] = holders[0]
        if CORE_SKIP_VARIABLE not in path.read_text(encoding="utf-8"):
            problems.append(prefix + " lost its skip marker")
    # Every named skip has to name a test that exists, or it is decoration.
    gated_text = "\n".join(
        path.read_text(encoding="utf-8") for path in found
    )
    for test_name in CORE_NAMED_SKIP:
        if test_name not in gated_text:
            problems.append(
                "CORE_NAMED_SKIP names a test no gated core file contains: "
                + test_name
            )
    if problems:
        for problem in problems:
            print("FAIL real checkpoint coverage: " + problem, file=sys.stderr)
        sys.exit(1)
    ordered = [name for name in shards if name in owners.values()]
    for prefix, shard in sorted(owners.items()):
        print("real checkpoint core: %s runs in shard '%s'" % (prefix, shard))
    for test_name, reason in sorted(CORE_NAMED_SKIP.items()):
        print("real checkpoint core: named skip %r (%s)" % (test_name, reason))
    return ordered


def run_core_shard(shard: str, directory: pathlib.Path) -> None:
    """Runs one core shard against the checkpoint; a skip or a refusal fails.

    `zig build test-<shard>` reuses the binaries the gate's own `zig build test`
    just compiled, so this costs the run and not a rebuild.
    """
    command = ["zig", "build", "test-" + shard, "--summary", "all"]
    environment = dict(os.environ)
    environment["INFERNO_SHARD_LOAD"] = "1"
    environment["INFERNO_MODEL_DIR"] = str(directory)
    print("real checkpoint core: " + " ".join(command), flush=True)
    completed = subprocess.run(
        command,
        cwd=CORE,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    output = completed.stdout
    skipped = [
        line
        for line in output.splitlines()
        if "SKIP" in line and CORE_SKIP_VARIABLE in line
    ]
    if skipped:
        print(output, file=sys.stdout)
        print(
            "FAIL real checkpoint: shard '%s' skipped a gated test although "
            "this step set INFERNO_SHARD_LOAD=1 and the checkpoint is at %s:\n"
            "  %s" % (shard, directory, "\n  ".join(skipped)),
            file=sys.stderr,
        )
        sys.exit(1)
    if completed.returncode != 0:
        print(output, file=sys.stdout)
        print(
            "FAIL real checkpoint: core shard '%s' failed (exit %d)"
            % (shard, completed.returncode),
            file=sys.stderr,
        )
        sys.exit(1)
    for line in output.splitlines():
        # The evidence that the shard ran rather than exiting early: `zig build
        # --summary all` states how many tests it counted.
        if line.startswith("Build Summary:"):
            print("real checkpoint core: %s: %s" % (shard, line.strip()))
            return
    print(
        "real checkpoint core: %s: no build summary in the output; the run "
        "cannot be quoted as evidence" % shard,
        file=sys.stderr,
    )
    sys.exit(1)


def checkpoint_directory() -> pathlib.Path:
    """The checkpoint `INFERNO_MODEL_DIR` names, or the box's default path."""
    named = os.environ.get("INFERNO_MODEL_DIR")
    if named:
        return pathlib.Path(named).expanduser()
    return pathlib.Path.home() / "models" / "qwen38-flash-next-nvfp4"


def check_tables(found: list[str]) -> None:
    """Both directions: no file ignored, no table entry without a file."""
    listed = set(RUN) | set(NAMED_SKIP)
    missing = [name for name in found if name not in listed]
    stale = sorted(listed - set(found))
    both = sorted(set(RUN) & set(NAMED_SKIP))
    problems = []
    if missing:
        problems.append(
            "not listed in RUN or NAMED_SKIP, so the gate would skip them "
            "silently: " + ", ".join(missing)
        )
    if stale:
        problems.append("listed but no such test file: " + ", ".join(stale))
    if both:
        problems.append("in both RUN and NAMED_SKIP: " + ", ".join(both))
    if problems:
        for problem in problems:
            print("FAIL real checkpoint coverage: " + problem, file=sys.stderr)
        sys.exit(1)


def run_one(name: str, directory: pathlib.Path) -> None:
    """Runs one test binary against the checkpoint; a skip is a failure.

    `--test-threads=1` is not a speed knob: two files in `RUN` open a
    four-rank 132 GB session each, and cargo's default parallelism runs them at
    the same time, so one session's plan build panics (`reached unreachable
    code`, before any rank line) while the other holds its device memory.
    Measured 2026-12-09 on a tree whose engine code was identical in both
    directions: **3 of 5 concurrent runs failed, 3 of 3 serial runs passed**, and
    the failures are the same shape I-043 records (a guard on the load path that
    measures free VRAM twice). Serial keeps every test and every assertion - it
    removes the interference, not the check.
    """
    command = [
        "cargo",
        "test",
        "--release",
        "--test",
        name,
        "--",
        "--nocapture",
        "--test-threads=1",
    ]
    environment = dict(os.environ)
    environment["INFERNO_SHARD_LOAD"] = "1"
    environment["INFERNO_MODEL_DIR"] = str(directory)
    print("real checkpoint: " + " ".join(command), flush=True)
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    output = completed.stdout
    if SKIP_MARKER in output:
        print(output, file=sys.stdout)
        print(
            "FAIL real checkpoint: %s skipped although this step set "
            "INFERNO_SHARD_LOAD=1 and the checkpoint is at %s" % (name, directory),
            file=sys.stderr,
        )
        sys.exit(1)
    if completed.returncode != 0:
        print(output, file=sys.stdout)
        print(
            "FAIL real checkpoint: %s failed (exit %d)"
            % (name, completed.returncode),
            file=sys.stderr,
        )
        sys.exit(1)
    # The test line is the evidence that it ran rather than passed vacuously.
    for line in output.splitlines():
        if line.startswith("test result:"):
            print("real checkpoint: %s: %s" % (name, line), flush=True)


def _lock_held_by_another() -> bool:
    """True when a lane other than our own ancestry holds the measuring lock.

    A gate is a measurement. Stage 100's five `kernels.moe.*` failures were a
    co-tenant's 15.9 GB resident set, not a defect; I-079 produced a false
    revert the same way. The lock is the only signal that the box is ours, and
    an ignored lock is worse than none, so this refuses rather than measures.

    The holder is read from /proc/locks, NOT from `fuser`: every lane waiting in
    flock also has the file open, so an fd scan mistakes the queue for a crowd.
    """
    # Inside the lock, `tools/gpu-lock.sh` sets GPU_LOCK_HELD=1. That marker is
    # the authority, because /proc/locks names the `flock` *child* that took it,
    # which has already exited and is nobody's ancestor — the ancestry walk alone
    # refused a gate that legitimately held the box (2026-12-06, exit 67 with
    # `busiest card 2 MiB`).
    if os.environ.get("GPU_LOCK_HELD") == "1":
        return False
    holder = subprocess.run(
        ["tools/lock-holder.sh"], capture_output=True, text=True, check=False
    ).stdout.strip()
    if not holder.isdigit():
        return False
    mine, pid = set(), os.getpid()
    while pid > 1:
        mine.add(pid)
        try:
            stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
            pid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
    return int(holder) not in mine


def main() -> int:
    found = discover()
    if not found:
        print(
            "FAIL real checkpoint coverage: no gated test file found in "
            "host/tests; discovery itself is broken",
            file=sys.stderr,
        )
        return 1
    check_tables(found)
    # The core half is checked before anything runs: a gated file that belongs
    # to no shard, or a shard this step cannot name, is a coverage hole whether
    # or not a checkpoint is on disk.
    core_found = discover_core()
    if not core_found:
        print(
            "FAIL real checkpoint coverage: no gated test found under "
            "core/src; discovery itself is broken",
            file=sys.stderr,
        )
        return 1
    core_ordered = check_core_tables(core_found)
    directory = checkpoint_directory()
    index = directory / "model.safetensors.index.json"
    if not index.is_file():
        print(
            "SKIP real checkpoint suite: no checkpoint at %s "
            "(INFERNO_MODEL_DIR unset or wrong); %d gated test file(s) NOT run: "
            "%s; core shards NOT run: %s. Named skips: %s / %s"
            % (
                directory,
                len(found),
                ", ".join(found),
                ", ".join(core_ordered),
                "; ".join(
                    "%s (%s)" % (name, reason)
                    for name, reason in sorted(NAMED_SKIP.items())
                ),
                "; ".join(
                    "%r (%s)" % (name, reason)
                    for name, reason in sorted(CORE_NAMED_SKIP.items())
                ),
            )
        )
        return 0
    for shard in core_ordered:
        run_core_shard(shard, directory)
    for name in RUN:
        run_one(name, directory)
    print(
        "real checkpoint suite: core shards %s and host %s ran; named-skipped "
        "%s / %s (reasons in tools/real_checkpoint_gate.py)"
        % (
            ", ".join(core_ordered),
            ", ".join(RUN),
            ", ".join(sorted(NAMED_SKIP)),
            ", ".join(sorted(CORE_NAMED_SKIP)),
        )
    )
    return 0


if __name__ == "__main__":
    if _lock_held_by_another():
        print(
            "real_checkpoint_gate: the measuring lock is held by another lane; "
            "refusing to measure beside it. Wrap this in tools/gpu-lock.sh.",
            file=sys.stderr,
        )
        sys.exit(67)
    sys.exit(main())
