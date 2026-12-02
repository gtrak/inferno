#!/usr/bin/env python3
"""The real-checkpoint test suite's gate (I-066).

**Why this step exists.** `host/tests/real_*.rs` read the 132 GB checkpoint, so
every one of them is behind `INFERNO_SHARD_LOAD=1` and a bare `cargo test`
returns from the test body with one printed line and exit status 0. A skipped
test is indistinguishable from a passing one in the gate's summary, so
`real_layers` failed its routed-expert assertion on main for a day while
`tools/gate.sh` reported green. That is the blind spot this step closes.

Three mechanisms, each of which fails rather than decorates:

1. **Discovery, not a wish list.** Every `host/tests/*.rs` that gates itself on
   the checkpoint (it names `INFERNO_SHARD_LOAD` and has a `shard_load_enabled`)
   is found by scanning the directory. A new real-checkpoint test therefore
   appears here on the day it is added; it cannot be skipped by being forgotten.
2. **Run or name, never ignore.** Every discovered file is in exactly one of
   `RUN` (this step runs it) or `NAMED_SKIP` (nothing in the gate runs it, and
   the reason names why). A file in neither, or a table entry whose file no
   longer exists, fails the gate.
3. **A skip is loud.** With the checkpoint absent the step prints one
   `SKIP real checkpoint suite: ...` line naming every file that did NOT run.
   With it present the `RUN` files run, and a skip marker in their output is a
   failure: this step sets the flag itself, so a skip means something else
   broke.

The checkpoint is not a build input, so a machine without weights still gates -
it just says out loud what it did not run.
"""

import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TESTS = ROOT / "host" / "tests"

#: Files this step runs against the checkpoint, in order.
#:
#: `real_layers` is the one that was invisible: it asserts the loaded layer's
#: routed experts against `ref/`, so it is the only test that can disagree with
#: the engine at *layer* granularity, and it was the one failing. It costs one
#: 52 GB load (~25 s) and needs the four cards the probe step already requires.
RUN = ["real_layers"]

#: Files nothing in the gate runs, with the reason and the issue that owns it.
#:
#: These are not "known failures": they pass when they are run by hand. They are
#: out of the gate because each one loads the checkpoint again and then runs
#: minutes of measurement, and a gate that takes that long is a gate lanes route
#: around (plan.md 7d). Naming them here is what stops them being invisible.
NAMED_SKIP = {
    "load_real": "I-038: repeats the load pipeline's byte-for-byte baseline; "
    "run by hand when the load path changes",
    "real_decode": "I-045: an 8+8-step decode plus the TP=4 gather "
    "(INFERNO_TP4=1); minutes per run",
    "real_generate": "I-050: greedy generation through the loaded forward; "
    "minutes per run",
    "real_logits": "I-017c: per-position logit dumps against the reference "
    "trace; superseded as a gate by real_quality",
    "real_quality": "I-031: the published-trace KL/dPPL rows; minutes per run, "
    "run by hand for every quality claim",
}

#: What a real-checkpoint test prints when it does not run.
SKIP_MARKER = "SKIP real-checkpoint"


def discover() -> list[str]:
    """Every test file that gates itself on the checkpoint."""
    found = []
    for path in sorted(TESTS.glob("*.rs")):
        text = path.read_text(encoding="utf-8")
        if "INFERNO_SHARD_LOAD" in text and "shard_load_enabled" in text:
            found.append(path.stem)
    return found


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
    """Runs one test binary against the checkpoint; a skip is a failure."""
    command = [
        "cargo",
        "test",
        "--release",
        "--test",
        name,
        "--",
        "--nocapture",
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
    directory = checkpoint_directory()
    index = directory / "model.safetensors.index.json"
    if not index.is_file():
        print(
            "SKIP real checkpoint suite: no checkpoint at %s "
            "(INFERNO_MODEL_DIR unset or wrong); %d gated test file(s) NOT run: "
            "%s. Named skips: %s"
            % (
                directory,
                len(found),
                ", ".join(found),
                "; ".join(
                    "%s (%s)" % (name, reason)
                    for name, reason in sorted(NAMED_SKIP.items())
                ),
            )
        )
        return 0
    for name in RUN:
        run_one(name, directory)
    print(
        "real checkpoint suite: ran %s; named-skipped %s (reasons in "
        "tools/real_checkpoint_gate.py)"
        % (", ".join(RUN), ", ".join(sorted(NAMED_SKIP)))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
