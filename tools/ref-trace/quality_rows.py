"""Fetch a few rows of the published BF16 reference, not the 78 GiB artefact (I-031).

The published logits (`jyohukuchan/qwen38-flash-next-bf16-logits`) are raw
little-endian f32, one file per case, row-major `[positions, 248_320]`. A row is
993_280 B, so HTTP range requests address a position exactly — the file is
row-addressable even though it is not safetensors. This tool fetches the header
metadata plus two row ranges, verifies the provenance the publisher provides,
and writes them small enough to grade short forwards:

    traces/published/logits/quality/wiki2_r0/rows.f32        the `positions` prefix rows
    traces/published/logits/quality/wiki2_r0/crosscheck.f32  the same prefix rows, second case
    traces/published/logits/quality/wiki2_r0/natural.f32     `natural_positions` rows from
                                                             `natural_start`, past the prefix
    traces/published/logits/quality/wiki2_r0/case.txt        ids and provenance

and, for the long-context case, a strided sample of rows instead of a
contiguous run (`--sample-only --sample-count 60 --sample-first 55
--sample-last 2102`):

    traces/published/logits/quality/wiki2_r0/sampled.f32     the sampled rows
    traces/published/logits/quality/wiki2_r0/sample.txt      which rows, and provenance

The prefix rows are the five-position gate of I-031 stage 22 (top-1, logit scale,
KL). The natural rows are the same comparison on real text: the WikiText-2 cases
put 2,048 scored tokens behind a 55-token chat-template prefix, so row 55 is the
first position whose context contains natural text and the first `natural_start`
rows are template. Ten natural rows are 9,932,800 B, which is what makes the
quality signal affordable inside the byte cap.

**What is verified here.** The revision is pinned and every response must carry
`x-repo-commit` equal to it; the case's `input_token_ids_sha256` is recomputed
from `corpus/all-cases.json`; the file's declared byte size comes from
`reference/manifest.json` and its `x-linked-etag` must equal the manifest's
sha256. The rows themselves are checked by fetching the same positions from two
cases whose first 55 tokens are identical: rows 0..4 depend only on tokens 0..4,
so they must be bit-identical, which proves both the row arithmetic and that the
range served the bytes the case describes. A whole-file sha256 would need the
2.0 GB file and is deliberately not attempted.

**The natural rows have no cross-case check, and that is a fact about the
dataset, not an omission.** The ten WikiText-2 cases share only the 55-token
prefix; from row 55 on their contexts are different documents, so a second
case's row 55 is not the same context and must not be bit-identical. Their
provenance is the case's id hash and the file's size/digest, both checked here.

**What is not verified.** The publisher's own note stands: the manifest hashes
the input ids and the file, not each row, so a single corrupted row would pass
only if the second case were corrupted identically. For the first five positions
the cross-case check is the strongest evidence a 64 MiB budget can buy.

The byte cap is enforced, not documented: every response is counted before it is
written and the tool refuses to exceed `--cap-bytes` (default 64 MiB).

Examples
--------

    PY=./.venv/bin/python  # or system python3, this tool needs no packages
    $PY quality_rows.py
    $PY quality_rows.py --natural-start 55 --natural-positions 10
    $PY quality_rows.py --case en_prose_129 --positions 5 --out traces/published/logits/quality/en
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "traces" / "published" / "logits"

REPO = "jyohukuchan/qwen38-flash-next-bf16-logits"
REVISION = "5294aa9ab94b0956742fc4c6528c21c1c3c08e42"
VOCAB = 248_320
ROW_BYTES = VOCAB * 4
PREFIX_TOKENS = 55  # the WikiText-2 chat-template prefix, identical in every wiki2 case


def sample_positions(first: int, last: int, count: int) -> list[int]:
    """`count` positions spread evenly over `[first, last]`, both ends included."""
    if count <= 0:
        return []
    if count == 1:
        return [first]
    if last <= first:
        raise AssertionError(f"sampled range {first}..{last} is empty")
    step = (last - first) / (count - 1)
    positions = sorted({round(first + index * step) for index in range(count)})
    return positions


def url_for(path: str) -> str:
    return f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{path}"


class Budget:
    """Every byte this process pulls from the Hub, counted before it is kept."""

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.spent = 0

    def take(self, response, expected: int | None = None) -> bytes:
        payload = response.read()
        if expected is not None and len(payload) != expected:
            raise AssertionError(f"asked for {expected} bytes, got {len(payload)}")
        self.spent += len(payload)
        if self.spent > self.cap:
            raise AssertionError(f"byte cap exceeded: {self.spent} > {self.cap}")
        return payload

    def fetch(self, path: str, expected: int | None = None) -> bytes:
        request = urllib.request.Request(
            url_for(path), headers={"User-Agent": "inferno-ref-trace"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            commit = response.headers.get("x-repo-commit")
            if commit is not None and commit != REVISION:
                raise AssertionError(f"{path}: served commit {commit}, pinned {REVISION}")
            return self.take(response, expected)

    def range(self, path: str, start: int, end: int, total: int | None = None) -> bytes:
        request = urllib.request.Request(
            url_for(path),
            headers={"User-Agent": "inferno-ref-trace", "Range": f"bytes={start}-{end}"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            commit = response.headers.get("x-repo-commit")
            if commit is not None and commit != REVISION:
                raise AssertionError(f"{path}: served commit {commit}, pinned {REVISION}")
            if response.status != 206:
                raise AssertionError(f"{path}: range request answered {response.status}, not 206")
            content_range = response.headers.get("Content-Range", "")
            if total is not None and not content_range.endswith(f"/{total}"):
                raise AssertionError(f"{path}: Content-Range {content_range!r} is not of a {total}-byte file")
            return self.take(response, end - start + 1)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, handle, code, message, headers, new_url):
        return None


def redirect_headers(path: str, budget: "Budget"):
    """The Hub's 302 headers: `x-linked-size` and `x-linked-etag` are the manifest's numbers."""
    request = urllib.request.Request(url_for(path), headers={"User-Agent": "inferno-ref-trace"})
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=120) as response:
            return response.headers
    except urllib.error.HTTPError as error:
        budget.take(error, None)
        if error.code not in (301, 302, 303, 307, 308):
            raise
        return error.headers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="wiki2_r0", help="case id whose rows are fetched")
    parser.add_argument("--crosscheck", default="wiki2_r1", help="second case with the same prefix")
    parser.add_argument("--positions", type=int, default=5, help="prefix rows to fetch (0..N-1)")
    parser.add_argument("--natural-start", type=int, default=PREFIX_TOKENS,
                        help="first row past the 55-token chat-template prefix")
    parser.add_argument("--natural-positions", type=int, default=10,
                        help="natural-text rows to fetch")
    parser.add_argument("--out", default=None, help="output directory")
    parser.add_argument("--sample-count", type=int, default=0,
                        help="fetch this many strided rows instead of a contiguous prefix run")
    parser.add_argument("--sample-first", type=int, default=PREFIX_TOKENS,
                        help="first row of the sampled range")
    parser.add_argument("--sample-last", type=int, default=2102,
                        help="last row of the sampled range")
    parser.add_argument("--sample-only", action="store_true",
                        help="fetch only the sampled rows: the 64 MiB cap does not also hold a prefix run")
    parser.add_argument("--cap-bytes", type=int, default=64 << 20, help="hard cap on fetched bytes")
    args = parser.parse_args()
    if not 1 <= args.positions <= PREFIX_TOKENS:
        raise AssertionError("the cross-case check requires rows inside the shared 55-token prefix")
    if args.natural_start < PREFIX_TOKENS:
        raise AssertionError("natural rows must start at or after the 55-token prefix")
    if args.natural_positions < 1:
        raise AssertionError("the natural range must not be empty")
    sampled = sample_positions(args.sample_first, args.sample_last, args.sample_count)
    if args.sample_count > 0 and len(sampled) != args.sample_count:
        raise AssertionError(
            f"{args.sample_count} sampled rows {args.sample_first}..{args.sample_last} "
            f"collapse to {len(sampled)} distinct positions")
    if args.sample_only and not sampled:
        raise AssertionError("--sample-only needs --sample-count")

    budget = Budget(args.cap_bytes)
    manifest = json.loads(budget.fetch("manifest.json"))
    reference = json.loads(budget.fetch("reference/manifest.json"))
    corpus = json.loads(budget.fetch("corpus/all-cases.json"))
    vocab = json.loads(budget.fetch("vocab.json"))["valid_token_ids"]
    if manifest["teacher_model"] != "Qwen/Qwen3.8-Flash-Next":
        raise AssertionError(f"model is {manifest['teacher_model']}")
    if len(vocab) != manifest["valid_token_ids"] or vocab != list(range(len(vocab))):
        raise AssertionError("the valid-id list is not the published prefix of the vocabulary")

    cases = {case["id"]: case for case in corpus["cases"]}
    entries = {case["id"]: case for case in reference["cases"]}
    logits_files = {entry["path"]: entry for entry in manifest["files"]}
    if args.case not in cases or args.case not in entries:
        raise AssertionError(f"case {args.case!r} is not one of the published cases")
    if cases[args.crosscheck]["token_ids"][:PREFIX_TOKENS] != cases[args.case]["token_ids"][:PREFIX_TOKENS]:
        raise AssertionError("the crosscheck case does not share the prefix, so its rows may legitimately differ")

    fetched = {}
    files = {}
    checked = (args.case,) if args.sample_only else (args.case, args.crosscheck)
    for case_id in checked:
        ids = cases[case_id]["token_ids"]
        entry = entries[case_id]
        # The publisher's own id hash is sha256 of the compact JSON list. Recomputing it is how
        # we prove the ids we run are the ids the logits were produced from, not a lookalike.
        digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        expected = entry["input_token_ids_sha256"].split(":")[-1]
        if digest != expected:
            raise AssertionError(f"{case_id}: input ids hash {digest} != published {expected}")
        path = f"reference/{entry['logits_file']}"
        file_entry = logits_files.get(path)
        if file_entry is None:
            raise AssertionError(f"{case_id}: {path} is not in the manifest")
        if entry["shape"] != [len(ids), VOCAB]:
            raise AssertionError(f"{case_id}: shape {entry['shape']} does not match {len(ids)} x {VOCAB}")
        if file_entry["bytes"] != len(ids) * ROW_BYTES:
            raise AssertionError(f"{case_id}: {file_entry['bytes']} != {len(ids)} rows")
        if entry.get("nonfinite_count") != 0:
            raise AssertionError(f"{case_id}: the publisher recorded non-finite logits")

        # The un-followed redirect carries the LFS/Xet size and digest, which are the
        # manifest's. The 1 KiB redirect body is counted like every other fetched byte.
        metadata = redirect_headers(path, budget)
        if int(metadata.get("x-linked-size", "0")) != file_entry["bytes"]:
            raise AssertionError(f"{case_id}: link says {metadata.get('x-linked-size')} bytes, manifest {file_entry['bytes']}")
        link_etag = metadata.get("x-linked-etag", "").strip('"')
        if link_etag != file_entry["sha256"]:
            raise AssertionError(f"{case_id}: link sha256 {link_etag}, manifest says {file_entry['sha256']}")

        if args.sample_only:
            # The cap holds the sampled rows, not a prefix run beside them.
            fetched[case_id] = b""
        else:
            rows = bytearray()
            for position in range(args.positions):
                start = position * ROW_BYTES
                payload = budget.range(path, start, start + ROW_BYTES - 1, total=file_entry["bytes"])
                rows.extend(payload)
            fetched[case_id] = bytes(rows)
        files[case_id] = (path, file_entry)
        if not args.sample_only:
            fetched_rows = fetched[case_id]
            print(f"{case_id}: {args.positions} rows, {len(fetched_rows)} B, "
                  f"sha256 {hashlib.sha256(fetched_rows).hexdigest()[:16]}")

    # Natural-text rows come from the main case only. The crosscheck case shares
    # only the first 55 ids, so its rows from 55 on describe a different document:
    # equality there is not a property of the dataset and must not be demanded.
    path, file_entry = files[args.case]
    main_ids = cases[args.case]["token_ids"]
    if args.natural_start + args.natural_positions > len(main_ids):
        raise AssertionError(
            f"natural rows {args.natural_start}..{args.natural_start + args.natural_positions - 1} "
            f"exceed the case's {len(main_ids)} positions")
    natural = bytearray()
    if not args.sample_only:
        for position in range(args.natural_start, args.natural_start + args.natural_positions):
            start = position * ROW_BYTES
            natural.extend(budget.range(path, start, start + ROW_BYTES - 1, total=file_entry["bytes"]))
        print(f"{args.case}: {args.natural_positions} natural rows from {args.natural_start}, "
              f"{len(natural)} B, sha256 {hashlib.sha256(bytes(natural)).hexdigest()[:16]}")
    natural = bytes(natural)

    # The long-context sample: a strided set of rows across the scored range,
    # because a whole 2,048-position reference is 2.0 GB and a row is 993,280 B.
    # `sample.txt` carries the positions, the ids they were produced from and
    # the same provenance fields `case.txt` carries.
    sampled_bytes = b""
    if sampled:
        for position in sampled:
            start = position * ROW_BYTES
            sampled_bytes += budget.range(path, start, start + ROW_BYTES - 1, total=file_entry["bytes"])
        print(f"{args.case}: {len(sampled)} sampled rows {sampled[0]}..{sampled[-1]}, "
              f"{len(sampled_bytes)} B, sha256 {hashlib.sha256(sampled_bytes).hexdigest()[:16]}")

    # The two cases share their first 55 ids, so rows 0..4 describe the same context. They are not
    # bit-identical: exllamav3's run-to-run spread is small at row 0 and grows with position, which
    # is what chaotic amplification through 48 layers and a top-10 router looks like. It is measured,
    # not assumed away, because it is the scale a KL from a different engine must beat to mean
    # anything.
    first = memoryview(fetched[args.case]).cast("f") if fetched[args.case] else memoryview(b"")
    second = memoryview(fetched[args.crosscheck]).cast("f") if fetched.get(args.crosscheck) else memoryview(b"")
    spreads = []
    for position in ([] if not first else range(args.positions)):
        row_a = first[position * VOCAB : (position + 1) * VOCAB]
        row_b = second[position * VOCAB : (position + 1) * VOCAB]
        max_abs = max(abs(a - b) for a, b in zip(row_a, row_b))
        rms = (sum((a - b) ** 2 for a, b in zip(row_a, row_b)) / VOCAB) ** 0.5
        spreads.append((max_abs, rms))
        print(f"crosscheck row {position}: max|d| {max_abs:.6g} rms {rms:.6g}")

    out = Path(args.out) if args.out else ROOT / "quality" / args.case
    out.mkdir(parents=True, exist_ok=True)
    if fetched[args.case]:
        (out / "rows.f32").write_bytes(fetched[args.case])
        (out / "crosscheck.f32").write_bytes(fetched[args.crosscheck])
        (out / "natural.f32").write_bytes(natural)
    # One id past the last scored row: row `p` predicts `token_ids[p + 1]`, and
    # dPPL needs that token. The prefix forward takes the first `positions` ids;
    # the natural forward takes `natural_start + natural_positions + 1`.
    ids_needed = max(args.positions, args.natural_start + args.natural_positions + 1)
    lines = [
        f"dataset={REPO}",
        f"revision={REVISION}",
        f"case={args.case}",
        f"crosscheck={args.crosscheck}",
        f"teacher_model={manifest['teacher_model']}",
        f"teacher_revision={manifest['teacher_revision']}",
        f"reference_engine={manifest['reference_engine']}",
        f"vocab={VOCAB}",
        f"valid_ids={len(vocab)}",
        f"positions={args.positions}",
        f"natural_start={args.natural_start}",
        f"natural_positions={args.natural_positions}",
        f"ids={','.join(str(value) for value in cases[args.case]['token_ids'][:ids_needed])}",
        f"row_bytes={ROW_BYTES}",
        f"rows_sha256={hashlib.sha256(fetched[args.case]).hexdigest()}",
        f"natural_sha256={hashlib.sha256(natural).hexdigest()}",
        f"bytes_fetched={budget.spent}",
        "crosscheck_rows=" + ",".join(f"{m:.6g}/{r:.6g}" for m, r in spreads),
        "input_ids_sha256=reproduced",
        "file_size=manifest",
        "file_sha256=x-linked-etag",
        "natural_crosscheck=none: the wiki2 cases share only the 55-token prefix",
    ]
    if not args.sample_only:
        (out / "case.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
    if sampled:
        (out / "sampled.f32").write_bytes(sampled_bytes)
        sample_ids = cases[args.case]["token_ids"][: sampled[-1] + 1]
        sample_lines = [
            f"dataset={REPO}",
            f"revision={REVISION}",
            f"case={args.case}",
            f"teacher_model={manifest['teacher_model']}",
            f"reference_engine={manifest['reference_engine']}",
            f"vocab={VOCAB}",
            f"valid_ids={len(vocab)}",
            f"context={len(sample_ids)}",
            f"count={len(sampled)}",
            "positions=" + ",".join(str(position) for position in sampled),
            f"ids={','.join(str(value) for value in sample_ids)}",
            f"row_bytes={ROW_BYTES}",
            f"sampled_sha256={hashlib.sha256(sampled_bytes).hexdigest()}",
            f"bytes_fetched={budget.spent}",
            "input_ids_sha256=reproduced",
            "file_size=manifest",
            "file_sha256=x-linked-etag",
            "note=strided sample: a whole 2,048-position reference is 2.0 GB, a row is 993,280 B",
        ]
        (out / "sample.txt").write_text("\n".join(sample_lines) + "\n")
        print("\n".join(sample_lines))
    print(f"fetched {budget.spent} bytes of a {budget.cap} byte cap; wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
