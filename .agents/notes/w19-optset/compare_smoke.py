#!/usr/bin/env python3
"""Byte-identity check of a 4-chunk smoke rows.tsv against a recorded rows file
(the first N rows of the 100-chunk recording).

usage: compare_smoke.py <label> <smoke rows.tsv> <recorded rows .tsv.gz>
"""
import gzip
import hashlib
import sys


def main():
    label, got_path, want_path = sys.argv[1], sys.argv[2], sys.argv[3]
    got = open(got_path, "rb").read()
    want = gzip.open(want_path, "rb").read()
    n = len(got)
    prefix = want[:n]
    ok = got == prefix
    print(
        f"smoke {label}: {n} B  matches first {n} B of {want_path}: {ok}  "
        f"md5 {hashlib.md5(got).hexdigest()}  (recorded prefix md5 "
        f"{hashlib.md5(prefix).hexdigest()})"
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
