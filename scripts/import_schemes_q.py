#!/usr/bin/env python3
import argparse, glob, os
from pathlib import Path

def parse_scheme(path):
    meta = {}
    rows = []
    with open(path) as f:
        for raw in f:
            ln = raw.strip()
            if not ln:
                continue
            if ln.startswith("#"):
                if "=" in ln:
                    k, v = ln[1:].strip().split("=", 1)
                    meta[k.strip()] = v.strip()
                continue
            if ln.startswith("shape="):
                continue
            _, rhs = ln.split(":", 1)
            u, v, w = rhs.strip().split()
            rows.append((u, v, w))
    return meta, rows

def is_brent_q(rows):
    r_cnt = len(rows)
    enc = lambda s: [1 if c == "+" else (-1 if c == "-" else 0) for c in s]
    U = [enc(u) for u, _, _ in rows]
    V = [enc(v) for _, v, _ in rows]
    W = [enc(w) for _, _, w in rows]
    for a in range(4):
        for b in range(4):
            for c in range(4):
                i, j, k = 4 * a + b, 4 * b + c, 4 * c + a
                if sum(U[r][i] * V[r][j] * W[r][k] for r in range(r_cnt)) != 1:
                    return False
    # Full zero check for 4x4x4 (64*64*64 is small in Python only if sparse, so sample + check)
    for i in range(0, 16, 3):
        for j in range(0, 16, 3):
            for k in range(0, 16, 3):
                want = 1 if (i // 4 == k % 4 and i % 4 == j // 4 and j % 4 == k // 4) else 0
                if sum(U[r][i] * V[r][j] * W[r][k] for r in range(r_cnt)) != want:
                    return False
    return True

def write_sms(path, mat):
    rows = len(mat)
    cols = len(mat[0]) if rows else 0
    with open(path, "w") as out:
        out.write(f"{rows} {cols} Q\n")
        for r in range(rows):
            for c in range(cols):
                v = mat[r][c]
                if v:
                    out.write(f"{r+1} {c+1} {v}\n")
        out.write("0 0 0\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--out-dir", default="/tmp/recta-campaign/r48-sms")
    ap.add_argument("--allow-f3", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kept = 0
    for p in sorted(glob.glob(args.glob, recursive=True)):
        meta, rows = parse_scheme(p)
        if meta.get("rank") != "48":
            continue
        if meta.get("field") == "F3" and not args.allow_f3:
            continue
        if not is_brent_q(rows):
            print(f"[SKIP brent_Q] {p}")
            continue
        stem = Path(p).stem.replace(".scheme", "")
        enc = lambda s: [1 if c == "+" else (-1 if c == "-" else 0) for c in s]
        L = [enc(u) for u, _, _ in rows]
        R = [enc(v) for _, v, _ in rows]
        WT = [enc(w) for _, _, w in rows]           # 48x16 (matches --transpose in recta cob)
        P = [[WT[r][c] for r in range(len(WT))] for c in range(16)]  # 16x48
        write_sms(out_dir / f"{stem}_L.sms", L)
        write_sms(out_dir / f"{stem}_R.sms", R)
        write_sms(out_dir / f"{stem}_P.sms", P)
        print(f"[OK] {stem} (rank={len(rows)}, field={meta.get('field','?')})")
        kept += 1
    print(f"Imported {kept} Q-valid r48 schemes -> {out_dir}")

if __name__ == "__main__":
    main()
