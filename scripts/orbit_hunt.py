#!/usr/bin/env python3
import argparse, glob, os, re, shutil, subprocess, sys, time
from fractions import Fraction
from math import gcd
from pathlib import Path

RECTA = "/home/user/DEV/recta/target/release/recta"

def read_sms(path, do_t=False):
    with open(path) as f:
        ls = [x.strip() for x in f if x.strip() and not x.strip().startswith("#")]
    r, c = map(int, ls[0].split()[:2])
    M = [[Fraction(0)] * c for _ in range(r)]
    for ln in ls[1:]:
        p = ln.split()
        if len(p) < 3 or (p[0] == "0" and p[1] == "0"): break
        M[int(p[0]) - 1][int(p[1]) - 1] = Fraction(p[2])
    return [[M[i][j] for i in range(r)] for j in range(c)] if do_t else M

def rank_f2(M):
    lcm_d = 1
    for row in M:
        for v in row:
            if v: lcm_d = lcm_d * v.denominator // gcd(lcm_d, v.denominator)
    piv = []
    for row in M:
        x = 0
        for c, v in enumerate(row):
            if int(v * lcm_d) & 1: x |= (1 << c)
        for p in piv: x = min(x, x ^ p)
        if x: piv.append(x); piv.sort(reverse=True)
    return len(piv)

def run_cmd(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, p.stdout

def parse_cob_q(out):
    m = re.search(r'q=(\d+)\s+\(adds=(\d+)\s+shifts=(\d+)', out)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else (999, 999, 999)

def parse_opt_adds(out):
    m = re.search(r'adds=(\d+)\s+shifts=(\d+)\s+scalings=(\d+)', out)
    return (int(m.group(1)) + int(m.group(2)) + int(m.group(3))) if m else 999

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="Katalog z trójkami *_L.sms, *_R.sms, *_P.sms")
    ap.add_argument("--out-dir", default="/tmp/recta-campaign/orbit-hunt")
    ap.add_argument("--cob-sec", type=int, default=40)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sb_path = out_dir / "scoreboard.tsv"
    done = set()
    best_total = 999
    best_name = "-"

    if sb_path.exists():
        for ln in sb_path.read_text().splitlines()[1:]:
            cols = ln.split("\t")
            if cols:
                done.add(cols[0])
                try:
                    t = int(cols[-2])
                    if t < best_total: best_total, best_name = t, cols[0]
                except ValueError:
                    pass
    else:
        sb_path.write_text("scheme\trf2\tcob_L\tcob_R\tcob_P\topt_L\topt_R\topt_P\ttotal\tC\n")

    prefs = sorted(set(p[:-6] for p in glob.glob(os.path.join(args.in_dir, "*_P.sms"))))
    print(f"[orbit_hunt] found {len(prefs)} schemes in {args.in_dir}, already done={len(done)}")

    for pref in prefs:
        name = os.path.basename(pref)
        if name in done:
            continue
        if not (os.path.exists(f"{pref}_L.sms") and os.path.exists(f"{pref}_R.sms")):
            continue

        # Stage 0: szybki profil 2-adyczny
        rf2 = [rank_f2(read_sms(f"{pref}_{leg}.sms", leg == "P")) for leg in "LRP"]
        rf2_s = ",".join(map(str, rf2))
        sdir = out_dir / name
        sdir.mkdir(exist_ok=True)

        # Stage 1: szybki cob z early-stopem
        cob_q = {}
        aborted = False
        for leg in "LRP":
            cmd = [
                RECTA, "cob", "--matrix", f"{pref}_{leg}.sms",
                "--ring", "z[1/2]", "--d", "16", "--bp-mode",
                "--threads", str(args.threads), "--time-budget-s", str(args.cob_sec),
                "--seed", str(args.seed), "--no-telemetry",
                "--out-prefix", str(sdir / leg),
            ]
            if leg == "P":
                cmd.insert(4, "--transpose")
            _, out = run_cmd(cmd)
            q, _, _ = parse_cob_q(out)
            cob_q[leg] = q
            if (leg == "L" and q > 48) or (leg == "R" and cob_q["L"] + q > 94):
                aborted = True
                break

        raw_tot = cob_q.get("L", 999) + cob_q.get("R", 999) + cob_q.get("P", 999) + 32
        opt_q = {"L": cob_q.get("L", 999), "R": cob_q.get("R", 999), "P": cob_q.get("P", 999)}

        # Stage 2: warmlns tylko dla rokujących
        if not aborted and raw_tot <= 174:
            for leg in "LRP":
                alt = sdir / f"{leg}-d16ALT.sms"
                if not alt.exists(): continue
                cmd = [
                    RECTA, "opt", str(alt), "--allow-row-sign",
                    "--threads", str(args.threads), "--trials", "200000",
                    "--no-telemetry", "-o", str(sdir / f"{leg}-opt.slp"),
                ]
                _, out = run_cmd(cmd)
                opt_q[leg] = min(opt_q[leg], parse_opt_adds(out))

        tot = opt_q["L"] + opt_q["R"] + opt_q["P"] + 32 if not aborted else 999
        C = f"{(tot + 32) / 32:.5f}" if tot < 999 else "-"
        row = f"{name}\t{rf2_s}\t{cob_q.get('L','-')}\t{cob_q.get('R','-')}\t{cob_q.get('P','-')}\t{opt_q['L']}\t{opt_q['R']}\t{opt_q['P']}\t{tot}\t{C}"
        with open(sb_path, "a") as f:
            f.write(row + "\n")
        print(f"[DONE] {row}", flush=True)

        if tot < best_total:
            best_total, best_name = tot, name
            (out_dir / "memo.md").write_text(
                f"orbit-hunt best: {best_name} total={best_total} C={(best_total+32)/32:.5f}\n"
            )
        if tot <= 168:
            hit_dir = out_dir / "HITS_LE_168" / name
            shutil.copytree(sdir, hit_dir, dirs_exist_ok=True)
            print(f"!!! RECORD <= 168: {name} total={tot} saved to {hit_dir} !!!", flush=True)

if __name__ == "__main__":
    main()
