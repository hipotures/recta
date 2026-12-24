use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::Path;

const MOD_P: u64 = 1_000_000_007;

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn lcm_u128(a: u128, b: u128) -> Option<u128> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    let g = gcd_u128(a, b);
    (a / g).checked_mul(b)
}

fn is_pow2(x: u128) -> bool {
    x > 0 && (x & (x - 1)) == 0
}

fn mod_norm(x: i128) -> u64 {
    x.rem_euclid(MOD_P as i128) as u64
}

fn mod_mul(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % (MOD_P as u128)) as u64
}

fn mod_sub(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { a + MOD_P - b }
}

fn mod_pow(mut a: u64, mut e: u64) -> u64 {
    let mut r = 1u64;
    while e > 0 {
        if (e & 1) == 1 {
            r = mod_mul(r, a);
        }
        a = mod_mul(a, a);
        e >>= 1;
    }
    r
}

fn mod_inv(a: u64) -> u64 {
    mod_pow(a, MOD_P - 2)
}

fn parse_rat(tok: &str) -> Result<(i128, u128), String> {
    if let Some((n_s, d_s)) = tok.split_once('/') {
        let mut n: i128 = n_s.parse().map_err(|e| format!("bad num {n_s}: {e}"))?;
        let d_raw: i128 = d_s.parse().map_err(|e| format!("bad den {d_s}: {e}"))?;
        if d_raw == 0 {
            return Err("zero denominator".into());
        }
        let d = if d_raw < 0 {
            n = -n;
            d_raw.unsigned_abs()
        } else {
            d_raw as u128
        };
        let g = gcd_u128(n.unsigned_abs(), d);
        Ok((n / (g as i128), d / g))
    } else {
        let n: i128 = tok.parse().map_err(|e| format!("bad int {tok}: {e}"))?;
        Ok((n, 1))
    }
}

fn load_sms_scaled(path: &Path) -> Result<(Vec<Vec<i128>>, String), String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut lines = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    let hdr = lines.next().ok_or("empty sms")?;
    let parts: Vec<&str> = hdr.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(format!("bad header: {hdr}"));
    }
    let rows: usize = parts[0].parse().map_err(|e| format!("bad rows: {e}"))?;
    let cols: usize = parts[1].parse().map_err(|e| format!("bad cols: {e}"))?;

    let mut entries: Vec<(usize, usize, i128, u128)> = Vec::new();
    let mut lcm_den = 1u128;
    for ln in lines {
        let p: Vec<&str> = ln.split_whitespace().collect();
        if p.len() < 3 {
            continue;
        }
        let r: usize = p[0].parse().map_err(|e| format!("bad r: {e}"))?;
        let c: usize = p[1].parse().map_err(|e| format!("bad c: {e}"))?;
        if r == 0 && c == 0 {
            break;
        }
        let (n, d) = parse_rat(p[2])?;
        if n != 0 {
            lcm_den = lcm_u128(lcm_den, d).ok_or("lcm overflow")?;
            entries.push((r - 1, c - 1, n, d));
        }
    }

    let ring = if lcm_den == 1 {
        "Z".to_string()
    } else if is_pow2(lcm_den) {
        format!("Z[1/{lcm_den}]")
    } else {
        format!("Q(/{lcm_den})")
    };

    let mut mat = vec![vec![0i128; cols]; rows];
    for (r, c, n, d) in entries {
        let factor = (lcm_den / d) as i128;
        mat[r][c] = n.checked_mul(factor).ok_or("entry scale overflow")?;
    }

    // Orient as rank x dim (48 x 16) so P (16 x 48) is analyzed identically to L and R.
    if rows < cols {
        let mut tr = vec![vec![0i128; rows]; cols];
        for r in 0..rows {
            for c in 0..cols {
                tr[c][r] = mat[r][c];
            }
        }
        mat = tr;
    }

    // Divide out global matrix GCD if > 1.
    let mut g_all = 0u128;
    for row in &mat {
        for &v in row {
            if v != 0 {
                g_all = gcd_u128(g_all, v.unsigned_abs());
            }
        }
    }
    if g_all > 1 {
        let g_i = g_all as i128;
        for row in &mut mat {
            for v in row {
                *v /= g_i;
            }
        }
    }

    Ok((mat, ring))
}

fn sign_norm(v: &[i128]) -> Option<Vec<i128>> {
    let first = v.iter().copied().find(|&x| x != 0)?;
    if first > 0 {
        Some(v.to_vec())
    } else {
        Some(v.iter().map(|&x| -x).collect())
    }
}

fn proj_norm(v: &[i128]) -> Option<Vec<i128>> {
    let first = v.iter().copied().find(|&x| x != 0)?;
    let mut g = 0u128;
    for &x in v {
        if x != 0 {
            g = gcd_u128(g, x.unsigned_abs());
        }
    }
    let s = if first > 0 { 1i128 } else { -1i128 };
    let gi = g as i128;
    Some(v.iter().map(|&x| (x / gi) * s).collect())
}

fn is_dyadic_ratio(num: i128, den: i128) -> bool {
    if num == 0 || den == 0 {
        return false;
    }
    let a = num.unsigned_abs();
    let b = den.unsigned_abs();
    let g = gcd_u128(a, b);
    is_pow2(a / g) && is_pow2(b / g)
}

fn analyze_leg(scheme: &str, leg: &str, path: &Path) {
    let (rows, ring) = match load_sms_scaled(path) {
        Ok(x) => x,
        Err(e) => {
            println!("{scheme:<26} {leg:<3} ERROR: {e}");
            return;
        }
    };
    let n = rows.len();
    let k = rows[0].len();

    let mut set_sign: HashSet<Vec<i128>> = HashSet::new();
    let mut set_proj: HashSet<Vec<i128>> = HashSet::new();
    for r in &rows {
        if let Some(sv) = sign_norm(r) {
            set_sign.insert(sv);
        }
        if let Some(pv) = proj_norm(r) {
            set_proj.insert(pv);
        }
    }

    // Precompute modular rows for fast rank-2 screening over F_p.
    let mod_rows: Vec<Vec<u64>> = rows
        .iter()
        .map(|r| r.iter().map(|&x| mod_norm(x)).collect())
        .collect();

    let mut tri_exact = 0usize;
    let mut tri_dyad = 0usize;
    let mut tri_rat = 0usize;
    let mut tri_ovf = 0usize;

    let mut b_tmp = vec![0u64; k];
    let mut c_tmp = vec![0u64; k];

    for i in 0..n {
        let Some(p1) = (0..k).find(|&c| mod_rows[i][c] != 0) else {
            continue;
        };
        let inv1 = mod_inv(mod_rows[i][p1]);
        for j in (i + 1)..n {
            let f_ji = mod_mul(mod_rows[j][p1], inv1);
            let mut p2 = None;
            for col in 0..k {
                let v = mod_sub(mod_rows[j][col], mod_mul(f_ji, mod_rows[i][col]));
                b_tmp[col] = v;
                if p2.is_none() && v != 0 {
                    p2 = Some(col);
                }
            }
            let Some(p2) = p2 else {
                continue; // collinear pair
            };
            let inv2 = mod_inv(b_tmp[p2]);
            for m in (j + 1)..n {
                let f_mi = mod_mul(mod_rows[m][p1], inv1);
                for col in 0..k {
                    c_tmp[col] = mod_sub(mod_rows[m][col], mod_mul(f_mi, mod_rows[i][col]));
                }
                let f_mj = mod_mul(c_tmp[p2], inv2);
                let mut zero_all = true;
                for col in 0..k {
                    let v = mod_sub(c_tmp[col], mod_mul(f_mj, b_tmp[col]));
                    if v != 0 {
                        zero_all = false;
                        break;
                    }
                }
                if !zero_all {
                    continue;
                }
                // Exact 2x2 verification on (p1, p2) over Z: det * r_m == na * r_i + nb * r_j
                let (a1, a2) = (rows[i][p1], rows[i][p2]);
                let (b1, b2) = (rows[j][p1], rows[j][p2]);
                let (c1, c2) = (rows[m][p1], rows[m][p2]);
                let det = a1.checked_mul(b2).and_then(|x| b1.checked_mul(a2).and_then(|y| x.checked_sub(y)));
                let na = c1.checked_mul(b2).and_then(|x| b1.checked_mul(c2).and_then(|y| x.checked_sub(y)));
                let nb = a1.checked_mul(c2).and_then(|x| c1.checked_mul(a2).and_then(|y| x.checked_sub(y)));
                let (Some(det), Some(na), Some(nb)) = (det, na, nb) else {
                    tri_ovf += 1;
                    continue;
                };
                if det == 0 || na == 0 || nb == 0 {
                    continue;
                }
                let mut exact = true;
                let mut ovf = false;
                for col in 0..k {
                    let lhs = det.checked_mul(rows[m][col]);
                    let rhs = na
                        .checked_mul(rows[i][col])
                        .and_then(|x| nb.checked_mul(rows[j][col]).and_then(|y| x.checked_add(y)));
                    match (lhs, rhs) {
                        (Some(l), Some(r)) => {
                            if l != r {
                                exact = false;
                                break;
                            }
                        }
                        _ => {
                            ovf = true;
                            break;
                        }
                    }
                }
                if ovf {
                    tri_ovf += 1;
                    continue;
                }
                if !exact {
                    continue;
                }
                let ad = det.unsigned_abs();
                if na.unsigned_abs() == ad && nb.unsigned_abs() == ad {
                    tri_exact += 1;
                } else if is_dyadic_ratio(na, det) && is_dyadic_ratio(nb, det) {
                    tri_dyad += 1;
                } else {
                    tri_rat += 1;
                }
            }
        }
    }

    // Shared exact signed pair-sums H = +/- (r_i +/- r_j).
    let mut h_map: HashMap<Vec<i128>, usize> = HashMap::new();
    let mut buf = vec![0i128; k];
    for i in 0..n {
        for j in (i + 1)..n {
            for &sgn in &[1i128, -1i128] {
                for col in 0..k {
                    buf[col] = rows[i][col] + sgn * rows[j][col];
                }
                if let Some(sv) = sign_norm(&buf) {
                    *h_map.entry(sv).or_insert(0) += 1;
                }
            }
        }
    }
    let max_h = h_map.values().copied().max().unwrap_or(0);
    let h4_cnt = h_map.values().filter(|&&c| c >= 4).count();

    println!(
        "{scheme:<26} {leg:<3} {ring:<10} {:>6} {:>6} {:>6} {:>6} {:>6} {:>5} {:>5}{}",
        set_sign.len(),
        set_proj.len(),
        tri_exact,
        tri_dyad,
        tri_rat,
        max_h,
        h4_cnt,
        if tri_ovf > 0 { format!(" ovf={tri_ovf}") } else { String::new() }
    );
}

fn main() {
    let dir = env::args().nth(1).unwrap_or_else(|| "/tmp/plinopt-ref/data".to_string());
    let mut prefixes: Vec<String> = fs::read_dir(&dir)
        .expect("read_dir failed")
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|name| {
            name.contains("48_")
                && name.ends_with("_L.sms")
                && !name.contains("ALT")
                && !name.contains("CoB")
        })
        .map(|name| name.trim_end_matches("_L.sms").to_string())
        .collect();
    prefixes.sort();

    println!(
        "{:<26} {:<3} {:<10} {:>6} {:>6} {:>6} {:>6} {:>6} {:>5} {:>5}",
        "scheme", "leg", "ring", "uniq±", "uniqQ", "tri_1", "tri_2", "tri_Q", "max_H", "H>=4"
    );
    println!("{}", "-".repeat(92));
    for pref in prefixes {
        let short = pref.trim_start_matches("4x4x4_");
        for leg in ["L", "R", "P"] {
            let p = Path::new(&dir).join(format!("{pref}_{leg}.sms"));
            if p.exists() {
                analyze_leg(short, leg, &p);
            }
        }
    }
}
