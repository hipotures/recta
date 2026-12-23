//! Runtime-dispatched AMD Zen 4 AVX-512 SIMD kernels
//! (`avx512f`, `avx512bw`, `avx512vl`, `avx512vbmi`, `avx512bitalg`, `avx512vpopcntdq`).
//!
//! All functions have exact portable fallbacks and are dispatched via `use_avx512()`,
//! which honors `--backend portable` via a global `AtomicBool`.

use std::sync::atomic::{AtomicBool, Ordering};

static FORCE_PORTABLE: AtomicBool = AtomicBool::new(false);

pub fn set_force_portable(portable: bool) {
    FORCE_PORTABLE.store(portable, Ordering::Relaxed);
}

#[inline]
pub fn use_avx512() -> bool {
    if FORCE_PORTABLE.load(Ordering::Relaxed) {
        return false;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS.get_or_init(|| {
            std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("avx512vbmi")
                && std::is_x86_feature_detected!("avx512bitalg")
                && std::is_x86_feature_detected!("avx512vpopcntdq")
        })
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Vectorized `F_2` exact distance-table update using Zen 4 AVX-512:
/// - For `s < 64`: intra-ZMM permutation via `_mm512_permutexvar_epi8` (VBMI) + `_mm512_adds_epu8` + `_mm512_min_epu8`.
/// - For `s >= 64`: paired 64-byte block loads/stores via `_mm512_adds_epu8` + `_mm512_min_epu8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub unsafe fn update_dist_inplace_avx512(dist: &mut [u8], s: usize) {
    use core::arch::x86_64::*;
    let n = dist.len();
    debug_assert!(s != 0 && s < n && n >= 64 && n.is_power_of_two());
    let ones = _mm512_set1_epi8(1);
    let ptr = dist.as_mut_ptr();

    if s < 64 {
        let mut idx_arr = [0u8; 64];
        for (i, slot) in idx_arr.iter_mut().enumerate() {
            *slot = (i ^ s) as u8;
        }
        unsafe {
            let perm = _mm512_loadu_si512(idx_arr.as_ptr() as *const __m512i);
            let mut base = 0usize;
            while base < n {
                let a = _mm512_loadu_si512(ptr.add(base) as *const __m512i);
                let b = _mm512_permutexvar_epi8(perm, a);
                let nb = _mm512_adds_epu8(b, ones);
                let res = _mm512_min_epu8(a, nb);
                _mm512_storeu_si512(ptr.add(base) as *mut __m512i, res);
                base += 64;
            }
        }
        return;
    }

    let msb = 1usize << (usize::BITS - 1 - s.leading_zeros());
    let low_s = s & (msb - 1);
    // Align cleanly when low_s is a multiple of 64 (common case or handle general pairs in 64B blocks).
    let mut v = 0usize;
    unsafe {
        if (s & 63) == 0 {
            while v < n {
                let block_end = (v | (msb - 1)) + 1;
                let mut u = v;
                while u < block_end {
                    let w = u ^ s;
                    let a = _mm512_loadu_si512(ptr.add(u) as *const __m512i);
                    let b = _mm512_loadu_si512(ptr.add(w) as *const __m512i);
                    let nb = _mm512_adds_epu8(b, ones);
                    let na = _mm512_adds_epu8(a, ones);
                    let ra = _mm512_min_epu8(a, nb);
                    let rb = _mm512_min_epu8(b, na);
                    _mm512_storeu_si512(ptr.add(u) as *mut __m512i, ra);
                    _mm512_storeu_si512(ptr.add(w) as *mut __m512i, rb);
                    u += 64;
                }
                v = block_end + msb;
            }
        } else {
            // General `low_s`: lane-permute the paired 64-byte block using VBMI!
            let mut idx_arr = [0u8; 64];
            let s_low6 = s & 63;
            for (i, slot) in idx_arr.iter_mut().enumerate() {
                *slot = (i ^ s_low6) as u8;
            }
            let perm = _mm512_loadu_si512(idx_arr.as_ptr() as *const __m512i);
            let s_hi = s & !63;
            let _ = low_s;
            while v < n {
                let block_end = (v | (msb - 1)) + 1;
                let mut u = v;
                while u < block_end {
                    let w = u ^ s_hi;
                    let a = _mm512_loadu_si512(ptr.add(u) as *const __m512i);
                    let b_raw = _mm512_loadu_si512(ptr.add(w) as *const __m512i);
                    let b = _mm512_permutexvar_epi8(perm, b_raw);
                    let nb = _mm512_adds_epu8(b, ones);
                    let na = _mm512_adds_epu8(a, ones);
                    let ra = _mm512_min_epu8(a, nb);
                    let rb = _mm512_permutexvar_epi8(perm, _mm512_min_epu8(b, na));
                    _mm512_storeu_si512(ptr.add(u) as *mut __m512i, ra);
                    _mm512_storeu_si512(ptr.add(w) as *mut __m512i, rb);
                    u += 64;
                }
                v = block_end + msb;
            }
        }
    }
}

/// Vectorized `basis_swap_weight` using `_mm512_popcnt_epi16` (`vpopcntw`) over `u16` rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bitalg")]
pub unsafe fn basis_swap_weight_avx512(m_alt: &[u16], slot: usize, r_idx: usize) -> usize {
    use core::arch::x86_64::*;
    let n = m_alt.len();
    let slot_bit = 1u16 << slot;
    let mask = m_alt[r_idx] ^ slot_bit;
    unsafe {
        let v_slot = _mm512_set1_epi16(slot_bit as i16);
        let v_mask = _mm512_set1_epi16(mask as i16);
        let v_zero = _mm512_setzero_si512();
        let v_one = _mm512_set1_epi16(1);
        let mut total = _mm512_setzero_si512();
        let ptr = m_alt.as_ptr();
        let mut i = 0usize;
        while i + 32 <= n {
            let v = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
            let has_slot = _mm512_test_epi16_mask(v, v_slot);
            let m_xor = _mm512_maskz_mov_epi16(has_slot, v_mask);
            let nv = _mm512_xor_si512(v, m_xor);
            let pop = _mm512_popcnt_epi16(nv);
            let gt1 = _mm512_cmpgt_epu16_mask(pop, v_one);
            let contrib = _mm512_mask_mov_epi16(v_zero, gt1, pop);
            total = _mm512_add_epi16(total, contrib);
            i += 32;
        }
        let mut lanes = [0u16; 32];
        _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, total);
        let mut w: usize = lanes.iter().map(|&x| x as usize).sum();
        // Note: row r_idx always has `slot_bit` set, so `m_alt[r_idx] ^ mask == slot_bit`
        // (popcount == 1, excluded by `gt1`), contributing 0 automatically.
        for (idx, &v) in m_alt[i..].iter().enumerate() {
            let actual = i + idx;
            let nv = if actual == r_idx {
                slot_bit
            } else if (v >> slot) & 1 == 1 {
                v ^ mask
            } else {
                v
            };
            let p = nv.count_ones() as usize;
            if p > 1 {
                w += p;
            }
        }
        w
    }
}

/// Vectorized `apply_basis_swap` using AVX-512 masked XOR.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn apply_basis_swap_avx512(
    m_alt: &mut [u16],
    basis_rows: &mut [usize; 16],
    slot: usize,
    r_idx: usize,
) {
    use core::arch::x86_64::*;
    let n = m_alt.len();
    let slot_bit = 1u16 << slot;
    let mask = m_alt[r_idx] ^ slot_bit;
    unsafe {
        let v_slot = _mm512_set1_epi16(slot_bit as i16);
        let v_mask = _mm512_set1_epi16(mask as i16);
        let ptr = m_alt.as_mut_ptr();
        let mut i = 0usize;
        while i + 32 <= n {
            let v = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
            let has_slot = _mm512_test_epi16_mask(v, v_slot);
            let m_xor = _mm512_maskz_mov_epi16(has_slot, v_mask);
            let nv = _mm512_xor_si512(v, m_xor);
            _mm512_storeu_si512(ptr.add(i) as *mut __m512i, nv);
            i += 32;
        }
        for v in &mut m_alt[i..] {
            if (*v >> slot) & 1 == 1 {
                *v ^= mask;
            }
        }
    }
    m_alt[r_idx] = slot_bit;
    basis_rows[slot] = r_idx;
}

/// Vectorized `cob_metrics_f2` using `_mm512_popcnt_epi16` (`vpopcntw`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bitalg")]
pub unsafe fn cob_metrics_f2_avx512(rows: &[u16], m: &[u16; 16]) -> (usize, usize) {
    use core::arch::x86_64::*;
    let n = rows.len();
    let mut nnz = 0usize;
    let mut canon = 0usize;
    unsafe {
        let v_one = _mm512_set1_epi16(1);
        let mut buf = [0u16; 32];
        let mut i = 0usize;
        while i < n {
            let cnt = (n - i).min(32);
            for k in 0..cnt {
                let mut out = 0u16;
                let mut x = *rows.get_unchecked(i + k);
                while x != 0 {
                    let bit = x.trailing_zeros() as usize;
                    out ^= *m.get_unchecked(bit);
                    x &= x - 1;
                }
                buf[k] = out;
            }
            for k in cnt..32 {
                buf[k] = 0;
            }
            let v = _mm512_loadu_si512(buf.as_ptr() as *const __m512i);
            let pop = _mm512_popcnt_epi16(v);
            let eq1 = _mm512_cmpeq_epi16_mask(pop, v_one);
            canon += eq1.count_ones() as usize;
            let mut pops = [0u16; 32];
            _mm512_storeu_si512(pops.as_mut_ptr() as *mut __m512i, pop);
            nnz += pops[..cnt].iter().map(|&x| x as usize).sum::<usize>();
            i += cnt;
        }
    }
    (nnz, canon)
}

/// Compact `[i16; 16]` (32-byte) AVX-512 VL add/sub/l1/sign_norm helpers for Ambient BP.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn add_i16_16_avx512(a: &[i16; 16], b: &[i16; 16]) -> Option<[i16; 16]> {
    use core::arch::x86_64::*;
    unsafe {
        let va = _mm256_loadu_si256(a.as_ptr() as *const __m256i);
        let vb = _mm256_loadu_si256(b.as_ptr() as *const __m256i);
        let sum = _mm256_add_epi16(va, vb);
        let sat = _mm256_adds_epi16(va, vb);
        if _mm256_cmpeq_epi16_mask(sum, sat) != 0xFFFF {
            return None;
        }
        let mut out = [0i16; 16];
        _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, sum);
        Some(out)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn sub_i16_16_avx512(a: &[i16; 16], b: &[i16; 16]) -> Option<[i16; 16]> {
    use core::arch::x86_64::*;
    unsafe {
        let va = _mm256_loadu_si256(a.as_ptr() as *const __m256i);
        let vb = _mm256_loadu_si256(b.as_ptr() as *const __m256i);
        let diff = _mm256_sub_epi16(va, vb);
        let sat = _mm256_subs_epi16(va, vb);
        if _mm256_cmpeq_epi16_mask(diff, sat) != 0xFFFF {
            return None;
        }
        let mut out = [0i16; 16];
        _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, diff);
        Some(out)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn l1_i16_16_avx512(a: &[i16; 16]) -> i32 {
    use core::arch::x86_64::*;
    unsafe {
        let va = _mm256_loadu_si256(a.as_ptr() as *const __m256i);
        let abs = _mm256_abs_epi16(va);
        let mut buf = [0i16; 16];
        _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, abs);
        buf.iter().map(|&x| x as i32).sum()
    }
}

/// Compact `[i16; 32]` (64-byte ZMM) AVX-512 add/sub/l1 helpers for Ambient BP.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn add_i16_32_avx512(a: &[i16; 32], b: &[i16; 32]) -> Option<[i16; 32]> {
    use core::arch::x86_64::*;
    unsafe {
        let va = _mm512_loadu_si512(a.as_ptr() as *const __m512i);
        let vb = _mm512_loadu_si512(b.as_ptr() as *const __m512i);
        let sum = _mm512_add_epi16(va, vb);
        let sat = _mm512_adds_epi16(va, vb);
        if _mm512_cmpeq_epi16_mask(sum, sat) != u32::MAX {
            return None;
        }
        let mut out = [0i16; 32];
        _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, sum);
        Some(out)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn sub_i16_32_avx512(a: &[i16; 32], b: &[i16; 32]) -> Option<[i16; 32]> {
    use core::arch::x86_64::*;
    unsafe {
        let va = _mm512_loadu_si512(a.as_ptr() as *const __m512i);
        let vb = _mm512_loadu_si512(b.as_ptr() as *const __m512i);
        let diff = _mm512_sub_epi16(va, vb);
        let sat = _mm512_subs_epi16(va, vb);
        if _mm512_cmpeq_epi16_mask(diff, sat) != u32::MAX {
            return None;
        }
        let mut out = [0i16; 32];
        _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, diff);
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cob_f2::{apply_basis_swap_portable, basis_swap_weight_portable, cob_metrics_f2_portable};
    use crate::rng::Rng;
    use crate::synth_f2::update_dist_inplace_portable;

    #[test]
    fn avx512_dist_update_matches_portable_all_bit_positions() {
        if !use_avx512() {
            return;
        }
        let n = 1usize << 10;
        let mut init = vec![0u8; n];
        for (v, d) in init.iter_mut().enumerate().skip(1) {
            *d = (v.count_ones() as u8) - 1;
        }
        let mut a = init.clone();
        let mut b = init;
        for s in [1usize, 3, 17, 63, 64, 65, 192, 333, 513, 1023] {
            update_dist_inplace_portable(&mut a, s);
            unsafe { update_dist_inplace_avx512(&mut b, s); }
            assert_eq!(a, b, "mismatch for s={s}");
        }
    }

    #[test]
    fn avx512_basis_swap_and_metrics_match_portable() {
        if !use_avx512() {
            return;
        }
        let mut rng = Rng::from_seed(99);
        let mut m_alt_a: Vec<u16> = (0..47).map(|_| (rng.next_u32() as u16).max(1)).collect();
        let mut m_alt_b = m_alt_a.clone();
        let mut br_a = [0usize; 16];
        let mut br_b = [0usize; 16];
        for slot in 0..16 {
            m_alt_a[slot] = 1u16 << slot;
            m_alt_b[slot] = 1u16 << slot;
            br_a[slot] = slot;
            br_b[slot] = slot;
        }
        for _ in 0..16 {
            let slot = rng.gen_range_usize(16);
            if let Some(r_idx) = (16..47).find(|&i| (m_alt_a[i] >> slot) & 1 == 1) {
                let wa = basis_swap_weight_portable(&m_alt_a, slot, r_idx);
                let wb = unsafe { basis_swap_weight_avx512(&m_alt_b, slot, r_idx) };
                assert_eq!(wa, wb, "weight mismatch slot={slot} r_idx={r_idx}");
                apply_basis_swap_portable(&mut m_alt_a, &mut br_a, slot, r_idx);
                unsafe { apply_basis_swap_avx512(&mut m_alt_b, &mut br_b, slot, r_idx); }
                assert_eq!(m_alt_a, m_alt_b);
                assert_eq!(br_a, br_b);
            }
        }
        let mut mat = [0u16; 16];
        for slot in &mut mat {
            *slot = rng.next_u32() as u16;
        }
        assert_eq!(
            cob_metrics_f2_portable(&m_alt_a, &mat),
            unsafe { cob_metrics_f2_avx512(&m_alt_a, &mat) }
        );
    }
}
