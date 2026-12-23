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

#[cfg(test)]
pub(crate) fn with_backend_mode<T>(portable: bool, f: impl FnOnce() -> T) -> T {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = FORCE_PORTABLE.swap(portable, Ordering::SeqCst);
    let out = f();
    FORCE_PORTABLE.store(prev, Ordering::SeqCst);
    out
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
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `avx512vbmi` support at runtime,
/// and ensure `dist.len()` is a power of two `>= 64` with `0 < s < dist.len()`.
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
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `avx512bitalg` support at runtime.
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
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, and `avx512vl` support at runtime.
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
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `avx512bitalg` support at runtime.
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

/// Compact `[i16; 16]` (32-byte) AVX-512 VL add helper with overflow guard.
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, and `avx512vl` support at runtime.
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

/// Compact `[i16; 16]` (32-byte) AVX-512 VL sub helper with overflow guard.
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, and `avx512vl` support at runtime.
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

/// Compact `[i16; 16]` (32-byte) AVX-512 VL L1-norm helper.
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, and `avx512vl` support at runtime.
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

/// Compact `[i16; 32]` (64-byte ZMM) AVX-512 add helper with overflow guard.
///
/// # Safety
/// Caller must verify `avx512f` and `avx512bw` support at runtime.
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

/// Compact `[i16; 32]` (64-byte ZMM) AVX-512 sub helper with overflow guard.
///
/// # Safety
/// Caller must verify `avx512f` and `avx512bw` support at runtime.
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

/// Compact `[i16; 32]` (64-byte ZMM) AVX-512 L1-norm helper.
///
/// # Safety
/// Caller must verify `avx512f` and `avx512bw` support at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn l1_i16_32_avx512(a: &[i16; 32]) -> i32 {
    use core::arch::x86_64::*;
    unsafe {
        let va = _mm512_loadu_si512(a.as_ptr() as *const __m512i);
        let abs = _mm512_abs_epi16(va);
        let ones = _mm512_set1_epi16(1);
        let s16 = _mm512_madd_epi16(abs, ones);
        _mm512_reduce_add_epi32(s16)
    }
}

/// Vectorized signed-BP L1-drop candidate scoring for compact `[i16; 16]` vectors
/// streamed sequentially over packed unsolved target vectors.
///
/// # Safety
/// Caller must verify `avx512f`, `avx512bw`, and `avx512vl` support at runtime, and guarantee
/// `|t[c]| <= 8191`, `|cand[c]| <= 8191`, and `unsolved_vecs.len() == unsolved_l1.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn score_signed_bp_i16_16_avx512(
    cand: &[i16; 16],
    unsolved_vecs: &[[i16; 16]],
    unsolved_l1: &[i32],
) -> i64 {
    use core::arch::x86_64::*;
    debug_assert_eq!(unsolved_vecs.len(), unsolved_l1.len());
    let mut score = 0i64;
    unsafe {
        let vk256 = _mm256_loadu_si256(cand.as_ptr() as *const __m256i);
        let vk512 = _mm512_broadcast_i64x4(vk256);
        let ones512 = _mm512_set1_epi16(1);
        let n = unsolved_vecs.len();
        let vptr = unsolved_vecs.as_ptr();
        let lptr = unsolved_l1.as_ptr();
        let mut i = 0usize;

        #[inline(always)]
        fn accum(score: &mut i64, tl1: i32, rem_p: i32, rem_m: i32) {
            let rem_l1 = rem_p.min(rem_m);
            let gain = tl1 - rem_l1;
            if gain > 0 {
                *score += (gain as i64) * 4;
                if rem_l1 <= 1 {
                    *score += 60;
                } else if rem_l1 == 2 {
                    *score += 20;
                }
            }
        }

        // Process 2 target vectors (64 bytes) per iteration in full 512-bit ZMM registers.
        while i + 2 <= n {
            let vt = _mm512_loadu_si512(vptr.add(i) as *const __m512i);
            let abs_p = _mm512_abs_epi16(_mm512_sub_epi16(vt, vk512));
            let abs_m = _mm512_abs_epi16(_mm512_add_epi16(vt, vk512));
            let sp = _mm512_madd_epi16(abs_p, ones512);
            let sm = _mm512_madd_epi16(abs_m, ones512);
            // Fast 128-bit lane reduction using shuffle+add (avoids multi-uop hadd on Zen 4).
            let p_a = _mm512_add_epi32(sp, _mm512_shuffle_epi32(sp, 0xB1));
            let p_b = _mm512_add_epi32(p_a, _mm512_shuffle_epi32(p_a, 0x4E));
            let m_a = _mm512_add_epi32(sm, _mm512_shuffle_epi32(sm, 0xB1));
            let m_b = _mm512_add_epi32(m_a, _mm512_shuffle_epi32(m_a, 0x4E));
            let p0 = _mm512_castsi512_si256(p_b);
            let p1 = _mm512_extracti64x4_epi64(p_b, 1);
            let m0 = _mm512_castsi512_si256(m_b);
            let m1 = _mm512_extracti64x4_epi64(m_b, 1);
            let t0_p = _mm_cvtsi128_si32(_mm256_castsi256_si128(p0))
                + _mm_cvtsi128_si32(_mm256_extracti128_si256(p0, 1));
            let t0_m = _mm_cvtsi128_si32(_mm256_castsi256_si128(m0))
                + _mm_cvtsi128_si32(_mm256_extracti128_si256(m0, 1));
            let t1_p = _mm_cvtsi128_si32(_mm256_castsi256_si128(p1))
                + _mm_cvtsi128_si32(_mm256_extracti128_si256(p1, 1));
            let t1_m = _mm_cvtsi128_si32(_mm256_castsi256_si128(m1))
                + _mm_cvtsi128_si32(_mm256_extracti128_si256(m1, 1));
            accum(&mut score, *lptr.add(i), t0_p, t0_m);
            accum(&mut score, *lptr.add(i + 1), t1_p, t1_m);
            i += 2;
        }
        if i < n {
            let ones256 = _mm256_set1_epi16(1);
            let vt = _mm256_loadu_si256(vptr.add(i) as *const __m256i);
            let abs_p = _mm256_abs_epi16(_mm256_sub_epi16(vt, vk256));
            let abs_m = _mm256_abs_epi16(_mm256_add_epi16(vt, vk256));
            let sp8 = _mm256_madd_epi16(abs_p, ones256);
            let sm8 = _mm256_madd_epi16(abs_m, ones256);
            let sp4 = _mm_add_epi32(_mm256_castsi256_si128(sp8), _mm256_extracti128_si256(sp8, 1));
            let sm4 = _mm_add_epi32(_mm256_castsi256_si128(sm8), _mm256_extracti128_si256(sm8, 1));
            let sp2 = _mm_add_epi32(sp4, _mm_shuffle_epi32(sp4, 0xB1));
            let sp1 = _mm_add_epi32(sp2, _mm_shuffle_epi32(sp2, 0x4E));
            let sm2 = _mm_add_epi32(sm4, _mm_shuffle_epi32(sm4, 0xB1));
            let sm1 = _mm_add_epi32(sm2, _mm_shuffle_epi32(sm2, 0x4E));
            accum(&mut score, *lptr.add(i), _mm_cvtsi128_si32(sp1), _mm_cvtsi128_si32(sm1));
        }
    }
    score
}

/// Vectorized signed-BP L1-drop candidate scoring for compact `[i16; 32]` vectors (512-bit ZMM).
///
/// # Safety
/// Caller must verify `avx512f` and `avx512bw` support at runtime, and guarantee
/// `|t[c]| <= 8191`, `|cand[c]| <= 8191`, and `unsolved_vecs.len() == unsolved_l1.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn score_signed_bp_i16_32_avx512(
    cand: &[i16; 32],
    unsolved_vecs: &[[i16; 32]],
    unsolved_l1: &[i32],
) -> i64 {
    use core::arch::x86_64::*;
    debug_assert_eq!(unsolved_vecs.len(), unsolved_l1.len());
    let mut score = 0i64;
    unsafe {
        let vk = _mm512_loadu_si512(cand.as_ptr() as *const __m512i);
        let ones = _mm512_set1_epi16(1);
        let n = unsolved_vecs.len();
        let vptr = unsolved_vecs.as_ptr();
        let lptr = unsolved_l1.as_ptr();
        for i in 0..n {
            let vt = _mm512_loadu_si512(vptr.add(i) as *const __m512i);
            let abs_p = _mm512_abs_epi16(_mm512_sub_epi16(vt, vk));
            let abs_m = _mm512_abs_epi16(_mm512_add_epi16(vt, vk));
            let rem_p = _mm512_reduce_add_epi32(_mm512_madd_epi16(abs_p, ones));
            let rem_m = _mm512_reduce_add_epi32(_mm512_madd_epi16(abs_m, ones));
            let rem_l1 = rem_p.min(rem_m);
            let gain = *lptr.add(i) - rem_l1;
            if gain > 0 {
                score += (gain as i64) * 4;
                if rem_l1 <= 1 {
                    score += 60;
                } else if rem_l1 == 2 {
                    score += 20;
                }
            }
        }
    }
    score
}

/// Sign-normalized `a + b` / `a - b` for `[i16; 16]` with overflow guard.
#[inline(always)]
pub fn add_i16_16_portable(a: &[i16; 16], b: &[i16; 16]) -> Option<[i16; 16]> {
    let mut out = [0i16; 16];
    for c in 0..16 {
        out[c] = a[c].checked_add(b[c])?;
    }
    Some(out)
}

#[inline(always)]
pub fn sub_i16_16_portable(a: &[i16; 16], b: &[i16; 16]) -> Option<[i16; 16]> {
    let mut out = [0i16; 16];
    for c in 0..16 {
        out[c] = a[c].checked_sub(b[c])?;
    }
    Some(out)
}

#[inline(always)]
pub fn l1_i16_16_portable(a: &[i16; 16]) -> i32 {
    let mut s = 0i32;
    for &x in a {
        s += (x as i32).abs();
    }
    s
}

#[inline(always)]
pub fn score_signed_bp_i16_16_portable(
    cand: &[i16; 16],
    unsolved_vecs: &[[i16; 16]],
    unsolved_l1: &[i32],
) -> i64 {
    let mut score = 0i64;
    for (tr, &tl1) in unsolved_vecs.iter().zip(unsolved_l1.iter()) {
        let mut rp = 0i32;
        let mut rm = 0i32;
        for c in 0..16 {
            let tc = tr[c] as i32;
            let kc = cand[c] as i32;
            rp += (tc - kc).abs();
            rm += (tc + kc).abs();
        }
        let rem_l1 = rp.min(rm);
        let gain = tl1 - rem_l1;
        if gain > 0 {
            score += (gain as i64) * 4;
            if rem_l1 <= 1 {
                score += 60;
            } else if rem_l1 == 2 {
                score += 20;
            }
        }
    }
    score
}

#[inline(always)]
pub fn score_signed_bp_i16_32_portable(
    cand: &[i16; 32],
    unsolved_vecs: &[[i16; 32]],
    unsolved_l1: &[i32],
) -> i64 {
    let mut score = 0i64;
    for (tr, &tl1) in unsolved_vecs.iter().zip(unsolved_l1.iter()) {
        let mut rp = 0i32;
        let mut rm = 0i32;
        for c in 0..32 {
            let tc = tr[c] as i32;
            let kc = cand[c] as i32;
            rp += (tc - kc).abs();
            rm += (tc + kc).abs();
        }
        let rem_l1 = rp.min(rm);
        let gain = tl1 - rem_l1;
        if gain > 0 {
            score += (gain as i64) * 4;
            if rem_l1 <= 1 {
                score += 60;
            } else if rem_l1 == 2 {
                score += 20;
            }
        }
    }
    score
}

#[inline(always)]
pub fn l1_i16_32_portable(a: &[i16; 32]) -> i32 {
    let mut s = 0i32;
    for &x in a {
        s += (x as i32).abs();
    }
    s
}

#[inline(always)]
pub fn add_i16_32_portable(a: &[i16; 32], b: &[i16; 32]) -> Option<[i16; 32]> {
    let mut out = [0i16; 32];
    for c in 0..32 {
        out[c] = a[c].checked_add(b[c])?;
    }
    Some(out)
}

#[inline(always)]
pub fn sub_i16_32_portable(a: &[i16; 32], b: &[i16; 32]) -> Option<[i16; 32]> {
    let mut out = [0i16; 32];
    for c in 0..32 {
        out[c] = a[c].checked_sub(b[c])?;
    }
    Some(out)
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

    #[test]
    fn avx512_i16_scoring_and_ops_match_portable() {
        if !use_avx512() {
            return;
        }
        let mut rng = Rng::from_seed(12345);
        let mut t16 = Vec::new();
        let mut l16 = Vec::new();
        for _ in 0..48 {
            let mut v = [0i16; 16];
            for x in &mut v {
                *x = rng.gen_range_usize(17) as i16 - 8;
            }
            l16.push(l1_i16_16_portable(&v));
            assert_eq!(l1_i16_16_portable(&v), unsafe { l1_i16_16_avx512(&v) });
            t16.push(v);
        }
        let mut c16 = [0i16; 16];
        for x in &mut c16 {
            *x = rng.gen_range_usize(9) as i16 - 4;
        }
        assert_eq!(
            add_i16_16_portable(&t16[0], &c16),
            unsafe { add_i16_16_avx512(&t16[0], &c16) }
        );
        assert_eq!(
            sub_i16_16_portable(&t16[0], &c16),
            unsafe { sub_i16_16_avx512(&t16[0], &c16) }
        );
        assert_eq!(
            score_signed_bp_i16_16_portable(&c16, &t16, &l16),
            unsafe { score_signed_bp_i16_16_avx512(&c16, &t16, &l16) }
        );

        let mut t32 = Vec::new();
        let mut l32 = Vec::new();
        for _ in 0..48 {
            let mut v = [0i16; 32];
            for x in &mut v {
                *x = rng.gen_range_usize(17) as i16 - 8;
            }
            l32.push(l1_i16_32_portable(&v));
            assert_eq!(l1_i16_32_portable(&v), unsafe { l1_i16_32_avx512(&v) });
            t32.push(v);
        }
        let mut c32 = [0i16; 32];
        for x in &mut c32 {
            *x = rng.gen_range_usize(9) as i16 - 4;
        }
        assert_eq!(
            add_i16_32_portable(&t32[0], &c32),
            unsafe { add_i16_32_avx512(&t32[0], &c32) }
        );
        assert_eq!(
            sub_i16_32_portable(&t32[0], &c32),
            unsafe { sub_i16_32_avx512(&t32[0], &c32) }
        );
        assert_eq!(
            score_signed_bp_i16_32_portable(&c32, &t32, &l32),
            unsafe { score_signed_bp_i16_32_avx512(&c32, &t32, &l32) }
        );
    }
}
