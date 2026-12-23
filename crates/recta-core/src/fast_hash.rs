//! Fast non-cryptographic hashing, O(1)-clear epoch-stamped flat open-addressing tables,
//! and cache-line-padded atomic wrappers to prevent cross-CCD false sharing on Zen 4.

use std::sync::atomic::AtomicUsize;

/// Fast SplitMix/WyHash-inspired 64-bit mixer (zero external deps, strong avalanche).
#[inline(always)]
pub fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline(always)]
pub fn hash_pair_sign(a: usize, b: usize, sign: i8) -> u64 {
    let k = ((a as u64) << 21) ^ ((b as u64) << 1) ^ (if sign < 0 { 1 } else { 0 });
    mix64(k)
}

#[inline(always)]
pub fn hash_i64_slice(slice: &[i64]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64;
    for &v in slice {
        h = mix64(h ^ (v as u64).wrapping_add(0x517C_C1B7_2722_0A95));
    }
    h
}

#[inline(always)]
pub fn hash_i16_16(v: &[i16; 16]) -> u64 {
    unsafe {
        let p = v.as_ptr() as *const u64;
        let a = p.read_unaligned();
        let b = p.add(1).read_unaligned();
        let c = p.add(2).read_unaligned();
        let d = p.add(3).read_unaligned();
        let h1 = (a ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(b ^ 0xBF58_476D_1CE4_E5B9);
        let h2 = (c ^ 0x517C_C1B7_2722_0A95).wrapping_mul(d ^ 0x94D0_49BB_1331_11EB);
        let x = h1 ^ h2.rotate_left(29) ^ a.wrapping_add(c).rotate_left(13) ^ b.wrapping_add(d).rotate_left(43);
        mix64(x)
    }
}

#[inline(always)]
pub fn hash_i16_32(v: &[i16; 32]) -> u64 {
    unsafe {
        let p = v.as_ptr() as *const u64;
        let mut h1 = 0x9E37_79B9_7F4A_7C15u64;
        let mut h2 = 0x517C_C1B7_2722_0A95u64;
        let a0 = p.read_unaligned();
        let a1 = p.add(1).read_unaligned();
        let a2 = p.add(2).read_unaligned();
        let a3 = p.add(3).read_unaligned();
        let a4 = p.add(4).read_unaligned();
        let a5 = p.add(5).read_unaligned();
        let a6 = p.add(6).read_unaligned();
        let a7 = p.add(7).read_unaligned();
        h1 ^= (a0 ^ 0xBF58_476D_1CE4_E5B9).wrapping_mul(a1 ^ 0x94D0_49BB_1331_11EB);
        h2 ^= (a2 ^ 0xD1B5_4A32_D192_ED03).wrapping_mul(a3 ^ 0x9E37_79B9_7F4A_7C15);
        h1 = h1.rotate_left(23) ^ (a4 ^ 0x94D0_49BB_1331_11EB).wrapping_mul(a5 ^ 0x517C_C1B7_2722_0A95);
        h2 = h2.rotate_left(31) ^ (a6 ^ 0xBF58_476D_1CE4_E5B9).wrapping_mul(a7 ^ 0xD1B5_4A32_D192_ED03);
        mix64(h1 ^ h2.rotate_left(17))
    }
}

/// Cache-line-padded atomic counter to eliminate false sharing between CCD0 and CCD1.
#[repr(align(64))]
pub struct CachePaddedAtomicUsize {
    pub inner: AtomicUsize,
}

impl CachePaddedAtomicUsize {
    #[inline]
    pub const fn new(v: usize) -> Self {
        Self { inner: AtomicUsize::new(v) }
    }
}

/// O(1)-clear epoch-stamped flat open-addressing hash table for `(a, b, sign) -> (score, finish_hits)`.
/// Replaces per-gate SipHash `HashMap` allocations in signed Greedy-Intersections.
pub struct FlatPairTable {
    epoch: u32,
    mask: usize,
    epochs: Vec<u32>,
    keys: Vec<u64>,
    scores: Vec<i64>,
    finishes: Vec<i64>,
    used_slots: Vec<usize>,
}

impl FlatPairTable {
    pub fn with_capacity_pow2(pow2_cap: usize) -> Self {
        let cap = pow2_cap.next_power_of_two().max(256);
        Self {
            epoch: 1,
            mask: cap - 1,
            epochs: vec![0; cap],
            keys: vec![0; cap],
            scores: vec![0; cap],
            finishes: vec![0; cap],
            used_slots: Vec::with_capacity(cap / 2),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epochs.fill(0);
            self.epoch = 1;
        }
        self.used_slots.clear();
    }

    #[inline]
    fn grow(&mut self) {
        let new_cap = self.epochs.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_epochs = vec![0u32; new_cap];
        let mut new_keys = vec![0u64; new_cap];
        let mut new_scores = vec![0i64; new_cap];
        let mut new_finishes = vec![0i64; new_cap];
        let mut new_used = Vec::with_capacity(self.used_slots.len() * 2);
        let ep = self.epoch;
        for &old_idx in &self.used_slots {
            let k = self.keys[old_idx];
            let mut slot = (mix64(k) as usize) & new_mask;
            while new_epochs[slot] == ep {
                slot = (slot + 1) & new_mask;
            }
            new_epochs[slot] = ep;
            new_keys[slot] = k;
            new_scores[slot] = self.scores[old_idx];
            new_finishes[slot] = self.finishes[old_idx];
            new_used.push(slot);
        }
        self.mask = new_mask;
        self.epochs = new_epochs;
        self.keys = new_keys;
        self.scores = new_scores;
        self.finishes = new_finishes;
        self.used_slots = new_used;
    }

    #[inline]
    pub fn pack_key(a: usize, b: usize, sign: i8) -> u64 {
        ((a as u64) << 21) | ((b as u64) << 1) | (if sign < 0 { 1 } else { 0 })
    }

    #[inline]
    pub fn unpack_key(k: u64) -> (usize, usize, i8) {
        let sign = if (k & 1) != 0 { -1i8 } else { 1i8 };
        let b = ((k >> 1) & 0xF_FFFF) as usize;
        let a = (k >> 21) as usize;
        (a, b, sign)
    }

    #[inline]
    pub fn add(&mut self, a: usize, b: usize, sign: i8, score_delta: i64, finish_delta: i64) {
        if self.used_slots.len() * 2 >= self.epochs.len() {
            self.grow();
        }
        let k = Self::pack_key(a, b, sign);
        let mut slot = (mix64(k) as usize) & self.mask;
        let ep = self.epoch;
        loop {
            if self.epochs[slot] != ep {
                self.epochs[slot] = ep;
                self.keys[slot] = k;
                self.scores[slot] = score_delta;
                self.finishes[slot] = finish_delta;
                self.used_slots.push(slot);
                return;
            }
            if self.keys[slot] == k {
                self.scores[slot] += score_delta;
                self.finishes[slot] += finish_delta;
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline]
    pub fn max_score(&self) -> i64 {
        let mut m = 0i64;
        for &slot in &self.used_slots {
            let s = self.scores[slot];
            if s > m {
                m = s;
            }
        }
        m
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (usize, usize, i8, i64, i64)> + '_ {
        self.used_slots.iter().map(|&slot| {
            let (a, b, sign) = Self::unpack_key(self.keys[slot]);
            (a, b, sign, self.scores[slot], self.finishes[slot])
        })
    }
}

/// O(1)-clear epoch-stamped flat open-addressing hash map for fixed-size vector keys `K -> V`.
pub struct EpochMap<K: Copy + Eq, V: Copy> {
    epoch: u32,
    mask: usize,
    epochs: Vec<u32>,
    hashes: Vec<u64>,
    keys: Vec<K>,
    vals: Vec<V>,
    len: usize,
}

impl<K: Copy + Eq + Default, V: Copy + Default> EpochMap<K, V> {
    pub fn with_capacity_pow2(pow2_cap: usize) -> Self {
        let cap = pow2_cap.next_power_of_two().max(64);
        Self {
            epoch: 1,
            mask: cap - 1,
            epochs: vec![0; cap],
            hashes: vec![0; cap],
            keys: vec![K::default(); cap],
            vals: vec![V::default(); cap],
            len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epochs.fill(0);
            self.epoch = 1;
        }
        self.len = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn grow(&mut self) {
        let new_cap = self.epochs.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_epochs = vec![0u32; new_cap];
        let mut new_hashes = vec![0u64; new_cap];
        let mut new_keys = vec![K::default(); new_cap];
        let mut new_vals = vec![V::default(); new_cap];
        let ep = self.epoch;
        for i in 0..self.epochs.len() {
            if self.epochs[i] == ep {
                let h = self.hashes[i];
                let mut slot = (h as usize) & new_mask;
                while new_epochs[slot] == ep {
                    slot = (slot + 1) & new_mask;
                }
                new_epochs[slot] = ep;
                new_hashes[slot] = h;
                new_keys[slot] = self.keys[i];
                new_vals[slot] = self.vals[i];
            }
        }
        self.mask = new_mask;
        self.epochs = new_epochs;
        self.hashes = new_hashes;
        self.keys = new_keys;
        self.vals = new_vals;
    }

    #[inline]
    pub fn get(&self, key: &K, h: u64) -> Option<V> {
        let ep = self.epoch;
        let mut slot = (h as usize) & self.mask;
        loop {
            if self.epochs[slot] != ep {
                return None;
            }
            if self.hashes[slot] == h && &self.keys[slot] == key {
                return Some(self.vals[slot]);
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline]
    pub fn contains_key(&self, key: &K, h: u64) -> bool {
        self.get(key, h).is_some()
    }

    #[inline]
    pub fn insert(&mut self, key: K, h: u64, val: V) -> Option<V> {
        if self.len * 2 >= self.epochs.len() {
            self.grow();
        }
        let ep = self.epoch;
        let mut slot = (h as usize) & self.mask;
        loop {
            if self.epochs[slot] != ep {
                self.epochs[slot] = ep;
                self.hashes[slot] = h;
                self.keys[slot] = key;
                self.vals[slot] = val;
                self.len += 1;
                return None;
            }
            if self.hashes[slot] == h && self.keys[slot] == key {
                let prev = self.vals[slot];
                self.vals[slot] = val;
                return Some(prev);
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline]
    pub fn get_mut_or_insert(&mut self, key: K, h: u64, default: V) -> &mut V {
        if self.len * 2 >= self.epochs.len() {
            self.grow();
        }
        let ep = self.epoch;
        let mut slot = (h as usize) & self.mask;
        loop {
            if self.epochs[slot] != ep {
                self.epochs[slot] = ep;
                self.hashes[slot] = h;
                self.keys[slot] = key;
                self.vals[slot] = default;
                self.len += 1;
                return &mut self.vals[slot];
            }
            if self.hashes[slot] == h && self.keys[slot] == key {
                return &mut self.vals[slot];
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline]
    pub fn insert_if_absent(&mut self, key: K, h: u64, val: V) -> bool {
        if self.len * 2 >= self.epochs.len() {
            self.grow();
        }
        let ep = self.epoch;
        let mut slot = (h as usize) & self.mask;
        loop {
            if self.epochs[slot] != ep {
                self.epochs[slot] = ep;
                self.hashes[slot] = h;
                self.keys[slot] = key;
                self.vals[slot] = val;
                self.len += 1;
                return true;
            }
            if self.hashes[slot] == h && self.keys[slot] == key {
                return false;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline]
    pub fn remove(&mut self, key: &K, h: u64) -> Option<V> {
        let ep = self.epoch;
        let mut slot = (h as usize) & self.mask;
        loop {
            if self.epochs[slot] != ep {
                return None;
            }
            if self.hashes[slot] == h && &self.keys[slot] == key {
                let removed = self.vals[slot];
                // Backward-shift deletion preserves open-addressing invariants.
                let mut empty = slot;
                let mut cur = (slot + 1) & self.mask;
                while self.epochs[cur] == ep {
                    let ideal = (self.hashes[cur] as usize) & self.mask;
                    let dist_cur = cur.wrapping_sub(ideal) & self.mask;
                    let dist_empty = empty.wrapping_sub(ideal) & self.mask;
                    if dist_empty < dist_cur {
                        self.hashes[empty] = self.hashes[cur];
                        self.keys[empty] = self.keys[cur];
                        self.vals[empty] = self.vals[cur];
                        empty = cur;
                    }
                    cur = (cur + 1) & self.mask;
                }
                self.epochs[empty] = 0;
                self.len -= 1;
                return Some(removed);
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> + '_ {
        let ep = self.epoch;
        (0..self.epochs.len()).filter_map(move |i| {
            if self.epochs[i] == ep {
                Some((&self.keys[i], &self.vals[i]))
            } else {
                None
            }
        })
    }
}
