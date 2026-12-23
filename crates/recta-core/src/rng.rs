//! Fast, zero-dependency deterministic PRNG (`Xoshiro256++` seeded via `SplitMix64`).

#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    #[inline]
    pub fn from_seed(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Self { s: [next(), next(), next(), next()] }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1) with 53 bits of precision.
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn gen_bool(&mut self, p: f64) -> bool {
        p > 0.0 && (p >= 1.0 || self.next_f64() < p)
    }

    #[inline]
    pub fn gen_range_usize(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        if upper <= 1 {
            return 0;
        }
        // Lemire's fast unbiased bounded range generation.
        let mut x = self.next_u64();
        let mut m = (x as u128) * (upper as u128);
        let mut l = m as u64;
        if l < upper as u64 {
            let t = (upper as u64).wrapping_neg() % (upper as u64);
            while l < t {
                x = self.next_u64();
                m = (x as u128) * (upper as u128);
                l = m as u64;
            }
        }
        (m >> 64) as usize
    }

    #[inline]
    pub fn gen_range_inclusive_usize(&mut self, lo: usize, hi: usize) -> usize {
        debug_assert!(lo <= hi);
        lo + self.gen_range_usize(hi - lo + 1)
    }

    #[inline]
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range_usize(i + 1);
            slice.swap(i, j);
        }
    }

    /// Derive an independent deterministic stream for worker thread `tid` and chunk/trial `idx`.
    #[inline]
    pub fn stream(seed: u64, tid: u64, idx: u64) -> Self {
        let mixed = seed
            ^ idx.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ tid.wrapping_mul(0xD1B5_4A32_D192_ED03);
        Self::from_seed(mixed)
    }
}
