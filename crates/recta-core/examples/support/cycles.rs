//! Upper bound for an independent family of equations involving multiple
//! helpers. E edges, T triples. Each edge uv represents u+v in D.
//! If u,v share r neighbors, the r paths give r pair labels at u+v.
//! Differences from the first path are r-1 independent four-cycles even
//! modulo all one-helper relations (their edge supports are independent).
//! Thus r <= 1+M for the maximum individual projected gain M over ALL
//! values, including blocked siblings. If u+v belongs to D, r <= 1.
//! Adjacent pairs and pairs in a triple have no common neighbor.
//! Count ordered wedges and minimize their number by balancing degrees.
pub(super) fn capacity(h: usize, max_gain: usize) -> usize {
    let mut best = 0;
    for edges in (0..=h * h / 4).rev() {
        let q = 2 * edges / h;
        let wedges = h * q * q.saturating_sub(1) + 2 * q * (2 * edges % h);
        let free = h * (h - 1) - 2 * edges;
        let need = wedges.div_ceil(1 + max_gain);
        if need > free {
            continue;
        }
        let triples = (free - need) / 6;
        best = best.max(edges + triples);
    }
    best.min(h * h / 4)
}
