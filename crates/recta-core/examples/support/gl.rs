use recta_core::{algebra::RingKind::F2, circuit::Circuit, sat_lns::circuit_to_f2_circuit};
pub type Frame = [u16; 4];
// BFS on unordered columns, carrying the dual columns in the same order.
// Adding column j to i adds dual column i to j.
pub fn frames() -> Vec<(Frame, Frame, usize)> {
    let mut queue = vec![([1u16, 2, 4, 8], [1u16, 2, 4, 8], 0)];
    let mut seen = std::collections::BTreeSet::new();
    let mut head = 0;
    seen.insert(queue[0].0);
    while head < queue.len() {
        let (a, b, d) = queue[head];
        head += 1;
        for i in 0..4 {
            for j in 0..4 {
                if i == j {
                    continue;
                }
                let mut x = a;
                let mut y = b;
                x[i] ^= x[j];
                y[j] ^= y[i];
                let mut k = [0, 1, 2, 3];
                k.sort_by_key(|&z| x[z]);
                x = k.map(|i| x[i]);
                y = k.map(|i| y[i]);
                if seen.insert(x) {
                    queue.push((x, y, d + 1));
                }
            }
        }
    }
    assert_eq!(queue.len(), 840);
    queue
}
pub fn leg(b: &recta_core::bundle::BundleVerifyReport, i: usize) -> (Vec<u16>, Vec<u16>) {
    let (t, s, _) = stages(b, i);
    (t, s)
}
pub fn stages(
    b: &recta_core::bundle::BundleVerifyReport,
    i: usize,
) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    assert_eq!(b.brent_ok, 4096);
    let mut xs = (0..16).map(|j| 1u16 << j).collect::<Vec<_>>();
    let mut signals = vec![];
    let mut boundary = vec![];
    for k in [i + 3, i] {
        let l = &b.legs[k];
        let c = Circuit::from_slp_text(
            &std::fs::read_to_string(&l.slp_path).unwrap(),
            l.cols,
            l.rows,
            F2,
        )
        .unwrap();
        let c = circuit_to_f2_circuit(&if i == 2 { c.transpose() } else { c }).unwrap();
        for (a, b) in c.gates {
            xs.push(xs[a] ^ xs[b]);
        }
        if i == k {
            signals = xs.clone();
        } else {
            boundary = xs.clone();
        }
        xs = c.outputs.iter().map(|x| xs[x.unwrap()]).collect();
    }
    if i == 2 && b.c_order == recta_core::format::COrder::RowMajor {
        for x in xs.iter_mut().chain(&mut signals).chain(&mut boundary) {
            *x = (0..16).fold(0, |v, k| v | ((*x >> k & 1) << (4 * (k % 4) + k / 4)));
        }
    }
    (xs, signals, boundary)
}
fn outer(a: u16, b: u16) -> u16 {
    (0..4).fold(0, |v, i| v | ((a >> i & 1) * b << (4 * i)))
}
// Pull the unit frame back to the original target space. Adjacent axes
// use primal and dual columns, respectively.
pub fn units(a: Frame, b: Frame) -> [u16; 16] {
    std::array::from_fn(|i| outer(a[i / 4], b[i % 4]))
}
