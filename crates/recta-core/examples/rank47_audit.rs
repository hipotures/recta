//! Triangle signatures in each leg of a binary rank-47 bundle.
use recta_core::{
    algebra::RingKind::F2, bundle::verify_bundle, circuit::Circuit, sat_lns::circuit_to_f2_circuit,
};
use std::path::Path;
fn main() {
    for dir in std::env::args().skip(1) {
        let b = verify_bundle(Path::new(&dir), F2, Some((4, 4, 4))).unwrap();
        assert_eq!((b.brent_ok, b.rank), (4096, 47));
        println!("{dir} {}/{} {:?}", b.core_ops(), b.one_shot(), b.c_order);
        let mut legs = vec![];
        let mut triples = std::collections::BTreeMap::new();
        for i in 0..3 {
            let mut signals = vec![];
            let mut xs = (0..16).map(|j| 1u16 << j).collect::<Vec<_>>();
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
                if k == i {
                    signals = xs.clone();
                }
                xs = c.outputs.iter().map(|x| xs[x.unwrap()]).collect();
            }
            println!(
                "units={}",
                xs.iter().filter(|x| x.is_power_of_two()).count()
            );
            legs.push(xs.clone());
            let mut freq = vec![0usize; 65536];
            let mut rank = 0;
            let mut piv = [0u64; 47];
            let mut tri = 0;
            for (a, &x) in xs.iter().enumerate() {
                assert!(x != 0 && !xs[..a].contains(&x));
                for (b, &y) in xs[..a].iter().enumerate() {
                    freq[(x ^ y) as usize] += 1;
                    if let Some(c) = xs[..b].iter().position(|&z| z == x ^ y) {
                        *triples.entry((a, b, c)).or_insert(0) += 1;
                        tri += 1;
                        let mut r = (1u64 << a) | (1 << b) | (1 << c);
                        while r != 0 {
                            let p = &mut piv[r.trailing_zeros() as usize];
                            if *p == 0 {
                                *p = r;
                                rank += 1;
                                break;
                            }
                            r ^= *p;
                        }
                    }
                }
            }
            let mut hist = std::collections::BTreeMap::new();
            for (x, &n) in freq.iter().enumerate() {
                if n >= 2 && !xs.contains(&(x as u16)) {
                    *hist.entry(n).or_insert(0) += 1;
                }
            }
            let helpers = signals
                .iter()
                .filter(|x| !xs.contains(x))
                .map(|&x| freq[x as usize])
                .collect::<Vec<_>>();
            println!(
                "leg={i} triangles={tri} rank={rank} dictionary={hist:?} helper multiplicities={helpers:?}"
            );
        }
        println!(
            "shared dependent triples={}",
            triples.values().filter(|&&n| n > 1).count()
        );
        check_orientations(legs, b.c_order == recta_core::format::COrder::RowMajor);
    }
}

// In trace coordinates a cycle rotates factors and reversal transposes
// them all. Check the six orientations before quotienting by this action.
fn check_orientations(mut legs: Vec<Vec<u16>>, row_major: bool) {
    fn transpose(x: u16) -> u16 {
        (0..16).fold(0, |v, i| v | (((x >> i) & 1) << (4 * (i % 4) + i / 4)))
    }
    if row_major {
        for v in &mut legs[2] {
            *v = transpose(*v);
        }
    }
    for _ in 0..2 {
        for _ in 0..3 {
            for i in 0..16 {
                for j in 0..16 {
                    let got = (0..47)
                        .filter(|&k| legs[0][k] >> i & 1 != 0 && legs[1][k] >> j & 1 != 0)
                        .fold(0, |v, k| v ^ legs[2][k]);
                    let want = if i % 4 == j / 4 {
                        1 << (4 * (j % 4) + i / 4)
                    } else {
                        0
                    };
                    assert_eq!(got, want);
                }
            }
            legs.rotate_left(1);
        }
        legs.reverse();
        for x in legs.iter_mut().flatten() {
            *x = transpose(*x);
        }
    }
}
