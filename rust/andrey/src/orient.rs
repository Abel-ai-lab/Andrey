//! Meek's rules R1-R3 in rounds (andrey.core.orient.meek without rule4, column order, or trace).
//!
//! A round reads the marks as they stand, collects every orientation R1-R3 imply (a set of
//! (tail, head) pairs; skipping a triple in `ambiguous`), drops each one also implied the other
//! way, drops each one whose two ends share a strong component of the directed graph with the
//! orientations added, and applies the rest. Rounds repeat until one orients nothing. Integer
//! graph work only, so the result equals the package's exactly.

const NUL: i8 = 0;
const TAIL: i8 = 1;
const ARROW: i8 = 2;

struct Csr {
    off: Vec<usize>,
    to: Vec<usize>,
}

impl Csr {
    #[inline]
    fn row(&self, v: usize) -> &[usize] {
        &self.to[self.off[v]..self.off[v + 1]]
    }
}

/// Whether the triple a - b - c is ambiguous: keys (min(a, c) * d + b) * d + max(a, c), sorted.
#[inline]
fn ambiguous(amb: &[i64], d: usize, a: usize, b: usize, c: usize) -> bool {
    if amb.is_empty() {
        return false;
    }
    let (lo, hi) = if a < c { (a, c) } else { (c, a) };
    amb.binary_search(&(((lo * d + b) * d + hi) as i64)).is_ok()
}

/// Strong components of the graph `g` (iterative Tarjan); returns each node's component id.
fn strong_components(g: &Csr, d: usize) -> Vec<usize> {
    const UNSEEN: usize = usize::MAX;
    let mut index = vec![UNSEEN; d];
    let mut low = vec![0usize; d];
    let mut on = vec![false; d];
    let mut comp = vec![UNSEEN; d];
    let mut stack: Vec<usize> = Vec::new();
    let mut call: Vec<(usize, usize)> = Vec::new(); // (node, next edge position)
    let mut next = 0usize;
    let mut ncomp = 0usize;
    for root in 0..d {
        if index[root] != UNSEEN {
            continue;
        }
        index[root] = next;
        low[root] = next;
        next += 1;
        stack.push(root);
        on[root] = true;
        call.push((root, g.off[root]));
        while let Some(top) = call.last_mut() {
            let v = top.0;
            if top.1 < g.off[v + 1] {
                let u = g.to[top.1];
                top.1 += 1;
                if index[u] == UNSEEN {
                    index[u] = next;
                    low[u] = next;
                    next += 1;
                    stack.push(u);
                    on[u] = true;
                    call.push((u, g.off[u]));
                } else if on[u] && index[u] < low[v] {
                    low[v] = index[u];
                }
                continue;
            }
            call.pop();
            if let Some(&(parent, _)) = call.last() {
                if low[v] < low[parent] {
                    low[parent] = low[v];
                }
            }
            if low[v] == index[v] {
                loop {
                    let u = stack.pop().expect("stack");
                    on[u] = false;
                    comp[u] = ncomp;
                    if u == v {
                        break;
                    }
                }
                ncomp += 1;
            }
        }
    }
    comp
}

/// Meek's rules on `adj` (d x d marks, row-major) in place; returns the number of rounds that
/// oriented an edge.
pub fn meek(adj: &mut [i8], d: usize, amb: &[i64]) -> usize {
    let mut implied_mark = vec![0u8; d * d];
    let mut implied: Vec<(usize, usize)> = Vec::new();
    let mut rounds = 0usize;
    loop {
        // Undirected neighbors and children of every node, ascending.
        let mut und = Csr { off: vec![0; d + 1], to: Vec::new() };
        let mut ch = Csr { off: vec![0; d + 1], to: Vec::new() };
        for i in 0..d {
            for j in 0..d {
                let (ij, ji) = (adj[i * d + j], adj[j * d + i]);
                if ij == TAIL && ji == TAIL {
                    und.to.push(j);
                } else if ij == TAIL && ji == ARROW {
                    ch.to.push(j);
                }
            }
            und.off[i + 1] = und.to.len();
            ch.off[i + 1] = ch.to.len();
        }
        let directed = |a: usize, b: usize| adj[a * d + b] == TAIL && adj[b * d + a] == ARROW;
        let adjacent = |a: usize, b: usize| adj[a * d + b] != NUL;
        implied.clear();
        // R1: i -> j -- k with i, k non-adjacent  =>  j -> k
        for i in 0..d {
            for &j in ch.row(i) {
                for &k in und.row(j) {
                    if k != i && !adjacent(i, k) && !ambiguous(amb, d, i, j, k)
                        && implied_mark[j * d + k] == 0 {
                        implied_mark[j * d + k] = 1;
                        implied.push((j, k));
                    }
                }
            }
        }
        // R2: i -> l -> k with i -- k  =>  i -> k
        for i in 0..d {
            for &k in und.row(i) {
                if implied_mark[i * d + k] == 0 && ch.row(i).iter().any(|&l| directed(l, k)) {
                    implied_mark[i * d + k] = 1;
                    implied.push((i, k));
                }
            }
        }
        // R3: i -- j, i -- k, j -> t, k -> t, i -- t, j and k non-adjacent  =>  i -> t
        let mut cand: Vec<usize> = Vec::new();
        for i in 0..d {
            for &t in und.row(i) {
                if implied_mark[i * d + t] != 0 {
                    continue;
                }
                cand.clear();
                cand.extend(und.row(i).iter().copied().filter(|&j| directed(j, t)));
                let mut found = false;
                'pairs: for a in 0..cand.len() {
                    for b in a + 1..cand.len() {
                        if !adjacent(cand[a], cand[b]) && !ambiguous(amb, d, cand[a], i, cand[b]) {
                            found = true;
                            break 'pairs;
                        }
                    }
                }
                if found {
                    implied_mark[i * d + t] = 1;
                    implied.push((i, t));
                }
            }
        }
        // Drop the orientations implied both ways.
        let mut accepted: Vec<(usize, usize)> = implied
            .iter()
            .copied()
            .filter(|&(a, b)| implied_mark[b * d + a] == 0)
            .collect();
        for &(a, b) in &implied {
            implied_mark[a * d + b] = 0;
        }
        if !accepted.is_empty() {
            // An orientation lies on a directed cycle iff its two ends share a strong component.
            let mut g = Csr { off: vec![0; d + 1], to: Vec::new() };
            g.to.reserve(ch.to.len() + accepted.len());
            let mut by_tail: Vec<Vec<usize>> = vec![Vec::new(); d];
            for &(a, b) in &accepted {
                by_tail[a].push(b);
            }
            for v in 0..d {
                g.to.extend_from_slice(ch.row(v));
                g.to.extend_from_slice(&by_tail[v]);
                g.off[v + 1] = g.to.len();
            }
            let comp = strong_components(&g, d);
            accepted.retain(|&(a, b)| comp[a] != comp[b]);
        }
        if accepted.is_empty() {
            return rounds;
        }
        for &(a, b) in &accepted {
            adj[a * d + b] = TAIL;
            adj[b * d + a] = ARROW;
        }
        rounds += 1;
    }
}
