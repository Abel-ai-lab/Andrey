//! PC's Fisher-z skeleton passes and collider-vote counts.
//!
//! Every query of a pass is enumerated in the package's order. Its partial correlation r is
//! computed with the package's own expression order for |S| <= 2 (Rust never contracts a multiply
//! and an add into an FMA, and nothing here uses `mul_add`), so those r carry the package's bits;
//! for |S| >= 3 a plain Cholesky factor gives an approximate r, used only to decide queries far
//! from the threshold. A query is decided here only when |r| is outside the band [lo, hi] around
//! the threshold; every other query is returned as a row for the caller, which evaluates it with
//! the package's own functions.
//!
//! Row flags: 0 dependent (dump mode only), 1 r exact (the caller needs the p-value of r), 2 needs
//! the package's whole query, 3 separating (vote, dump mode only), 4 separating (size-1 pass, dump
//! mode: a member whose p-value cannot be the pair's largest), 5 separating (size-1 pass: a member
//! whose p-value may be the pair's largest).

use std::sync::atomic::{AtomicUsize, Ordering};

pub const KMAX: usize = 64;
/// Window above a pair's smallest |r| (relative, plus 1e-9) inside which a separating row's
/// p-value is computed.
const WINDOW: f64 = 1e-6;

#[derive(Clone, Copy, Debug)]
pub struct Consts {
    pub limit: f64,
    pub floor: f64,
    pub reach: f64,
    pub variance: f64,
    pub delta: f64,
    pub pivot_min: f64,
}

#[derive(Default)]
pub struct Out {
    pub pair: Vec<i64>,
    pub size: Vec<i32>,
    pub r: Vec<f64>,
    pub flag: Vec<i8>,
    pub mem: Vec<i64>,
    pub queries: i64,
}

impl Out {
    #[inline]
    fn push(&mut self, pair: i64, members: &[i64], r: f64, flag: i8) {
        self.pair.push(pair);
        self.size.push(members.len() as i32);
        self.r.push(r);
        self.flag.push(flag);
        self.mem.extend_from_slice(members);
    }

    /// A member row only: pair and member.
    #[inline]
    fn mem_push(&mut self, pair: i64, z: i64) {
        self.pair.push(pair);
        self.mem.push(z);
    }

    /// Concatenate the chunks' rows in chunk order.
    pub fn join(parts: Vec<Out>) -> Out {
        let mut o = Out::default();
        let n: usize = parts.iter().map(|p| p.pair.len()).sum();
        let nm: usize = parts.iter().map(|p| p.mem.len()).sum();
        o.pair.reserve_exact(n);
        o.size.reserve_exact(n);
        o.r.reserve_exact(n);
        o.flag.reserve_exact(n);
        o.mem.reserve_exact(nm);
        for p in parts {
            o.pair.extend_from_slice(&p.pair);
            o.size.extend_from_slice(&p.size);
            o.r.extend_from_slice(&p.r);
            o.flag.extend_from_slice(&p.flag);
            o.mem.extend_from_slice(&p.mem);
            o.queries += p.queries;
        }
        o
    }
}

/// Run `work(chunk, scratch)` for chunks 0..nch on `threads` threads, each taking the next chunk
/// when free, and return the results in chunk order.
pub fn par_chunks<T: Send, S>(
    nch: usize,
    threads: usize,
    init: impl Fn() -> S + Sync,
    work: impl Fn(usize, &mut S) -> T + Sync,
) -> Vec<T> {
    if threads <= 1 {
        let mut s = init();
        return (0..nch).map(|c| work(c, &mut s)).collect();
    }
    let next = AtomicUsize::new(0);
    let (next, init, work) = (&next, &init, &work);
    let got: Vec<Vec<(usize, T)>> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                sc.spawn(move || {
                    let mut s = init();
                    let mut mine = Vec::new();
                    loop {
                        let c = next.fetch_add(1, Ordering::Relaxed);
                        if c >= nch {
                            break;
                        }
                        mine.push((c, work(c, &mut s)));
                    }
                    mine
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("worker panicked")).collect()
    });
    let mut slots: Vec<Option<T>> = (0..nch).map(|_| None).collect();
    for part in got {
        for (c, t) in part {
            slots[c] = Some(t);
        }
    }
    slots.into_iter().map(|t| t.expect("chunk missing")).collect()
}

fn chunks(npairs: usize, threads: usize) -> usize {
    if npairs < 1 {
        1
    } else if npairs < 64 * threads {
        npairs
    } else {
        64 * threads
    }
}

// ---- partial correlations ----------------------------------------------------------------------

#[inline(always)]
fn first_order(corr: &[f64], d: usize, x: usize, y: usize, z: usize) -> f64 {
    // (corr[lo, hi] - rxz * ryz) / np.sqrt((1.0 - rxz * rxz) * (1.0 - ryz * ryz))
    let rxz = corr[x * d + z];
    let ryz = corr[y * d + z];
    (corr[x * d + y] - rxz * ryz) / ((1.0 - rxz * rxz) * (1.0 - ryz * ryz)).sqrt()
}

/// andrey.core.ci._second_order_float with its bits: Some(r) when settled.
#[inline]
fn second_order(c: &Consts, corr: &[f64], d: usize, x: usize, y: usize, s1: usize, s2: usize)
    -> Option<f64> {
    let r12 = corr[s1 * d + s2];
    let d1 = 1.0 - r12 * r12;
    if !(d1 > c.floor) {
        return None;
    }
    let rx1 = corr[x * d + s1];
    let ry1 = corr[y * d + s1];
    let ax = 1.0 - rx1 * rx1;
    let ay = 1.0 - ry1 * ry1;
    if !(ax > 0.0 && ay > 0.0) {
        return None;
    }
    let g = 2.0 / d1;
    if !(g + (1.0 + 2.0 * g) * (ax + ay) / (ax * ay) < c.reach) {
        return None;
    }
    let rxy1 = (corr[x * d + y] - rx1 * ry1) / (ax * ay).sqrt();
    let rx21 = (corr[x * d + s2] - rx1 * r12) / (ax * d1).sqrt();
    let ry21 = (corr[y * d + s2] - ry1 * r12) / (ay * d1).sqrt();
    let bx = 1.0 - rx21 * rx21;
    let by = 1.0 - ry21 * ry21;
    let pxx = ax * bx;
    let pyy = ay * by;
    if !(pxx > c.variance && pyy > c.variance) {
        return None;
    }
    let r = (rxy1 - rx21 * ry21) / (bx * by).sqrt();
    let smallest = pxx * pyy * (1.0 - r * r) / (pxx + pyy);
    if !(smallest > 0.0) {
        return None;
    }
    if !(g + (1.0 + 2.0 * g) / smallest < c.limit) {
        return None;
    }
    Some(r)
}

/// Lower Cholesky factor of the k x k lower triangle in `a` (row-major) less shift * I, in place.
#[inline]
fn chol(a: &mut [f64], k: usize, shift: f64, pivot_min: f64) -> bool {
    for j in 0..k {
        let mut s = a[j * k + j] - shift;
        for t in 0..j {
            s -= a[j * k + t] * a[j * k + t];
        }
        if !(s > pivot_min) {
            return false;
        }
        let l = s.sqrt();
        a[j * k + j] = l;
        for i in j + 1..k {
            let mut v = a[i * k + j];
            for t in 0..j {
                v -= a[i * k + t] * a[j * k + t];
            }
            a[i * k + j] = v / l;
        }
    }
    true
}

/// An approximate r of x, y given S (|S| >= 3) from the factor of [*S, x, y], when the factor of
/// the block less DELTA * I exists; None otherwise, and the caller asks the package.
fn fast_r(c: &Consts, corr: &[f64], d: usize, s: &[i64], x: usize, y: usize, a: &mut [f64],
          b: &mut [f64]) -> Option<f64> {
    let k = s.len() + 2;
    if k > KMAX {
        return None;
    }
    let mut o = [0usize; KMAX];
    for (i, &v) in s.iter().enumerate() {
        o[i] = v as usize;
    }
    o[k - 2] = x;
    o[k - 1] = y;
    for i in 0..k {
        for j in 0..=i {
            let v = corr[o[i] * d + o[j]];
            a[i * k + j] = v;
            b[i * k + j] = v;
        }
    }
    if !chol(b, k, c.delta, c.pivot_min) {
        return None;
    }
    if !chol(a, k, 0.0, c.pivot_min) {
        return None;
    }
    let l21 = a[(k - 1) * k + k - 2];
    let l22 = a[(k - 1) * k + k - 1];
    Some(l21 / (l21 * l21 + l22 * l22).sqrt())
}

/// r of the canonical query (x < y, S sorted) and whether it is exact (1), approximate (3), or
/// not available (2).
#[inline]
fn query_r(c: &Consts, corr: &[f64], d: usize, x: usize, y: usize, s: &[i64], a: &mut [f64],
           b: &mut [f64]) -> (i8, f64) {
    match s.len() {
        0 => (1, corr[x * d + y]),
        1 => (1, first_order(corr, d, x, y, s[0] as usize)),
        2 => match second_order(c, corr, d, x, y, s[0] as usize, s[1] as usize) {
            Some(r) => (1, r),
            None => (2, f64::NAN),
        },
        _ => match fast_r(c, corr, d, s, x, y, a, b) {
            Some(r) => (3, r),
            None => (2, f64::NAN),
        },
    }
}

/// Next combination of positions idx[0..s] out of m, in itertools.combinations order.
#[inline]
fn next_comb(idx: &mut [usize], s: usize, m: usize) -> bool {
    let mut i = s as isize - 1;
    while i >= 0 && idx[i as usize] == m - s + i as usize {
        i -= 1;
    }
    if i < 0 {
        return false;
    }
    let i = i as usize;
    idx[i] += 1;
    for j in i + 1..s {
        idx[j] = idx[j - 1] + 1;
    }
    true
}

// ---- size-0 pass -------------------------------------------------------------------------------

/// Every pair i < j in row-major order; a row (pair = i * d + j) for each |r| not above hi.
pub fn marginal_pass(corr: &[f64], d: usize, hi: f64, dump: bool) -> Out {
    let mut o = Out::default();
    for i in 0..d {
        for j in i + 1..d {
            let r = corr[i * d + j];
            let dep = r.abs() > hi;
            if !dep || dump {
                o.push((i * d + j) as i64, &[], r, if dep { 0 } else { 1 });
            }
        }
    }
    o.queries = (d * d.saturating_sub(1) / 2) as i64;
    o
}

/// Every pair i < j: sep[i * d + j] = 1 when |r| is below lo, and a row for each |r| in the band
/// (or NaN), which the caller decides.
pub fn marginal_split(corr: &[f64], d: usize, lo: f64, hi: f64, sep: &mut [u8]) -> Out {
    let mut o = Out::default();
    for i in 0..d {
        for j in i + 1..d {
            let r = corr[i * d + j];
            let ar = r.abs();
            if ar < lo {
                sep[i * d + j] = 1;
            } else if !(ar > hi) {
                o.push((i * d + j) as i64, &[], r, 1);
            }
        }
    }
    o.queries = (d * d.saturating_sub(1) / 2) as i64;
    o
}

// ---- size >= 1 skeleton pass -------------------------------------------------------------------

pub struct Graph<'a> {
    pub flat: &'a [i64],
    pub off: &'a [i64],
    pub len: &'a [i64],
}

impl Graph<'_> {
    #[inline]
    fn nb(&self, v: usize) -> &[i64] {
        let a = self.off[v] as usize;
        &self.flat[a..a + self.len[v] as usize]
    }
}

struct SkelScratch {
    mark: Vec<u8>,
    cx: Vec<i64>,
    cy: Vec<i64>,
    zb: Vec<i64>,
    rb: Vec<f64>,
    kb: Vec<i8>,
    ga: Vec<f64>,
    gb: Vec<f64>,
    gk: Vec<u8>,
    fa: Vec<f64>,
    fb: Vec<f64>,
}

impl SkelScratch {
    fn new(d: usize, maxlen: usize) -> Self {
        let w = 2 * maxlen + 2;
        SkelScratch {
            mark: vec![0; d],
            cx: vec![0; w],
            cy: vec![0; maxlen + 1],
            zb: vec![0; w],
            rb: vec![0.0; w],
            kb: vec![0; w],
            ga: vec![0.0; w],
            gb: vec![0.0; w],
            gk: vec![0; w],
            fa: vec![0.0; KMAX * KMAX],
            fb: vec![0.0; KMAX * KMAX],
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn skel_pair(c: &Consts, corr: &[f64], d: usize, p: i64, x: usize, y: usize, g: &Graph, s: usize,
             lo: f64, hi: f64, dump: bool, w: &mut SkelScratch, o: &mut Out, mo: &mut Out) {
    let nx = g.nb(x);
    let ny = g.nb(y);
    if s == 1 {
        let mut nb = 0usize;
        let mut minabs = f64::INFINITY;
        let hi2 = hi * hi * (1.0 + 1e-12);
        let rx = &corr[x * d..x * d + d];
        let ry = &corr[y * d..y * d + d];
        let rxy = rx[y];
        if dump {
            let (mut i, mut j) = (0usize, 0usize);
            while i < nx.len() || j < ny.len() {
                let z;
                if j >= ny.len() || (i < nx.len() && nx[i] < ny[j]) {
                    z = nx[i];
                    i += 1;
                } else if i >= nx.len() || ny[j] < nx[i] {
                    z = ny[j];
                    j += 1;
                } else {
                    z = nx[i];
                    i += 1;
                    j += 1;
                }
                let zu = z as usize;
                if zu == x || zu == y {
                    continue;
                }
                o.queries += 1;
                let r = first_order(corr, d, x, y, zu);
                let ar = r.abs();
                let k: i8 = if ar > hi { 0 } else if ar < lo { 1 } else { 2 };
                if k == 1 && ar < minabs {
                    minabs = ar;
                }
                w.zb[nb] = z;
                w.rb[nb] = r;
                w.kb[nb] = k;
                nb += 1;
            }
        } else {
            // Gather the candidates and their two correlations, screen them in a loop the
            // compiler vectorizes, then take the few that pass one at a time.
            let mut m = 0usize;
            for &z in nx {
                w.mark[z as usize] = 1;
                if z as usize != y {
                    w.cx[m] = z;
                    m += 1;
                }
            }
            for &z in ny {
                if z as usize != x && w.mark[z as usize] == 0 {
                    w.cx[m] = z;
                    m += 1;
                }
            }
            for &z in nx {
                w.mark[z as usize] = 0;
            }
            o.queries += m as i64;
            for t in 0..m {
                let z = w.cx[t] as usize;
                w.ga[t] = rx[z];
                w.gb[t] = ry[z];
            }
            {
                let (ga, gb, gk) = (&w.ga[..m], &w.gb[..m], &mut w.gk[..m]);
                for t in 0..m {
                    let den = (1.0 - ga[t] * ga[t]) * (1.0 - gb[t] * gb[t]);
                    let num = rxy - ga[t] * gb[t];
                    gk[t] = ((den > 0.0) & (num * num > hi2 * den)) as u8;
                }
            }
            for t in 0..m {
                if w.gk[t] != 0 {
                    continue;
                }
                let z = w.cx[t];
                let r = first_order(corr, d, x, y, z as usize);
                let ar = r.abs();
                let k: i8 = if ar > hi { 0 } else if ar < lo { 1 } else { 2 };
                if k == 1 && ar < minabs {
                    minabs = ar;
                }
                if k != 0 {
                    w.zb[nb] = z;
                    w.rb[nb] = r;
                    w.kb[nb] = k;
                    nb += 1;
                }
            }
            for t in 1..nb {
                // insertion sort by candidate
                let (zt, rt, kt) = (w.zb[t], w.rb[t], w.kb[t]);
                let mut u = t;
                while u > 0 && w.zb[u - 1] > zt {
                    w.zb[u] = w.zb[u - 1];
                    w.rb[u] = w.rb[u - 1];
                    w.kb[u] = w.kb[u - 1];
                    u -= 1;
                }
                w.zb[u] = zt;
                w.rb[u] = rt;
                w.kb[u] = kt;
            }
        }
        let top = minabs * (1.0 + WINDOW) + 1e-9;
        if dump {
            for t in 0..nb {
                let flag = if w.kb[t] == 0 {
                    0
                } else if w.kb[t] == 2 || w.rb[t].abs() <= top {
                    1
                } else {
                    4
                };
                o.push(p, &w.zb[t..t + 1], w.rb[t], flag);
            }
            return;
        }
        for t in 0..nb {
            if w.kb[t] == 1 {
                mo.mem_push(p, w.zb[t]);
                if w.rb[t].abs() <= top {
                    o.push(p, &w.zb[t..t + 1], w.rb[t], 5);
                }
            } else {
                o.push(p, &w.zb[t..t + 1], w.rb[t], 1);
            }
        }
        return;
    }
    let mut mx = 0usize;
    let mut my = 0usize;
    for &v in nx {
        if v as usize != y {
            w.cx[mx] = v;
            mx += 1;
        }
    }
    for &v in ny {
        if v as usize != x {
            w.cy[my] = v;
            my += 1;
        }
    }
    let xside = mx >= s;
    if s > KMAX - 2 {
        return;
    }
    let mut idx = [0usize; KMAX];
    let mut set = [0i64; KMAX];
    for side in 0..2 {
        let m = if side == 1 { my } else { mx };
        if m < s {
            continue;
        }
        let skip = side == 1 && xside;
        if skip {
            for i in 0..mx {
                w.mark[w.cx[i] as usize] = 1;
            }
        }
        for (i, v) in idx.iter_mut().enumerate().take(s) {
            *v = i;
        }
        loop {
            'query: {
                let cands = if side == 1 { &w.cy } else { &w.cx };
                let mut inside = skip;
                for i in 0..s {
                    set[i] = cands[idx[i]];
                    if inside && w.mark[set[i] as usize] == 0 {
                        inside = false;
                    }
                }
                if inside {
                    break 'query;
                }
                o.queries += 1;
                let (kind, r) = query_r(c, corr, d, x, y, &set[..s], &mut w.fa, &mut w.fb);
                if kind == 2 {
                    o.push(p, &set[..s], f64::NAN, 2);
                    break 'query;
                }
                if r.abs() > hi {
                    if dump {
                        o.push(p, &set[..s], r, 0);
                    }
                    break 'query;
                }
                o.push(p, &set[..s], r, if kind == 1 { 1 } else { 2 });
            }
            if !next_comb(&mut idx, s, m) {
                break;
            }
        }
        if skip {
            for i in 0..mx {
                w.mark[w.cx[i] as usize] = 0;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn skeleton_pass(c: &Consts, corr: &[f64], d: usize, px: &[i64], py: &[i64], g: &Graph,
                     s: usize, lo: f64, hi: f64, dump: bool, threads: usize) -> (Out, Out) {
    let npairs = px.len();
    let nch = chunks(npairs, threads);
    let maxlen = g.len.iter().copied().max().unwrap_or(0).max(0) as usize;
    let parts = par_chunks(
        nch,
        threads,
        || SkelScratch::new(d, maxlen),
        |ch, w| {
            let a = npairs * ch / nch;
            let b = npairs * (ch + 1) / nch;
            let mut o = Out::default();
            let mut mo = Out::default();
            for p in a..b {
                skel_pair(c, corr, d, p as i64, px[p] as usize, py[p] as usize, g, s, lo, hi,
                          dump, w, &mut o, &mut mo);
            }
            (o, mo)
        },
    );
    let (os, mos): (Vec<Out>, Vec<Out>) = parts.into_iter().unzip();
    (Out::join(os), Out::join(mos))
}

/// The tests a size-s pass runs (andrey.constraint._skeleton.pair_queries summed).
fn comb_d(n: i64, k: usize) -> f64 {
    if n < k as i64 {
        return 0.0;
    }
    let mut r = 1.0f64;
    for i in 0..k {
        r = r * (n - i as i64) as f64 / (i + 1) as f64;
    }
    r
}

pub fn pass_queries(d: usize, px: &[i64], py: &[i64], g: &Graph, s: usize) -> f64 {
    let mut total = 0.0;
    let mut mark = vec![0u8; d];
    for p in 0..px.len() {
        let (x, y) = (px[p] as usize, py[p] as usize);
        let mut shared = 0i64;
        for &v in g.nb(x) {
            mark[v as usize] = 1;
        }
        for &v in g.nb(y) {
            shared += mark[v as usize] as i64;
        }
        for &v in g.nb(x) {
            mark[v as usize] = 0;
        }
        total += comb_d(g.len[x] - 1, s) + comb_d(g.len[y] - 1, s) - comb_d(shared, s);
    }
    total
}

// ---- collider vote -----------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct Tally(pub *mut i64);
unsafe impl Send for Tally {}
unsafe impl Sync for Tally {}

impl Tally {
    /// Add one at `i`. Each index is written by the one chunk that owns its pair.
    #[inline]
    fn bump(&self, i: usize) {
        unsafe { *self.0.add(i) += 1 }
    }
}

pub struct Triples<'a> {
    pub moff: &'a [i64],
    pub mids: &'a [i64],
    pub mtrip: &'a [i64],
}

struct VoteScratch {
    mark: Vec<u8>,
    g: Vec<f64>,
    w0: Vec<f64>,
    w1: Vec<f64>,
}

/// The depth-first walk over one side's subsets; for |S| >= 3 the factor of [*S, a, c] (and of it
/// less DELTA * I) grows by one row per member.
struct Walk<'a> {
    c: &'a Consts,
    corr: &'a [f64],
    d: usize,
    p: usize,
    a: usize,
    cc: usize,
    nb: &'a [i64],
    m: usize,
    reach: usize,
    dump: bool,
    lo: &'a [f64],
    hi: &'a [f64],
    t: &'a Triples<'a>,
    sep: Tally,
    hold: Tally,
    mark: &'a [u8],
    o: &'a mut Out,
    g: &'a [f64],
    w0: &'a mut [f64],
    w1: &'a mut [f64],
    s0: [[f64; KMAX]; 3],
    s1: [[f64; KMAX]; 3],
    idx: [usize; KMAX],
}

impl Walk<'_> {
    fn query(&mut self, k: usize, bad: bool) {
        let mut set = [0i64; KMAX];
        for i in 0..k {
            set[i] = self.nb[self.idx[i]];
        }
        let set = &set[..k];
        self.o.queries += 1;
        let c = self.c;
        let (kind, r) = if k <= 2 {
            query_r(c, self.corr, self.d, self.a, self.cc, set, &mut [], &mut [])
        } else if bad {
            (2, f64::NAN)
        } else {
            let (a, cc, w) = (self.m, self.m + 1, self.m + 2);
            let g = self.g;
            let pa1 = g[a * w + a] - c.delta - self.s1[0][k];
            let mut out = (2, f64::NAN);
            if pa1 > c.pivot_min {
                let l1 = (g[cc * w + a] - self.s1[2][k]) / pa1.sqrt();
                let pc1 = g[cc * w + cc] - c.delta - self.s1[1][k] - l1 * l1;
                if pc1 > c.pivot_min {
                    let pa0 = g[a * w + a] - self.s0[0][k];
                    let l21 = (g[cc * w + a] - self.s0[2][k]) / pa0.sqrt();
                    let l22sq = g[cc * w + cc] - self.s0[1][k] - l21 * l21;
                    out = (3, l21 / (l21 * l21 + l22sq).sqrt());
                }
            }
            out
        };
        let p = self.p as i64;
        if kind == 2 {
            self.o.push(p, set, f64::NAN, 2);
            return;
        }
        let ar = r.abs();
        if ar > self.hi[k] {
            if self.dump {
                self.o.push(p, set, r, 0);
            }
            return;
        }
        if ar < self.lo[k] {
            self.sep.bump(self.p);
            let (t0, t1) = (self.t.moff[self.p] as usize, self.t.moff[self.p + 1] as usize);
            for &z in set {
                if self.mark[z as usize] != 0 {
                    for t in t0..t1 {
                        if self.t.mids[t] == z {
                            self.hold.bump(self.t.mtrip[t] as usize);
                            break;
                        }
                    }
                }
            }
            if self.dump {
                self.o.push(p, set, r, 3);
            }
            return;
        }
        self.o.push(p, set, r, if kind == 1 { 1 } else { 2 }); // in the band, or NaN
    }

    fn walk(&mut self, k: usize, start: usize, bad: bool) {
        self.query(k, bad);
        if k == self.reach {
            return;
        }
        let (m, w) = (self.m, self.m + 2);
        let delta = self.c.delta;
        let pmin = self.c.pivot_min;
        for f in start..m {
            self.idx[k] = f;
            let mut nbad = bad;
            if !nbad {
                let g = self.g;
                let mut p0 = g[f * w + f];
                let mut p1 = g[f * w + f] - delta;
                for l in 0..k {
                    p0 -= self.w0[f * KMAX + l] * self.w0[f * KMAX + l];
                    p1 -= self.w1[f * KMAX + l] * self.w1[f * KMAX + l];
                }
                if !(p1 > pmin) || !(p0 > pmin) {
                    nbad = true;
                } else {
                    let l0 = p0.sqrt();
                    let l1 = p1.sqrt();
                    for e in f + 1..w {
                        let mut u0 = g[f * w + e];
                        let mut u1 = u0;
                        for l in 0..k {
                            u0 -= self.w0[f * KMAX + l] * self.w0[e * KMAX + l];
                            u1 -= self.w1[f * KMAX + l] * self.w1[e * KMAX + l];
                        }
                        self.w0[e * KMAX + k] = u0 / l0;
                        self.w1[e * KMAX + k] = u1 / l1;
                    }
                    let (a, cc) = (m, m + 1);
                    let a0 = self.w0[a * KMAX + k];
                    let c0 = self.w0[cc * KMAX + k];
                    let a1 = self.w1[a * KMAX + k];
                    let c1 = self.w1[cc * KMAX + k];
                    self.s0[0][k + 1] = self.s0[0][k] + a0 * a0;
                    self.s0[1][k + 1] = self.s0[1][k] + c0 * c0;
                    self.s0[2][k + 1] = self.s0[2][k] + a0 * c0;
                    self.s1[0][k + 1] = self.s1[0][k] + a1 * a1;
                    self.s1[1][k + 1] = self.s1[1][k] + c1 * c1;
                    self.s1[2][k + 1] = self.s1[2][k] + a1 * c1;
                }
            }
            self.walk(k + 1, f + 1, nbad);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn vote_pair(c: &Consts, corr: &[f64], d: usize, p: usize, a: usize, cc: usize, gr: &Graph,
             t: &Triples, max_depth: i64, lo: &[f64], hi: &[f64], dump: bool, sep: Tally,
             hold: Tally, w: &mut VoteScratch, o: &mut Out) {
    let (t0, t1) = (t.moff[p] as usize, t.moff[p + 1] as usize);
    for &mid in &t.mids[t0..t1] {
        w.mark[mid as usize] = 1;
    }
    for side in 0..2 {
        let e = if side == 1 { cc } else { a };
        let nb = gr.nb(e);
        let m = nb.len();
        let mut reach = if max_depth >= 0 && (max_depth as usize) < m { max_depth as usize } else { m };
        if reach > KMAX - 2 {
            reach = KMAX - 2; // the caller refuses such a fit
        }
        let wd = m + 2;
        for i in 0..wd {
            let vi = if i < m { nb[i] as usize } else if i == m { a } else { cc };
            for j in 0..wd {
                let vj = if j < m { nb[j] as usize } else if j == m { a } else { cc };
                w.g[i * wd + j] = corr[vi * d + vj];
            }
        }
        let mut v = Walk {
            c,
            corr,
            d,
            p,
            a,
            cc,
            nb,
            m,
            reach,
            dump,
            lo,
            hi,
            t,
            sep,
            hold,
            mark: &w.mark,
            o: &mut *o,
            g: &w.g,
            w0: &mut w.w0,
            w1: &mut w.w1,
            s0: [[0.0; KMAX]; 3],
            s1: [[0.0; KMAX]; 3],
            idx: [0; KMAX],
        };
        v.walk(0, 0, false);
    }
    for &mid in &t.mids[t0..t1] {
        w.mark[mid as usize] = 0;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn vote_pass(c: &Consts, corr: &[f64], d: usize, gr: &Graph, pa: &[i64], pc: &[i64],
                 t: &Triples, max_depth: i64, lo: &[f64], hi: &[f64], dump: bool, threads: usize,
                 sep: Tally, hold: Tally) -> Out {
    let npairs = pa.len();
    let nch = chunks(npairs, threads);
    let maxlen = gr.len.iter().copied().max().unwrap_or(0).max(0) as usize;
    let parts = par_chunks(
        nch,
        threads,
        || VoteScratch {
            mark: vec![0; d],
            g: vec![0.0; (maxlen + 2) * (maxlen + 2)],
            w0: vec![0.0; (maxlen + 2) * KMAX],
            w1: vec![0.0; (maxlen + 2) * KMAX],
        },
        |ch, w| {
            let a = npairs * ch / nch;
            let b = npairs * (ch + 1) / nch;
            let mut o = Out::default();
            for p in a..b {
                vote_pair(c, corr, d, p, pa[p] as usize, pc[p] as usize, gr, t, max_depth, lo, hi,
                          dump, sep, hold, w, &mut o);
            }
            o
        },
    );
    Out::join(parts)
}
