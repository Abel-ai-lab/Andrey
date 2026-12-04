//! Python module `andrey._native`: PC's skeleton passes, collider-vote counts, and Meek's rules.
//! Arrays come in through the buffer protocol (C-contiguous,
//! exact element types) and go out as bytes, which the caller reads with `numpy.frombuffer`.
//! Every pass runs with the interpreter detached.

use std::sync::RwLock;

use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use andrey::kernel::{self, Consts, Graph, Out, Tally, Triples};
use andrey::orient;

static CONSTS: RwLock<Consts> = RwLock::new(Consts {
    limit: 0.0,
    floor: 0.0,
    reach: 0.0,
    variance: 0.0,
    delta: 0.0,
    pivot_min: 0.0,
});

/// A held buffer and its address and length; the buffer stays held while the address is used.
struct Held<T: Element> {
    _buf: PyBuffer<T>,
    addr: usize,
    len: usize,
}

impl<T: Element> Held<T> {
    fn new(obj: &Bound<'_, PyAny>, writable: bool) -> PyResult<Self> {
        let buf = PyBuffer::<T>::get(obj)?;
        if !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("array is not C-contiguous"));
        }
        if writable && buf.readonly() {
            return Err(PyValueError::new_err("array is read-only"));
        }
        let addr = buf.buf_ptr() as usize;
        let len = buf.item_count();
        Ok(Held { _buf: buf, addr, len })
    }

    /// The elements as a slice. The caller keeps `self` alive and does not write through it
    /// elsewhere while the slice is used.
    fn slice<'a>(addr: usize, len: usize) -> &'a [T] {
        if len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(addr as *const T, len) }
        }
    }

    fn slice_mut<'a>(addr: usize, len: usize) -> &'a mut [T] {
        if len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(addr as *mut T, len) }
        }
    }
}

fn bytes<'py, T: Copy>(py: Python<'py>, v: &[T]) -> Bound<'py, PyBytes> {
    let raw = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    PyBytes::new(py, raw)
}

fn out_dict<'py>(py: Python<'py>, o: &Out) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("pair", bytes(py, &o.pair))?;
    dict.set_item("size", bytes(py, &o.size))?;
    dict.set_item("r", bytes(py, &o.r))?;
    dict.set_item("flag", bytes(py, &o.flag))?;
    dict.set_item("mem", bytes(py, &o.mem))?;
    dict.set_item("queries", o.queries)?;
    Ok(dict)
}

fn consts() -> Consts {
    *CONSTS.read().expect("constants lock")
}

#[pyfunction]
fn set_constants(limit: f64, floor: f64, reach: f64, variance: f64, delta: f64, pivot_min: f64) {
    *CONSTS.write().expect("constants lock") =
        Consts { limit, floor, reach, variance, delta, pivot_min };
}

#[pyfunction]
fn marginal_pass<'py>(py: Python<'py>, corr: &Bound<'py, PyAny>, d: usize, hi: f64, dump: bool)
    -> PyResult<Bound<'py, PyDict>> {
    let c = Held::<f64>::new(corr, false)?;
    if c.len != d * d {
        return Err(PyValueError::new_err("corr is not d x d"));
    }
    let (ca, cl) = (c.addr, c.len);
    let o = py.detach(|| kernel::marginal_pass(Held::<f64>::slice(ca, cl), d, hi, dump));
    out_dict(py, &o)
}

#[pyfunction]
fn marginal_split<'py>(py: Python<'py>, corr: &Bound<'py, PyAny>, d: usize, lo: f64, hi: f64,
                       sep: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let c = Held::<f64>::new(corr, false)?;
    let s = Held::<u8>::new(sep, true)?;
    if c.len != d * d || s.len != d * d {
        return Err(PyValueError::new_err("arrays are not d x d"));
    }
    let (ca, cl, sa, sl) = (c.addr, c.len, s.addr, s.len);
    let o = py.detach(|| {
        kernel::marginal_split(Held::<f64>::slice(ca, cl), d, lo, hi, Held::<u8>::slice_mut(sa, sl))
    });
    out_dict(py, &o)
}

type Ints<'py> = Bound<'py, PyAny>;

fn ints(obj: &Bound<'_, PyAny>) -> PyResult<Held<i64>> {
    Held::<i64>::new(obj, false)
}

fn check_graph(d: usize, off: &Held<i64>, len: &Held<i64>, flat: &Held<i64>) -> PyResult<()> {
    if off.len != d || len.len != d {
        return Err(PyValueError::new_err("off and len must have d entries"));
    }
    let (o, l) = (Held::<i64>::slice(off.addr, off.len), Held::<i64>::slice(len.addr, len.len));
    let fl = Held::<i64>::slice(flat.addr, flat.len);
    for v in 0..d {
        if o[v] < 0 || l[v] < 0 || (o[v] + l[v]) as usize > flat.len {
            return Err(PyValueError::new_err("neighbor lists out of range"));
        }
    }
    if fl.iter().any(|&z| z < 0 || z as usize >= d) {
        return Err(PyValueError::new_err("neighbor out of range"));
    }
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn skeleton_pass<'py>(py: Python<'py>, corr: &Bound<'py, PyAny>, d: usize, px: &Ints<'py>,
                      py_: &Ints<'py>, flat: &Ints<'py>, off: &Ints<'py>, len: &Ints<'py>,
                      s: usize, lo: f64, hi: f64, dump: bool, threads: usize)
    -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let c = Held::<f64>::new(corr, false)?;
    let (hx, hy, hf, ho, hl) = (ints(px)?, ints(py_)?, ints(flat)?, ints(off)?, ints(len)?);
    if c.len != d * d || hx.len != hy.len {
        return Err(PyValueError::new_err("bad shapes"));
    }
    check_graph(d, &ho, &hl, &hf)?;
    let pxs = Held::<i64>::slice(hx.addr, hx.len);
    if pxs.iter().chain(Held::<i64>::slice(hy.addr, hy.len)).any(|&v| v < 0 || v as usize >= d) {
        return Err(PyValueError::new_err("pair out of range"));
    }
    let k = consts();
    let a = (c.addr, c.len, hx.addr, hx.len, hy.addr, hf.addr, hf.len, ho.addr, hl.addr);
    let (o, mo) = py.detach(move || {
        let g = Graph {
            flat: Held::<i64>::slice(a.5, a.6),
            off: Held::<i64>::slice(a.7, d),
            len: Held::<i64>::slice(a.8, d),
        };
        kernel::skeleton_pass(&k, Held::<f64>::slice(a.0, a.1), d, Held::<i64>::slice(a.2, a.3),
                              Held::<i64>::slice(a.4, a.3), &g, s, lo, hi, dump, threads.max(1))
    });
    Ok((out_dict(py, &o)?, out_dict(py, &mo)?))
}

#[pyfunction]
fn pass_queries(py: Python<'_>, d: usize, px: &Ints<'_>, py_: &Ints<'_>, flat: &Ints<'_>,
                off: &Ints<'_>, len: &Ints<'_>, s: usize) -> PyResult<f64> {
    let (hx, hy, hf, ho, hl) = (ints(px)?, ints(py_)?, ints(flat)?, ints(off)?, ints(len)?);
    check_graph(d, &ho, &hl, &hf)?;
    let a = (hx.addr, hx.len, hy.addr, hf.addr, hf.len, ho.addr, hl.addr);
    Ok(py.detach(move || {
        let g = Graph {
            flat: Held::<i64>::slice(a.3, a.4),
            off: Held::<i64>::slice(a.5, d),
            len: Held::<i64>::slice(a.6, d),
        };
        kernel::pass_queries(d, Held::<i64>::slice(a.0, a.1), Held::<i64>::slice(a.2, a.1), &g, s)
    }))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn vote_pass<'py>(py: Python<'py>, corr: &Bound<'py, PyAny>, d: usize, flat: &Ints<'py>,
                  off: &Ints<'py>, len: &Ints<'py>, pa: &Ints<'py>, pc: &Ints<'py>,
                  moff: &Ints<'py>, mids: &Ints<'py>, mtrip: &Ints<'py>, max_depth: i64,
                  lo: &Bound<'py, PyAny>, hi: &Bound<'py, PyAny>, dump: bool, threads: usize,
                  sep: &Ints<'py>, hold: &Ints<'py>) -> PyResult<Bound<'py, PyDict>> {
    let c = Held::<f64>::new(corr, false)?;
    let (hf, ho, hl) = (ints(flat)?, ints(off)?, ints(len)?);
    let (ha, hc, hmo, hmi, hmt) = (ints(pa)?, ints(pc)?, ints(moff)?, ints(mids)?, ints(mtrip)?);
    let (hlo, hhi) = (Held::<f64>::new(lo, false)?, Held::<f64>::new(hi, false)?);
    let (hs, hh) = (Held::<i64>::new(sep, true)?, Held::<i64>::new(hold, true)?);
    check_graph(d, &ho, &hl, &hf)?;
    let np = ha.len;
    if c.len != d * d || hc.len != np || hmo.len != np + 1 || hs.len != np
        || hmi.len != hmt.len || hlo.len != hhi.len {
        return Err(PyValueError::new_err("bad shapes"));
    }
    let inside = |h: &Held<i64>, n: usize| Held::<i64>::slice(h.addr, h.len).iter().all(|&v| v >= 0 && (v as usize) < n);
    let mo = Held::<i64>::slice(hmo.addr, hmo.len);
    if !inside(&ha, d) || !inside(&hc, d) || !inside(&hmi, d) || !inside(&hmt, hh.len)
        || mo[0] != 0 || mo[np] as usize != hmi.len || mo.windows(2).any(|w| w[0] > w[1]) {
        return Err(PyValueError::new_err("triples out of range"));
    }
    let lens = Held::<i64>::slice(hl.addr, d);
    let reach = lens.iter().copied().max().unwrap_or(0);
    let reach = if max_depth >= 0 { reach.min(max_depth) } else { reach };
    if reach as usize + 1 > hlo.len || reach as usize > kernel::KMAX - 2 {
        return Err(PyValueError::new_err("bounds do not cover the largest neighborhood"));
    }
    let k = consts();
    let a = [c.addr, hf.addr, hf.len, ho.addr, hl.addr, ha.addr, hc.addr, hmo.addr, hmi.addr,
             hmi.len, hmt.addr, hlo.addr, hlo.len, hhi.addr];
    let (sa, ha_) = (hs.addr, hh.addr);
    let o = py.detach(move || {
        let g = Graph {
            flat: Held::<i64>::slice(a[1], a[2]),
            off: Held::<i64>::slice(a[3], d),
            len: Held::<i64>::slice(a[4], d),
        };
        let t = Triples {
            moff: Held::<i64>::slice(a[7], np + 1),
            mids: Held::<i64>::slice(a[8], a[9]),
            mtrip: Held::<i64>::slice(a[10], a[9]),
        };
        kernel::vote_pass(&k, Held::<f64>::slice(a[0], d * d), d, &g, Held::<i64>::slice(a[5], np),
                          Held::<i64>::slice(a[6], np), &t, max_depth,
                          Held::<f64>::slice(a[11], a[12]), Held::<f64>::slice(a[13], a[12]), dump,
                          threads.max(1), Tally(sa as *mut i64), Tally(ha_ as *mut i64))
    });
    Ok(out_dict(py, &o)?)
}

/// Meek's rules R1-R3 on the int8 marks `adj` (d x d) in place; `amb` holds the ambiguous
/// triples' keys (min(a, c) * d + b) * d + max(a, c), sorted. Returns the rounds that oriented.
#[pyfunction]
fn meek(py: Python<'_>, adj: &Bound<'_, PyAny>, d: usize, amb: &Bound<'_, PyAny>)
    -> PyResult<usize> {
    let a = Held::<i8>::new(adj, true)?;
    let m = Held::<i64>::new(amb, false)?;
    if a.len != d * d {
        return Err(PyValueError::new_err("adj is not d x d"));
    }
    let (aa, ma, ml) = (a.addr, m.addr, m.len);
    Ok(py.detach(move || orient::meek(Held::<i8>::slice_mut(aa, d * d), d, Held::<i64>::slice(ma, ml))))
}

/// The core's interface number, checked by the package when it loads this module.
#[pyfunction]
fn abi() -> u32 {
    andrey::ABI
}

#[pymodule]
#[pyo3(name = "_native")]
fn native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(abi, m)?)?;
    m.add_function(wrap_pyfunction!(set_constants, m)?)?;
    m.add_function(wrap_pyfunction!(marginal_pass, m)?)?;
    m.add_function(wrap_pyfunction!(marginal_split, m)?)?;
    m.add_function(wrap_pyfunction!(skeleton_pass, m)?)?;
    m.add_function(wrap_pyfunction!(pass_queries, m)?)?;
    m.add_function(wrap_pyfunction!(vote_pass, m)?)?;
    m.add_function(wrap_pyfunction!(meek, m)?)?;
    Ok(())
}
