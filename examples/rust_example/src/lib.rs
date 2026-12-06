use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Dot product of two equal-length vectors.
#[pyfunction]
fn dot(a: Vec<f64>, b: Vec<f64>) -> PyResult<f64> {
    if a.len() != b.len() {
        return Err(PyValueError::new_err("length mismatch"));
    }
    Ok(a.iter().zip(&b).map(|(x, y)| x * y).sum())
}

/// Numerically stable softmax.
#[pyfunction]
fn softmax(xs: Vec<f64>) -> Vec<f64> {
    let m = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = xs.iter().map(|x| (x - m).exp()).collect();
    let s: f64 = exps.iter().sum();
    exps.iter().map(|e| e / s).collect()
}

/// Mean. Deliberate parity bug: returns NaN on empty input,
/// while the Python reference raises ZeroDivisionError.
#[pyfunction]
fn mean(xs: Vec<f64>) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

#[pymodule]
fn rp_example(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dot, m)?)?;
    m.add_function(wrap_pyfunction!(softmax, m)?)?;
    m.add_function(wrap_pyfunction!(mean, m)?)?;
    Ok(())
}
