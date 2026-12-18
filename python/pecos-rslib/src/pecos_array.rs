// Copyright 2025 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! `Array` - A numpy-independent array type for Python
//!
//! This module provides a custom array type that wraps Rust's ndarray
//! and exposes it to Python without requiring numpy on the Python side.
//!
//! Design goals:
//! 1. Zero-copy data sharing with Python via buffer protocol
//! 2. Support all numeric dtypes (int8-64, float32-64, complex64-128)
//! 3. Numpy-compatible API (shape, dtype, ndim, indexing, etc.)
//! 4. No Python-side numpy dependency

// Allow Clippy pedantic lints that are not applicable to this module
#![allow(clippy::similar_names)] // start/stop/step are standard slice terminology
#![allow(clippy::too_many_lines)] // Large module with many array operations
#![allow(clippy::cast_possible_truncation)] // Intentional truncation for dtype conversions
#![allow(clippy::cast_possible_wrap)] // Intentional wrap for Python-style negative indexing
#![allow(clippy::cast_sign_loss)] // Intentional sign loss for index conversions
#![allow(clippy::cast_precision_loss)] // Expected precision loss in numeric conversions
#![allow(clippy::unnecessary_wraps)] // PyResult is required for Python error handling
#![allow(clippy::needless_pass_by_value)] // PyO3 requires passing Bound by value

use ndarray::{ArrayD, ArrayViewD, Axis, Dimension, Ix2, IxDyn, Slice};
use num_complex::{Complex32, Complex64};
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyComplex, PyDict, PyEllipsis, PyFloat, PyInt, PyList, PySequence, PySlice,
    PySliceIndices, PyTuple, PyType,
};

use crate::dtypes::{DType, resolve_dtype};
use crate::pauli_bindings::{Pauli, PauliString};

type ComplexBinOp = Box<dyn Fn(&Complex64, &Complex64) -> Complex64>;

/// Internal storage for array data
/// We use separate variants for each dtype to maintain type safety
#[derive(Clone)]
pub enum ArrayData {
    Bool(ArrayD<bool>),
    I8(ArrayD<i8>),
    I16(ArrayD<i16>),
    I32(ArrayD<i32>),
    I64(ArrayD<i64>),
    U8(ArrayD<u8>),
    U16(ArrayD<u16>),
    U32(ArrayD<u32>),
    U64(ArrayD<u64>),
    F32(ArrayD<f32>),
    F64(ArrayD<f64>),
    Complex64(ArrayD<num_complex::Complex<f32>>),
    Complex128(ArrayD<num_complex::Complex<f64>>),
    Pauli(ArrayD<Pauli>),
    PauliString(ArrayD<PauliString>),
}

/// One parsed component of a complete index tuple.
#[derive(Debug, Clone)]
enum IndexOp {
    Integer(usize),
    Slice(Vec<usize>),
    // One broadcast input per consumed source axis. A boolean mask is lowered
    // to its `nonzero` coordinates, so an N-D mask stores N one-dimensional arrays.
    Advanced(Vec<ArrayD<usize>>),
}

/// Logical C-order source offsets in NumPy result order, shared by reads and writes.
struct ResolvedSelection {
    /// Logical C-order offsets into the source array, in result order.
    offsets: ArrayD<usize>,
    shape: Vec<usize>,
}

impl ArrayData {
    /// Get the dtype of this array
    fn dtype(&self) -> DType {
        match self {
            ArrayData::Bool(_) => DType::Bool,
            ArrayData::I8(_) => DType::I8,
            ArrayData::I16(_) => DType::I16,
            ArrayData::I32(_) => DType::I32,
            ArrayData::I64(_) => DType::I64,
            ArrayData::U8(_) => DType::U8,
            ArrayData::U16(_) => DType::U16,
            ArrayData::U32(_) => DType::U32,
            ArrayData::U64(_) => DType::U64,
            ArrayData::F32(_) => DType::F32,
            ArrayData::F64(_) => DType::F64,
            ArrayData::Complex64(_) => DType::Complex64,
            ArrayData::Complex128(_) => DType::Complex128,
            ArrayData::Pauli(_) => DType::Pauli,
            ArrayData::PauliString(_) => DType::PauliString,
        }
    }

    /// Get the shape of this array
    fn shape(&self) -> &[usize] {
        match self {
            ArrayData::Bool(arr) => arr.shape(),
            ArrayData::I8(arr) => arr.shape(),
            ArrayData::I16(arr) => arr.shape(),
            ArrayData::I32(arr) => arr.shape(),
            ArrayData::I64(arr) => arr.shape(),
            ArrayData::U8(arr) => arr.shape(),
            ArrayData::U16(arr) => arr.shape(),
            ArrayData::U32(arr) => arr.shape(),
            ArrayData::U64(arr) => arr.shape(),
            ArrayData::F32(arr) => arr.shape(),
            ArrayData::F64(arr) => arr.shape(),
            ArrayData::Complex64(arr) => arr.shape(),
            ArrayData::Complex128(arr) => arr.shape(),
            ArrayData::Pauli(arr) => arr.shape(),
            ArrayData::PauliString(arr) => arr.shape(),
        }
    }

    /// Get the number of dimensions
    fn ndim(&self) -> usize {
        self.shape().len()
    }

    /// Get the total number of elements
    fn size(&self) -> usize {
        self.shape().iter().product()
    }

    /// Convert to a boolean array (truthy: non-zero / non-false).
    pub(crate) fn to_bool_array(&self) -> ArrayD<bool> {
        match self {
            ArrayData::Bool(arr) => arr.clone(),
            ArrayData::I8(arr) => arr.mapv(|x| x != 0),
            ArrayData::I16(arr) => arr.mapv(|x| x != 0),
            ArrayData::I32(arr) => arr.mapv(|x| x != 0),
            ArrayData::I64(arr) => arr.mapv(|x| x != 0),
            ArrayData::U8(arr) => arr.mapv(|x| x != 0),
            ArrayData::U16(arr) => arr.mapv(|x| x != 0),
            ArrayData::U32(arr) => arr.mapv(|x| x != 0),
            ArrayData::U64(arr) => arr.mapv(|x| x != 0),
            ArrayData::F32(arr) => arr.mapv(|x| x != 0.0),
            ArrayData::F64(arr) => arr.mapv(|x| x != 0.0),
            ArrayData::Complex64(arr) => arr.mapv(|x| x.re != 0.0 || x.im != 0.0),
            ArrayData::Complex128(arr) => arr.mapv(|x| x.re != 0.0 || x.im != 0.0),
            ArrayData::Pauli(_) | ArrayData::PauliString(_) => {
                // Treat all Pauli elements as truthy
                ArrayD::from_elem(ndarray::IxDyn(self.shape()), true)
            }
        }
    }

    /// Promote integer and boolean values to a lossless comparison domain.
    fn to_i128_array(&self) -> Option<ArrayD<i128>> {
        match self {
            ArrayData::Bool(arr) => Some(arr.mapv(i128::from)),
            ArrayData::I8(arr) => Some(arr.mapv(i128::from)),
            ArrayData::I16(arr) => Some(arr.mapv(i128::from)),
            ArrayData::I32(arr) => Some(arr.mapv(i128::from)),
            ArrayData::I64(arr) => Some(arr.mapv(i128::from)),
            ArrayData::U8(arr) => Some(arr.mapv(i128::from)),
            ArrayData::U16(arr) => Some(arr.mapv(i128::from)),
            ArrayData::U32(arr) => Some(arr.mapv(i128::from)),
            ArrayData::U64(arr) => Some(arr.mapv(i128::from)),
            ArrayData::F32(_)
            | ArrayData::F64(_)
            | ArrayData::Complex64(_)
            | ArrayData::Complex128(_)
            | ArrayData::Pauli(_)
            | ArrayData::PauliString(_) => None,
        }
    }
}

/// `Array` - A numpy-independent array type for Python
///
/// This struct wraps a Rust ndarray and provides numpy-like functionality
/// without requiring numpy on the Python side.
#[pyclass(name = "Array", module = "pecos_rslib")]
pub struct Array {
    pub(crate) data: ArrayData,
}

/// Element type tracking for nested sequence parsing
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ElemType {
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Complex64,
    Complex128,
    Pauli,
    PauliString,
}

const MAX_ARRAY_DIMENSIONS: usize = 64;

/// A sequence element held in native storage, without a Python object allocation.
#[derive(Debug)]
enum NativeScalar {
    Bool(bool),
    Signed(i64),
    Unsigned(u64),
    Float(f64),
    Complex(Complex64),
    Pauli(Pauli),
    PauliString(PauliString),
}

impl NativeScalar {
    fn to_python(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self {
            Self::Bool(value) => value.into_py_any(py),
            Self::Signed(value) => value.into_py_any(py),
            Self::Unsigned(value) => value.into_py_any(py),
            Self::Float(value) => value.into_py_any(py),
            Self::Complex(value) => value.into_py_any(py),
            Self::Pauli(value) => (*value).into_py_any(py),
            Self::PauliString(value) => value.clone().into_py_any(py),
        }
    }

    fn real_value(&self) -> Option<f64> {
        match self {
            Self::Bool(value) => Some(f64::from(u8::from(*value))),
            Self::Signed(value) => Some(*value as f64),
            Self::Unsigned(value) => Some(*value as f64),
            Self::Float(value) => Some(*value),
            _ => None,
        }
    }
}

/// Collects flattened elements during polymorphic sequence parsing.
struct FlatBuffers {
    f64s: Vec<f64>,
    complexes: Vec<num_complex::Complex<f64>>,
    paulis: Vec<Pauli>,
    paulistrings: Vec<PauliString>,
    bools: Vec<bool>,
    i64s: Vec<i64>,
    u64s: Vec<u64>,
    elem_type: ElemType,
}

impl FlatBuffers {
    fn new(elem_type: ElemType) -> Self {
        Self {
            f64s: Vec::new(),
            complexes: Vec::new(),
            paulis: Vec::new(),
            paulistrings: Vec::new(),
            bools: Vec::new(),
            i64s: Vec::new(),
            u64s: Vec::new(),
            elem_type,
        }
    }

    fn target_is_unsigned(&self) -> bool {
        matches!(
            self.elem_type,
            ElemType::U8 | ElemType::U16 | ElemType::U32 | ElemType::U64
        )
    }

    /// Whether any element has been accumulated yet. Type inference needs
    /// this to tell "default int64, nothing seen" apart from "int64 because
    /// integers were seen" -- a leading bool may claim the dtype only in the
    /// former case (issue #539).
    fn has_values(&self) -> bool {
        !(self.f64s.is_empty()
            && self.complexes.is_empty()
            && self.paulis.is_empty()
            && self.paulistrings.is_empty()
            && self.bools.is_empty()
            && self.i64s.is_empty()
            && self.u64s.is_empty())
    }

    /// Fold accumulated bools into the integer buffer as 0/1 and switch to
    /// int64. Bool sits at the bottom of the promotion lattice: integers
    /// arriving after bools lift the bools, never the reverse (issue #539).
    fn promote_bools_to_i64(&mut self) {
        for value in self.bools.drain(..) {
            self.i64s.push(i64::from(value));
        }
        self.elem_type = ElemType::I64;
    }

    /// Fold accumulated bools into the float buffer as 0.0/1.0 and switch to
    /// float64.
    fn promote_bools_to_f64(&mut self) {
        for value in self.bools.drain(..) {
            self.f64s.push(f64::from(u8::from(value)));
        }
        self.elem_type = ElemType::F64;
    }

    fn target_name(&self) -> &'static str {
        match self.elem_type {
            ElemType::I8 => "int8",
            ElemType::I16 => "int16",
            ElemType::I32 => "int32",
            ElemType::I64 => "int64",
            ElemType::U8 => "uint8",
            ElemType::U16 => "uint16",
            ElemType::U32 => "uint32",
            ElemType::U64 => "uint64",
            ElemType::Bool => "bool",
            ElemType::F32 => "float32",
            ElemType::F64 => "float64",
            ElemType::Complex64 => "complex64",
            ElemType::Complex128 => "complex128",
            ElemType::Pauli => "pauli",
            ElemType::PauliString => "paulistring",
        }
    }

    fn push_signed_integer(&mut self, value: i64) -> PyResult<()> {
        if self.target_is_unsigned() {
            self.u64s.push(u64::try_from(value).map_err(|_| {
                pyo3::exceptions::PyOverflowError::new_err(format!(
                    "value {value} is out of range for {}",
                    self.target_name()
                ))
            })?);
        } else {
            self.i64s.push(value);
        }
        Ok(())
    }

    fn push_unsigned_integer(&mut self, value: u64) -> PyResult<()> {
        if self.target_is_unsigned() {
            self.u64s.push(value);
        } else {
            self.i64s.push(i64::try_from(value).map_err(|_| {
                pyo3::exceptions::PyOverflowError::new_err(format!(
                    "value {value} is out of range for {}",
                    self.target_name()
                ))
            })?);
        }
        Ok(())
    }
}

#[pymethods]
impl Array {
    /// Create a new `Array` from a numpy array or Python sequence
    ///
    /// Args:
    ///     data: A numpy array or Python sequence (list/tuple)
    ///     dtype: Optional dtype specification (`DType` enum or None for auto-detection)
    ///
    /// Returns:
    ///     A new `Array` wrapping the data
    #[new]
    #[pyo3(signature = (data, dtype=None))]
    fn py_new(data: &Bound<'_, PyAny>, dtype: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        Self::from_python_value(data, dtype)
    }

    /// Support Array[dtype] syntax for type hints.
    ///
    /// This is a classmethod that allows type hint syntax like:
    ///     Array[f64]  # Array with float64 dtype
    ///     Array[i32]  # Array with int32 dtype
    ///
    /// The dtype parameter is only for type checkers and has no runtime effect.
    /// This method returns the Array type itself.
    #[classmethod]
    fn __class_getitem__(cls: &Bound<'_, PyType>, _dtype_hint: &Bound<'_, PyAny>) -> Py<PyType> {
        cls.clone().unbind()
    }

    /// Get the shape of the array as a tuple
    #[getter]
    fn shape(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let shape_vec: Vec<usize> = self.data.shape().to_vec();
        Ok(PyTuple::new(py, &shape_vec)?.into())
    }

    /// Get the data type of the array
    #[getter]
    pub fn dtype(&self) -> DType {
        self.data.dtype()
    }

    /// Get the number of dimensions
    #[getter]
    fn ndim(&self) -> usize {
        self.data.ndim()
    }

    /// Get the total number of elements
    #[getter]
    fn size(&self) -> usize {
        self.data.size()
    }

    /// Create a deep copy of the array
    ///
    /// Returns:
    ///     A new `Array` with the same data as this array
    ///
    /// # Examples
    ///
    /// ```python
    /// from pecos_rslib import Array
    /// import numpy as np
    ///
    /// arr = Array(np.array([1.0, 2.0, 3.0]))
    /// arr_copy = arr.copy()
    /// arr_copy[0] = 99.0  # Modifying the copy doesn't affect the original
    /// ```
    pub fn copy(&self) -> Self {
        match &self.data {
            ArrayData::Bool(arr) => Self {
                data: ArrayData::Bool(arr.clone()),
            },
            ArrayData::I8(arr) => Self {
                data: ArrayData::I8(arr.clone()),
            },
            ArrayData::I16(arr) => Self {
                data: ArrayData::I16(arr.clone()),
            },
            ArrayData::I32(arr) => Self {
                data: ArrayData::I32(arr.clone()),
            },
            ArrayData::I64(arr) => Self {
                data: ArrayData::I64(arr.clone()),
            },
            ArrayData::U8(arr) => Self {
                data: ArrayData::U8(arr.clone()),
            },
            ArrayData::U16(arr) => Self {
                data: ArrayData::U16(arr.clone()),
            },
            ArrayData::U32(arr) => Self {
                data: ArrayData::U32(arr.clone()),
            },
            ArrayData::U64(arr) => Self {
                data: ArrayData::U64(arr.clone()),
            },
            ArrayData::F32(arr) => Self {
                data: ArrayData::F32(arr.clone()),
            },
            ArrayData::F64(arr) => Self {
                data: ArrayData::F64(arr.clone()),
            },
            ArrayData::Complex64(arr) => Self {
                data: ArrayData::Complex64(arr.clone()),
            },
            ArrayData::Complex128(arr) => Self {
                data: ArrayData::Complex128(arr.clone()),
            },
            ArrayData::Pauli(arr) => Self {
                data: ArrayData::Pauli(arr.clone()),
            },
            ArrayData::PauliString(arr) => Self {
                data: ArrayData::PauliString(arr.clone()),
            },
        }
    }

    /// Fill the array in place with a scalar value.
    ///
    /// The value is converted through the same checked, explicit-dtype path as
    /// the `Array` constructor. Invalid types raise `TypeError`, and integers
    /// outside the dtype's range raise `OverflowError` rather than wrapping.
    /// Unlike NumPy, boolean arrays do not fill by truthiness and complex arrays
    /// do not parse strings: values such as `"x"`, `0j`, and `"1+2j"` must be
    /// converted explicitly before calling `fill`.
    ///
    /// Args:
    ///     value: Scalar value to assign to every element.
    ///
    /// Returns:
    ///     None.
    fn fill(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = value.py();
        let singleton = PyTuple::new(py, [value])?;
        let converted = Self::from_nested_sequence(singleton.as_any(), Some(self.data.dtype()))?;
        if converted.data.size() != 1 {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "fill value must be a scalar",
            ));
        }

        macro_rules! fill_array {
            ($array:expr, $converted:expr) => {{
                let scalar = $converted.first().cloned().ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err(
                        "internal error converting fill value",
                    )
                })?;
                $array.fill(scalar);
                Ok(())
            }};
        }

        match (&mut self.data, converted.data) {
            (ArrayData::Bool(array), ArrayData::Bool(converted)) => {
                fill_array!(array, converted)
            }
            (ArrayData::I8(array), ArrayData::I8(converted)) => fill_array!(array, converted),
            (ArrayData::I16(array), ArrayData::I16(converted)) => fill_array!(array, converted),
            (ArrayData::I32(array), ArrayData::I32(converted)) => fill_array!(array, converted),
            (ArrayData::I64(array), ArrayData::I64(converted)) => fill_array!(array, converted),
            (ArrayData::U8(array), ArrayData::U8(converted)) => fill_array!(array, converted),
            (ArrayData::U16(array), ArrayData::U16(converted)) => fill_array!(array, converted),
            (ArrayData::U32(array), ArrayData::U32(converted)) => fill_array!(array, converted),
            (ArrayData::U64(array), ArrayData::U64(converted)) => fill_array!(array, converted),
            (ArrayData::F32(array), ArrayData::F32(converted)) => fill_array!(array, converted),
            (ArrayData::F64(array), ArrayData::F64(converted)) => fill_array!(array, converted),
            (ArrayData::Complex64(array), ArrayData::Complex64(converted)) => {
                fill_array!(array, converted)
            }
            (ArrayData::Complex128(array), ArrayData::Complex128(converted)) => {
                fill_array!(array, converted)
            }
            (ArrayData::Pauli(array), ArrayData::Pauli(converted)) => {
                fill_array!(array, converted)
            }
            (ArrayData::PauliString(array), ArrayData::PauliString(converted)) => {
                fill_array!(array, converted)
            }
            _ => Err(pyo3::exceptions::PyRuntimeError::new_err(
                "internal error converting fill value to array dtype",
            )),
        }
    }

    /// Return a one-dimensional copy in row-major (C) order.
    ///
    /// Like `numpy.ndarray.flatten`, the returned `Array` always owns an
    /// independent buffer. Mutating it never changes the original array.
    fn flatten(&self) -> PyResult<Self> {
        self.reshape_to_shape(&[self.data.size()])
    }

    /// Return a one-dimensional copy in row-major (C) order.
    ///
    /// This intentionally differs from NumPy: `numpy.ravel` returns a view
    /// when possible, while PECOS `Array.ravel` always returns an independent
    /// copy because `Array` owns its buffer.
    fn ravel(&self) -> PyResult<Self> {
        self.flatten()
    }

    /// Return a row-major copy with a new shape.
    ///
    /// The shape may be passed as a sequence or as separate integer arguments.
    /// At most one dimension may be -1, in which case it is inferred from the
    /// current element count. Unlike NumPy, only the literal -1 denotes an
    /// inferred dimension; all other negative dimensions are rejected.
    #[pyo3(signature = (*shape))]
    fn reshape(&self, shape: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let requested_shape = Self::parse_reshape_shape(shape)?;
        let resolved_shape = Self::resolve_reshape_shape(self.data.size(), &requested_shape)?;
        self.reshape_to_shape(&resolved_shape)
    }

    /// Check if all elements in the array are True (for boolean arrays)
    /// or non-zero (for numeric arrays).
    ///
    /// Args:
    ///     axis: Axis along which to reduce. None reduces the entire array.
    ///     out: Ignored (for `NumPy` compatibility)
    ///     keepdims: Ignored (for `NumPy` compatibility)
    ///
    /// Returns:
    ///     bool (axis=None) or Array (axis=int)
    ///
    /// # Examples
    ///
    /// ```python
    /// from pecos.num import array
    ///
    /// arr = array([True, True, True])
    /// assert arr.all() == True
    ///
    /// arr2 = array([True, False, True])
    /// assert arr2.all() == False
    /// ```
    #[pyo3(signature = (axis=None, out=None, keepdims=None, **_kwargs))]
    #[allow(unused_variables)]
    pub fn all(
        &self,
        py: Python<'_>,
        axis: Option<isize>,
        out: Option<Py<PyAny>>,
        keepdims: Option<bool>,
        _kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        if let Some(axis_val) = axis {
            let bool_arr = self.data.to_bool_array();
            let ndim = bool_arr.ndim();
            if let Some(normalized) = Self::normalize_axis(axis_val, ndim)? {
                let result =
                    bool_arr.map_axis(ndarray::Axis(normalized), |lane| lane.iter().all(|&x| x));
                return Ok(Py::new(
                    py,
                    Self {
                        data: ArrayData::Bool(result),
                    },
                )?
                .into_any());
            }
        }

        // axis=None: reduce entire array to a scalar bool
        let result = match &self.data {
            ArrayData::Bool(arr) => arr.iter().all(|&x| x),
            ArrayData::I8(arr) => arr.iter().all(|&x| x != 0),
            ArrayData::I16(arr) => arr.iter().all(|&x| x != 0),
            ArrayData::I32(arr) => arr.iter().all(|&x| x != 0),
            ArrayData::I64(arr) => arr.iter().all(|&x| x != 0),
            ArrayData::U8(arr) => arr.iter().all(|&x| x != 0),
            ArrayData::U16(arr) => arr.iter().all(|&x| x != 0),
            ArrayData::U32(arr) => arr.iter().all(|&x| x != 0),
            ArrayData::U64(arr) => arr.iter().all(|&x| x != 0),
            ArrayData::F32(arr) => arr.iter().all(|&x| x != 0.0),
            ArrayData::F64(arr) => arr.iter().all(|&x| x != 0.0),
            ArrayData::Complex64(arr) => arr.iter().all(|&x| x.re != 0.0 || x.im != 0.0),
            ArrayData::Complex128(arr) => arr.iter().all(|&x| x.re != 0.0 || x.im != 0.0),
            ArrayData::Pauli(_) | ArrayData::PauliString(_) => self.data.size() > 0,
        };
        result.into_py_any(py)
    }

    /// Check if any element in the array is True (for boolean arrays)
    /// or non-zero (for numeric arrays).
    ///
    /// Args:
    ///     axis: Axis along which to reduce. None reduces the entire array.
    ///     out: Ignored (for `NumPy` compatibility)
    ///     keepdims: Ignored (for `NumPy` compatibility)
    ///
    /// Returns:
    ///     bool (axis=None) or Array (axis=int)
    #[pyo3(signature = (axis=None, out=None, keepdims=None, **_kwargs))]
    #[allow(unused_variables)]
    pub fn any(
        &self,
        py: Python<'_>,
        axis: Option<isize>,
        out: Option<Py<PyAny>>,
        keepdims: Option<bool>,
        _kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        if let Some(axis_val) = axis {
            let bool_arr = self.data.to_bool_array();
            let ndim = bool_arr.ndim();
            if let Some(normalized) = Self::normalize_axis(axis_val, ndim)? {
                let result =
                    bool_arr.map_axis(ndarray::Axis(normalized), |lane| lane.iter().any(|&x| x));
                return Ok(Py::new(
                    py,
                    Self {
                        data: ArrayData::Bool(result),
                    },
                )?
                .into_any());
            }
        }

        // axis=None: reduce entire array to a scalar bool
        let result = match &self.data {
            ArrayData::Bool(arr) => arr.iter().any(|&x| x),
            ArrayData::I8(arr) => arr.iter().any(|&x| x != 0),
            ArrayData::I16(arr) => arr.iter().any(|&x| x != 0),
            ArrayData::I32(arr) => arr.iter().any(|&x| x != 0),
            ArrayData::I64(arr) => arr.iter().any(|&x| x != 0),
            ArrayData::U8(arr) => arr.iter().any(|&x| x != 0),
            ArrayData::U16(arr) => arr.iter().any(|&x| x != 0),
            ArrayData::U32(arr) => arr.iter().any(|&x| x != 0),
            ArrayData::U64(arr) => arr.iter().any(|&x| x != 0),
            ArrayData::F32(arr) => arr.iter().any(|&x| x != 0.0),
            ArrayData::F64(arr) => arr.iter().any(|&x| x != 0.0),
            ArrayData::Complex64(arr) => arr.iter().any(|&x| x.re != 0.0 || x.im != 0.0),
            ArrayData::Complex128(arr) => arr.iter().any(|&x| x.re != 0.0 || x.im != 0.0),
            ArrayData::Pauli(_) | ArrayData::PauliString(_) => self.data.size() > 0,
        };
        result.into_py_any(py)
    }

    /// Convert array to a different dtype using the shared dtype resolver.
    #[pyo3(name = "astype")]
    fn py_astype(&self, dtype: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.astype(resolve_dtype(dtype)?)
    }

    /// Implement `__bool__` with `NumPy` truth-value semantics: a size-1 array
    /// yields its element's truth, everything else is ambiguous and raises.
    /// Without this, Python falls back to `__len__` and gives container-style
    /// truthiness, where `bool(array([0]))` is `True` (issue #531).
    fn __bool__(&self) -> PyResult<bool> {
        self.truth_value()
    }

    /// Implement __len__ to return the size of the first dimension
    /// This matches `NumPy`'s behavior where len(arr) returns arr.shape[0]
    fn __len__(&self) -> PyResult<usize> {
        let shape = self.data.shape();
        if shape.is_empty() {
            // Scalar arrays (0-dimensional) don't have a length
            Err(pyo3::exceptions::PyTypeError::new_err(
                "len() of unsized object (0-dimensional array)",
            ))
        } else {
            // Return the size of the first dimension
            Ok(shape[0])
        }
    }

    /// Iterate over the first axis of the array.
    /// For 1D arrays, yields scalars. For ND arrays, yields (N-1)D sub-arrays.
    fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        use pyo3::conversion::IntoPyObjectExt;
        let py = slf.py();
        let len = slf.data.shape().first().copied().unwrap_or(0);
        // Build a Python list of elements, then return its iterator via Python's iter()
        let items: Vec<Py<PyAny>> = (0..len)
            .map(|i| {
                let idx = (i as isize).into_bound_py_any(py)?;
                slf.__getitem__(&idx)
            })
            .collect::<PyResult<_>>()?;
        let list = pyo3::types::PyList::new(py, &items)?;
        let builtins = py.import("builtins")?;
        let iter_fn = builtins.getattr("iter")?;
        Ok(iter_fn.call1((list,))?.unbind())
    }

    /// String representation
    fn __repr__(&self) -> String {
        format!(
            "Array(shape={:?}, dtype={})",
            self.data.shape(),
            self.data.dtype().to_numpy_str()
        )
    }

    fn __str__(&self) -> String {
        self.format_array()
    }

    /// Convert the array to nested Python lists with native scalar values.
    fn tolist(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        macro_rules! native_to_list {
            ($array:expr) => {
                Self::array_view_to_list($array.view(), py, &|value| *value)
            };
        }

        match &self.data {
            ArrayData::Bool(array) => native_to_list!(array),
            ArrayData::I8(array) => native_to_list!(array),
            ArrayData::I16(array) => native_to_list!(array),
            ArrayData::I32(array) => native_to_list!(array),
            ArrayData::I64(array) => native_to_list!(array),
            ArrayData::U8(array) => native_to_list!(array),
            ArrayData::U16(array) => native_to_list!(array),
            ArrayData::U32(array) => native_to_list!(array),
            ArrayData::U64(array) => native_to_list!(array),
            ArrayData::F32(array) => native_to_list!(array),
            ArrayData::F64(array) => native_to_list!(array),
            ArrayData::Complex64(array) => native_to_list!(array),
            ArrayData::Complex128(array) => native_to_list!(array),
            ArrayData::Pauli(array) => {
                Self::array_view_to_object_list(array.view(), py, &|value, py| {
                    Ok(Py::new(py, *value)?.into_any())
                })
            }
            ArrayData::PauliString(array) => {
                Self::array_view_to_object_list(array.view(), py, &|value, py| {
                    Ok(Py::new(py, value.clone())?.into_any())
                })
            }
        }
    }

    /// Implement __`array_interface`__ property for `NumPy` compatibility
    /// This allows `NumPy` to consume our arrays via zero-copy protocol
    #[getter]
    fn __array_interface__(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        use pyo3::types::PyDict;

        let dict = PyDict::new(py);

        // Set shape (must be a tuple for NumPy)
        let shape: Vec<usize> = self.data.shape().to_vec();
        let shape_tuple = pyo3::types::PyTuple::new(py, &shape)?;
        dict.set_item("shape", shape_tuple)?;

        // Set typestr and data pointer based on the dtype
        match &self.data {
            ArrayData::Bool(arr) => {
                dict.set_item("typestr", "|b1")?;
                dict.set_item("data", (arr.as_ptr() as usize, false))?;
                let strides: Vec<isize> = arr
                    .strides()
                    .iter()
                    .map(|&s| s * std::mem::size_of::<bool>() as isize)
                    .collect();
                let strides_tuple = pyo3::types::PyTuple::new(py, &strides)?;
                dict.set_item("strides", strides_tuple)?;
            }
            ArrayData::I8(arr) => {
                dict.set_item("typestr", "i1")?;
                dict.set_item("data", (arr.as_ptr() as usize, false))?;
                let strides: Vec<isize> = arr
                    .strides()
                    .iter()
                    .map(|&s| s * std::mem::size_of::<i8>() as isize)
                    .collect();
                let strides_tuple = pyo3::types::PyTuple::new(py, &strides)?;
                dict.set_item("strides", strides_tuple)?;
            }
            ArrayData::I16(arr) => {
                dict.set_item("typestr", "<i2")?;
                dict.set_item("data", (arr.as_ptr() as usize, false))?;
                let strides: Vec<isize> = arr
                    .strides()
                    .iter()
                    .map(|&s| s * std::mem::size_of::<i16>() as isize)
                    .collect();
                let strides_tuple = pyo3::types::PyTuple::new(py, &strides)?;
                dict.set_item("strides", strides_tuple)?;
            }
            ArrayData::I32(arr) => {
                dict.set_item("typestr", "<i4")?;
                dict.set_item("data", (arr.as_ptr() as usize, false))?;
                let strides: Vec<isize> = arr
                    .strides()
                    .iter()
                    .map(|&s| s * std::mem::size_of::<i32>() as isize)
                    .collect();
                let strides_tuple = pyo3::types::PyTuple::new(py, &strides)?;
                dict.set_item("strides", strides_tuple)?;
            }
            ArrayData::I64(arr) => {
                dict.set_item("typestr", "<i8")?;
                dict.set_item("data", (arr.as_ptr() as usize, false))?;
                let strides: Vec<isize> = arr
                    .strides()
                    .iter()
                    .map(|&s| s * std::mem::size_of::<i64>() as isize)
                    .collect();
                let strides_tuple = pyo3::types::PyTuple::new(py, &strides)?;
                dict.set_item("strides", strides_tuple)?;
            }
            ArrayData::U8(arr) => {
                dict.set_item("typestr", "|u1")?;
                dict.set_item("data", (arr.as_ptr() as usize, false))?;
                let strides: Vec<isize> = arr
                    .strides()
                    .iter()
                    .map(|&s| s * std::mem::size_of::<u8>() as isize)
                    .collect();
                let strides_tuple = pyo3::types::PyTuple::new(py, &strides)?;
                dict.set_item("strides", strides_tuple)?;
            }
            ArrayData::U16(arr) => {
                dict.set_item("typestr", "<u2")?;
                dict.set_item("data", (arr.as_ptr() as usize, false))?;
                let strides: Vec<isize> = arr
                    .strides()
                    .iter()
                    .map(|&s| s * std::mem::size_of::<u16>() as isize)
                    .collect();
                let strides_tuple = pyo3::types::PyTuple::new(py, &strides)?;
                dict.set_item("strides", strides_tuple)?;
            }
            ArrayData::U32(arr) => {
                dict.set_item("typestr", "<u4")?;
                dict.set_item("data", (arr.as_ptr() as usize, false))?;
                let strides: Vec<isize> = arr
                    .strides()
                    .iter()
                    .map(|&s| s * std::mem::size_of::<u32>() as isize)
                    .collect();
                let strides_tuple = pyo3::types::PyTuple::new(py, &strides)?;
                dict.set_item("strides", strides_tuple)?;
            }
            ArrayData::U64(arr) => {
                dict.set_item("typestr", "<u8")?;
                dict.set_item("data", (arr.as_ptr() as usize, false))?;
                let strides: Vec<isize> = arr
                    .strides()
                    .iter()
                    .map(|&s| s * std::mem::size_of::<u64>() as isize)
                    .collect();
                let strides_tuple = pyo3::types::PyTuple::new(py, &strides)?;
                dict.set_item("strides", strides_tuple)?;
            }
            ArrayData::F32(arr) => {
                dict.set_item("typestr", "<f4")?;
                dict.set_item("data", (arr.as_ptr() as usize, false))?;
                let strides: Vec<isize> = arr
                    .strides()
                    .iter()
                    .map(|&s| s * std::mem::size_of::<f32>() as isize)
                    .collect();
                let strides_tuple = pyo3::types::PyTuple::new(py, &strides)?;
                dict.set_item("strides", strides_tuple)?;
            }
            ArrayData::F64(arr) => {
                dict.set_item("typestr", "<f8")?;
                dict.set_item("data", (arr.as_ptr() as usize, false))?;
                let strides: Vec<isize> = arr
                    .strides()
                    .iter()
                    .map(|&s| s * std::mem::size_of::<f64>() as isize)
                    .collect();
                let strides_tuple = pyo3::types::PyTuple::new(py, &strides)?;
                dict.set_item("strides", strides_tuple)?;
            }
            ArrayData::Complex64(arr) => {
                dict.set_item("typestr", "<c8")?;
                dict.set_item("data", (arr.as_ptr() as usize, false))?;
                let strides: Vec<isize> = arr
                    .strides()
                    .iter()
                    .map(|&s| s * std::mem::size_of::<num_complex::Complex32>() as isize)
                    .collect();
                let strides_tuple = pyo3::types::PyTuple::new(py, &strides)?;
                dict.set_item("strides", strides_tuple)?;
            }
            ArrayData::Complex128(arr) => {
                dict.set_item("typestr", "<c16")?;
                dict.set_item("data", (arr.as_ptr() as usize, false))?;
                let strides: Vec<isize> = arr
                    .strides()
                    .iter()
                    .map(|&s| s * std::mem::size_of::<num_complex::Complex64>() as isize)
                    .collect();
                let strides_tuple = pyo3::types::PyTuple::new(py, &strides)?;
                dict.set_item("strides", strides_tuple)?;
            }
            ArrayData::Pauli(_) | ArrayData::PauliString(_) => {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "Pauli and PauliString arrays are symbolic and have no NumPy dtype; use tolist() to extract the elements",
                ));
            }
        }

        // Set protocol version
        dict.set_item("version", 3)?;

        Ok(dict.into())
    }

    /// Implement indexed and slice assignment.
    fn __setitem__(
        mut slf: PyRefMut<'_, Self>,
        index: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        // PyO3 has already mutably borrowed `self` before entering this method, so
        // extracting the same Python object as an immutable Array would expose an
        // internal borrow error. Snapshot it while the mutable borrow is available.
        let value_snapshot = (slf.as_ptr() == value.as_ptr()).then(|| slf.copy());

        if let Ok(tuple) = index.cast::<PyTuple>() {
            let shape: Vec<usize> = slf.data.shape().to_vec();
            let index_ops = Self::parse_tuple_index(tuple, &shape)?;
            let selection = Self::resolve_selection(&index_ops, &shape)?;
            slf.apply_resolved_assignment(&selection, value, value_snapshot.as_ref())?;
            Ok(())
        } else if let Ok(slice) = index.cast::<PySlice>() {
            // Single slice: arr[start:stop:step] = value
            let shape: Vec<usize> = slf.data.shape().to_vec();
            if shape.len() != 1 {
                return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                    "Slice assignment only works on 1D arrays for now",
                ));
            }

            let (start, stop, step) = Self::parse_slice(slice, shape[0])?;

            if value_snapshot.is_some() {
                let index_ops = vec![IndexOp::Slice(Self::slice_indices(start, stop, step))];
                let selection = Self::resolve_selection(&index_ops, &shape)?;
                slf.apply_resolved_assignment(&selection, value, value_snapshot.as_ref())?;
            } else {
                // Apply 1D slice assignment (now supports arbitrary steps)
                slf.apply_1d_slice_assignment_with_step(start, stop, step, value)?;
            }
            Ok(())
        } else if let Ok(idx) = index.extract::<isize>() {
            // Integer indexing: arr[i] = value
            let shape = slf.data.shape();

            // Only 1D arrays support integer indexing with a single integer
            if shape.len() != 1 {
                return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                    "Single integer indexing assignment only works on 1D arrays (use tuple indexing for multi-dimensional arrays, e.g., arr[i, j] = value)",
                ));
            }

            // Normalize negative indices
            let size = shape[0] as isize;
            let normalized_idx = if idx < 0 { size + idx } else { idx };

            // Bounds checking
            if normalized_idx < 0 || normalized_idx >= size {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "Index {idx} is out of bounds for array of size {size}"
                )));
            }

            let idx_usize = normalized_idx as usize;

            // Assign the value based on array dtype
            match &mut slf.data {
                ArrayData::Bool(arr) => {
                    let val: bool = value.extract()?;
                    arr[idx_usize] = val;
                }
                ArrayData::I8(arr) => {
                    let val: i8 = value.extract()?;
                    arr[idx_usize] = val;
                }
                ArrayData::I16(arr) => {
                    let val: i16 = value.extract()?;
                    arr[idx_usize] = val;
                }
                ArrayData::I32(arr) => {
                    let val: i32 = value.extract()?;
                    arr[idx_usize] = val;
                }
                ArrayData::I64(arr) => {
                    let val: i64 = value.extract()?;
                    arr[idx_usize] = val;
                }
                ArrayData::U8(arr) => {
                    let val: u8 = value.extract()?;
                    arr[idx_usize] = val;
                }
                ArrayData::U16(arr) => {
                    let val: u16 = value.extract()?;
                    arr[idx_usize] = val;
                }
                ArrayData::U32(arr) => {
                    let val: u32 = value.extract()?;
                    arr[idx_usize] = val;
                }
                ArrayData::U64(arr) => {
                    let val: u64 = value.extract()?;
                    arr[idx_usize] = val;
                }
                ArrayData::F32(arr) => {
                    let val: f32 = value.extract()?;
                    arr[idx_usize] = val;
                }
                ArrayData::F64(arr) => {
                    let val: f64 = value.extract()?;
                    arr[idx_usize] = val;
                }
                ArrayData::Complex64(arr) => {
                    let val: Complex32 = value.extract()?;
                    arr[idx_usize] = val;
                }
                ArrayData::Complex128(arr) => {
                    let val: Complex64 = value.extract()?;
                    arr[idx_usize] = val;
                }
                ArrayData::Pauli(arr) => {
                    let val: crate::pauli_bindings::Pauli = value.extract()?;
                    arr[idx_usize] = val;
                }
                ArrayData::PauliString(arr) => {
                    let val: crate::pauli_bindings::PauliString = value.extract()?;
                    arr[idx_usize] = val;
                }
            }
            Ok(())
        } else if index.extract::<PyRef<Array>>().is_ok()
            || index.cast::<PySequence>().is_ok()
            || index.hasattr("__array_interface__")?
        {
            let shape: Vec<usize> = slf.data.shape().to_vec();
            if shape.is_empty() {
                return Err(pyo3::exceptions::PyIndexError::new_err(
                    "Cannot index a zero-dimensional array",
                ));
            }
            let index_ops = vec![Self::parse_advanced_index(index, 0, &shape)?];
            let selection = Self::resolve_selection(&index_ops, &shape)?;
            slf.apply_resolved_assignment(&selection, value, value_snapshot.as_ref())
        } else {
            // Unsupported index type
            Err(pyo3::exceptions::PyTypeError::new_err(
                "Index must be an integer, slice, or tuple",
            ))
        }
    }

    /// Implement basic and whole-tuple advanced indexing reads.
    fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = index.py();

        if let Ok(tuple) = index.cast::<PyTuple>() {
            let shape = self.data.shape();
            let index_ops = Self::parse_tuple_index(tuple, shape)?;
            let selection = Self::resolve_selection(&index_ops, shape)?;
            let result = self.apply_resolved_selection(&selection)?;

            // If result is 0-dimensional (scalar), extract the value instead of returning Array
            if result.data.shape().is_empty() {
                return result.extract_scalar(py);
            }

            Ok(Py::new(py, result)?.into_any())
        } else if let Ok(slice) = index.cast::<PySlice>() {
            // Single slice: arr[start:stop:step]
            // Handle 1D slicing
            let shape = self.data.shape();
            if shape.len() != 1 {
                return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                    "Single-dimension slicing only works on 1D arrays for now",
                ));
            }

            let (start, stop, step) = Self::parse_slice(slice, shape[0])?;
            let slices = vec![(0, start, stop, step)];
            let result = self.apply_multidim_slicing(slices)?;
            Ok(Py::new(py, result)?.into_any())
        } else if let Ok(idx) = index.extract::<isize>() {
            // Integer indexing: arr[i]
            // For multi-dimensional arrays, this selects along the first axis (like NumPy)
            let shape = self.data.shape();

            // Normalize negative indices
            let size = shape[0] as isize;
            let normalized_idx = if idx < 0 { size + idx } else { idx };

            // Bounds checking
            if normalized_idx < 0 || normalized_idx >= size {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "Index {idx} is out of bounds for array of size {size}"
                )));
            }

            // Use the shared resolver for both scalar and sub-array results.
            let index_ops = vec![IndexOp::Integer(normalized_idx as usize)];
            let selection = Self::resolve_selection(&index_ops, shape)?;
            let result = self.apply_resolved_selection(&selection)?;

            // If result is 0-dimensional (scalar), extract the value instead of returning Array
            if result.data.shape().is_empty() {
                return result.extract_scalar(py);
            }

            Ok(Py::new(py, result)?.into_any())
        } else if index.extract::<PyRef<Array>>().is_ok()
            || index.cast::<PySequence>().is_ok()
            || index.hasattr("__array_interface__")?
        {
            let shape = self.data.shape();
            if shape.is_empty() {
                return Err(pyo3::exceptions::PyIndexError::new_err(
                    "Cannot index a zero-dimensional array",
                ));
            }
            let index_ops = vec![Self::parse_advanced_index(index, 0, shape)?];
            let selection = Self::resolve_selection(&index_ops, shape)?;
            let result = self.apply_resolved_selection(&selection)?;
            Ok(Py::new(py, result)?.into_any())
        } else {
            // Unsupported indexing type
            Err(pyo3::exceptions::PyTypeError::new_err(
                "Invalid index type - expected int, slice, tuple, or sequence",
            ))
        }
    }

    // ============================================================
    // Arithmetic operations (element-wise)
    // ============================================================

    /// Add two arrays element-wise: self + other
    fn __add__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.binary_op(other, py, |a, b| a + b, "add")
    }

    /// Subtract arrays element-wise: self - other
    fn __sub__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.binary_op(other, py, |a, b| a - b, "subtract")
    }

    /// Multiply: self * other
    /// If other is an Array, performs matrix multiplication.
    /// If other is a scalar, performs element-wise scaling.
    fn __mul__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if other.extract::<PyRef<Array>>().is_ok() {
            return self.matmul_impl(other, py);
        }
        self.binary_op(other, py, |a, b| a * b, "multiply")
    }

    /// The @ operator is not supported. Provide a helpful error directing
    /// users to * for matrix multiplication and .`elemwise_mul()` for
    /// element-wise multiplication.
    #[allow(clippy::unused_self)] // Python instance method
    fn __matmul__(&self, _other: &Bound<'_, PyAny>, _py: Python<'_>) -> PyResult<Py<PyAny>> {
        Err(pyo3::exceptions::PyTypeError::new_err(
            "The @ operator is not supported for PECOS Arrays. \
             Use * for matrix multiplication and .elemwise_mul() for element-wise multiplication.",
        ))
    }

    /// Element-wise multiplication of two arrays
    fn elemwise_mul(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.binary_op(other, py, |a, b| a * b, "multiply")
    }

    /// Divide arrays element-wise: self / other
    fn __truediv__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.binary_op(other, py, |a, b| a / b, "divide")
    }

    // Reverse operations (for when the left operand is a scalar)

    /// Reverse add: other + self
    fn __radd__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        // Addition is commutative, so radd is the same as add
        self.__add__(other, py)
    }

    /// Reverse subtract: other - self
    fn __rsub__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.binary_op_reverse(other, py, |a, b| a - b, "subtract")
    }

    /// Reverse multiply: other * self
    /// If other is an Array, performs matrix multiplication (other * self).
    /// If other is a scalar, performs element-wise scaling.
    fn __rmul__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Ok(other_arr) = other.extract::<PyRef<Array>>() {
            return other_arr.matmul_impl_inner(self, py);
        }
        // Scalar multiplication is commutative
        self.binary_op(other, py, |a, b| a * b, "multiply")
    }

    /// Reverse divide: other / self
    fn __rtruediv__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.binary_op_reverse(other, py, |a, b| a / b, "divide")
    }

    /// Power: self ** other
    fn __pow__(
        &self,
        other: &Bound<'_, PyAny>,
        _modulo: Option<&Bound<'_, PyAny>>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        self.binary_op(other, py, f64::powf, "power")
    }

    /// Reverse power: other ** self
    fn __rpow__(
        &self,
        other: &Bound<'_, PyAny>,
        _modulo: Option<&Bound<'_, PyAny>>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        self.binary_op_reverse(other, py, f64::powf, "power")
    }

    /// Absolute value: abs(self)
    fn __abs__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        use num_complex::ComplexFloat;

        match &self.data {
            ArrayData::Bool(_) => Err(pyo3::exceptions::PyTypeError::new_err(
                "abs() operation not supported on boolean arrays",
            )),
            ArrayData::F64(arr) => {
                let result = arr.abs();
                Ok(Py::new(
                    py,
                    Array {
                        data: ArrayData::F64(result),
                    },
                )?
                .into_any())
            }
            ArrayData::F32(arr) => {
                // Convert to f64 for consistency
                let result = arr.mapv(|v| f64::from(v.abs()));
                Ok(Py::new(
                    py,
                    Array {
                        data: ArrayData::F64(result),
                    },
                )?
                .into_any())
            }
            ArrayData::I8(arr) => {
                let result = arr.mapv(|v| f64::from(v.abs()));
                Ok(Py::new(
                    py,
                    Array {
                        data: ArrayData::F64(result),
                    },
                )?
                .into_any())
            }
            ArrayData::I16(arr) => {
                let result = arr.mapv(|v| f64::from(v.abs()));
                Ok(Py::new(
                    py,
                    Array {
                        data: ArrayData::F64(result),
                    },
                )?
                .into_any())
            }
            ArrayData::I32(arr) => {
                let result = arr.mapv(|v| f64::from(v.abs()));
                Ok(Py::new(
                    py,
                    Array {
                        data: ArrayData::F64(result),
                    },
                )?
                .into_any())
            }
            ArrayData::I64(arr) => {
                #[allow(clippy::cast_precision_loss)]
                let result = arr.mapv(|v| v.abs() as f64);
                Ok(Py::new(
                    py,
                    Array {
                        data: ArrayData::F64(result),
                    },
                )?
                .into_any())
            }
            ArrayData::U8(arr) => {
                let result = arr.mapv(f64::from);
                Ok(Py::new(
                    py,
                    Array {
                        data: ArrayData::F64(result),
                    },
                )?
                .into_any())
            }
            ArrayData::U16(arr) => {
                let result = arr.mapv(f64::from);
                Ok(Py::new(
                    py,
                    Array {
                        data: ArrayData::F64(result),
                    },
                )?
                .into_any())
            }
            ArrayData::U32(arr) => {
                let result = arr.mapv(f64::from);
                Ok(Py::new(
                    py,
                    Array {
                        data: ArrayData::F64(result),
                    },
                )?
                .into_any())
            }
            ArrayData::U64(arr) => {
                #[allow(clippy::cast_precision_loss)]
                let result = arr.mapv(|v| v as f64);
                Ok(Py::new(
                    py,
                    Array {
                        data: ArrayData::F64(result),
                    },
                )?
                .into_any())
            }
            ArrayData::Complex64(arr) => {
                let result = arr.mapv(|v| f64::from(v.abs()));
                Ok(Py::new(
                    py,
                    Array {
                        data: ArrayData::F64(result),
                    },
                )?
                .into_any())
            }
            ArrayData::Complex128(arr) => {
                let result = arr.mapv(num_complex::ComplexFloat::abs);
                Ok(Py::new(
                    py,
                    Array {
                        data: ArrayData::F64(result),
                    },
                )?
                .into_any())
            }
            ArrayData::Pauli(_) => Err(pyo3::exceptions::PyTypeError::new_err(
                "abs() operation not supported on Pauli arrays",
            )),
            ArrayData::PauliString(_) => Err(pyo3::exceptions::PyTypeError::new_err(
                "abs() operation not supported on PauliString arrays",
            )),
        }
    }

    /// Unary negation: -self
    fn __neg__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let result = match &self.data {
            ArrayData::F64(arr) => Array {
                data: ArrayData::F64(arr.mapv(|x| -x)),
            },
            ArrayData::F32(arr) => Array {
                data: ArrayData::F32(arr.mapv(|x| -x)),
            },
            ArrayData::I64(arr) => Array {
                data: ArrayData::I64(arr.mapv(|x| -x)),
            },
            ArrayData::I32(arr) => Array {
                data: ArrayData::I32(arr.mapv(|x| -x)),
            },
            ArrayData::I16(arr) => Array {
                data: ArrayData::I16(arr.mapv(|x| -x)),
            },
            ArrayData::I8(arr) => Array {
                data: ArrayData::I8(arr.mapv(|x| -x)),
            },
            ArrayData::Complex64(arr) => Array {
                data: ArrayData::Complex64(arr.mapv(|x| -x)),
            },
            ArrayData::Complex128(arr) => Array {
                data: ArrayData::Complex128(arr.mapv(|x| -x)),
            },
            _ => {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "Negation not supported for this dtype",
                ));
            }
        };
        Ok(Py::new(py, result)?.into_any())
    }

    /// Complex conjugate of the array.
    /// For complex types, conjugates each element. For real types, returns a copy.
    fn conj(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let result = match &self.data {
            ArrayData::Complex64(arr) => Array {
                data: ArrayData::Complex64(arr.mapv(|x| x.conj())),
            },
            ArrayData::Complex128(arr) => Array {
                data: ArrayData::Complex128(arr.mapv(|x| x.conj())),
            },
            // conj is identity for real types
            _ => self.copy(),
        };
        Ok(Py::new(py, result)?.into_any())
    }

    /// Transpose of the array (reverses axes).
    #[getter]
    #[allow(non_snake_case)]
    fn T(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let result = match &self.data {
            ArrayData::Bool(arr) => Array {
                data: ArrayData::Bool(arr.t().to_owned()),
            },
            ArrayData::I8(arr) => Array {
                data: ArrayData::I8(arr.t().to_owned()),
            },
            ArrayData::I16(arr) => Array {
                data: ArrayData::I16(arr.t().to_owned()),
            },
            ArrayData::I32(arr) => Array {
                data: ArrayData::I32(arr.t().to_owned()),
            },
            ArrayData::I64(arr) => Array {
                data: ArrayData::I64(arr.t().to_owned()),
            },
            ArrayData::U8(arr) => Array {
                data: ArrayData::U8(arr.t().to_owned()),
            },
            ArrayData::U16(arr) => Array {
                data: ArrayData::U16(arr.t().to_owned()),
            },
            ArrayData::U32(arr) => Array {
                data: ArrayData::U32(arr.t().to_owned()),
            },
            ArrayData::U64(arr) => Array {
                data: ArrayData::U64(arr.t().to_owned()),
            },
            ArrayData::F32(arr) => Array {
                data: ArrayData::F32(arr.t().to_owned()),
            },
            ArrayData::F64(arr) => Array {
                data: ArrayData::F64(arr.t().to_owned()),
            },
            ArrayData::Complex64(arr) => Array {
                data: ArrayData::Complex64(arr.t().to_owned()),
            },
            ArrayData::Complex128(arr) => Array {
                data: ArrayData::Complex128(arr.t().to_owned()),
            },
            ArrayData::Pauli(arr) => Array {
                data: ArrayData::Pauli(arr.t().to_owned()),
            },
            ArrayData::PauliString(arr) => Array {
                data: ArrayData::PauliString(arr.t().to_owned()),
            },
        };
        Ok(Py::new(py, result)?.into_any())
    }

    /// Matrix multiply (like numpy's dot for 2D arrays)
    fn dot(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.matmul_impl(other, py)
    }

    /// Kronecker product: self & other
    fn __and__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let other_arr = other.extract::<PyRef<Array>>()?;
        self.kron_impl(&other_arr, py)
    }

    /// Reverse Kronecker product: other & self
    fn __rand__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let other_arr = other.extract::<PyRef<Array>>()?;
        other_arr.kron_impl(self, py)
    }

    /// Greater than: self > other
    fn __gt__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.comparison_op(
            other,
            py,
            |a, b| if a > b { 1.0 } else { 0.0 },
            "greater than",
        )
    }

    /// Greater than or equal: self >= other
    fn __ge__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.comparison_op(
            other,
            py,
            |a, b| if a >= b { 1.0 } else { 0.0 },
            "greater than or equal",
        )
    }

    /// Less than: self < other
    fn __lt__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.comparison_op(other, py, |a, b| if a < b { 1.0 } else { 0.0 }, "less than")
    }

    /// Less than or equal: self <= other
    fn __le__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.comparison_op(
            other,
            py,
            |a, b| if a <= b { 1.0 } else { 0.0 },
            "less than or equal",
        )
    }

    /// Equal: self == other
    /// Supports element-wise equality for all dtypes including Complex128 arrays
    #[allow(clippy::float_cmp)]
    fn __eq__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        // Try Array-vs-Array comparison first (handles complex)
        if let Ok(other_arr) = other.extract::<PyRef<Array>>() {
            return self.eq_array(&other_arr, py, false);
        }
        self.comparison_op(other, py, |a, b| if a == b { 1.0 } else { 0.0 }, "equal")
    }

    /// Not equal: self != other
    #[allow(clippy::float_cmp)]
    fn __ne__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Ok(other_arr) = other.extract::<PyRef<Array>>() {
            return self.eq_array(&other_arr, py, true);
        }
        self.comparison_op(
            other,
            py,
            |a, b| if a == b { 0.0 } else { 1.0 },
            "not equal",
        )
    }
}

impl Array {
    /// Convert array to a different dtype
    /// This is a pure Rust implementation that does NOT use `NumPy` internally
    pub fn astype(&self, target_dtype: DType) -> PyResult<Self> {
        use num_complex::Complex;

        // If already the target dtype, just clone
        if self.data.dtype() == target_dtype {
            return Ok(Self {
                data: self.data.clone(),
            });
        }

        self.validate_cast(target_dtype)?;

        Ok(match &self.data {
            ArrayData::Bool(arr) => match target_dtype {
                DType::Bool => Self {
                    data: ArrayData::Bool(arr.clone()),
                },
                DType::I8 => Self {
                    data: ArrayData::I8(arr.mapv(i8::from)),
                },
                DType::I16 => Self {
                    data: ArrayData::I16(arr.mapv(i16::from)),
                },
                DType::I32 => Self {
                    data: ArrayData::I32(arr.mapv(i32::from)),
                },
                DType::I64 => Self {
                    data: ArrayData::I64(arr.mapv(i64::from)),
                },
                DType::U8 => Self {
                    data: ArrayData::U8(arr.mapv(u8::from)),
                },
                DType::U16 => Self {
                    data: ArrayData::U16(arr.mapv(u16::from)),
                },
                DType::U32 => Self {
                    data: ArrayData::U32(arr.mapv(u32::from)),
                },
                DType::U64 => Self {
                    data: ArrayData::U64(arr.mapv(u64::from)),
                },
                DType::F32 => Self {
                    data: ArrayData::F32(arr.mapv(|x| if x { 1.0f32 } else { 0.0f32 })),
                },
                DType::F64 => Self {
                    data: ArrayData::F64(arr.mapv(|x| if x { 1.0f64 } else { 0.0f64 })),
                },
                DType::Complex64 => Self {
                    data: ArrayData::Complex64(
                        arr.mapv(|x| Complex::new(if x { 1.0f32 } else { 0.0f32 }, 0.0f32)),
                    ),
                },
                DType::Complex128 => Self {
                    data: ArrayData::Complex128(
                        arr.mapv(|x| Complex::new(if x { 1.0f64 } else { 0.0f64 }, 0.0f64)),
                    ),
                },
                DType::Pauli => panic!("Cannot convert to Pauli type"),
                DType::PauliString => panic!("Cannot convert to PauliString type"),
            },
            ArrayData::I8(arr) => match target_dtype {
                DType::Bool => Self {
                    data: ArrayData::Bool(arr.mapv(|x| x != 0)),
                },
                DType::I8 => Self {
                    data: ArrayData::I8(arr.clone()),
                },
                DType::I16 => Self {
                    data: ArrayData::I16(arr.mapv(i16::from)),
                },
                DType::I32 => Self {
                    data: ArrayData::I32(arr.mapv(i32::from)),
                },
                DType::I64 => Self {
                    data: ArrayData::I64(arr.mapv(i64::from)),
                },
                DType::U8 => Self {
                    data: ArrayData::U8(arr.mapv(|x| x as u8)),
                },
                DType::U16 => Self {
                    data: ArrayData::U16(arr.mapv(|x| x as u16)),
                },
                DType::U32 => Self {
                    data: ArrayData::U32(arr.mapv(|x| x as u32)),
                },
                DType::U64 => Self {
                    data: ArrayData::U64(arr.mapv(|x| x as u64)),
                },
                DType::F32 => Self {
                    data: ArrayData::F32(arr.mapv(f32::from)),
                },
                DType::F64 => Self {
                    data: ArrayData::F64(arr.mapv(f64::from)),
                },
                DType::Complex64 => Self {
                    data: ArrayData::Complex64(arr.mapv(|x| Complex::new(f32::from(x), 0.0f32))),
                },
                DType::Complex128 => Self {
                    data: ArrayData::Complex128(arr.mapv(|x| Complex::new(f64::from(x), 0.0f64))),
                },
                DType::Pauli => panic!("Cannot convert to Pauli type"),
                DType::PauliString => panic!("Cannot convert to PauliString type"),
            },
            ArrayData::I16(arr) => match target_dtype {
                DType::Bool => Self {
                    data: ArrayData::Bool(arr.mapv(|x| x != 0)),
                },
                DType::I8 => Self {
                    data: ArrayData::I8(arr.mapv(|x| x as i8)),
                },
                DType::I16 => Self {
                    data: ArrayData::I16(arr.clone()),
                },
                DType::I32 => Self {
                    data: ArrayData::I32(arr.mapv(i32::from)),
                },
                DType::I64 => Self {
                    data: ArrayData::I64(arr.mapv(i64::from)),
                },
                DType::U8 => Self {
                    data: ArrayData::U8(arr.mapv(|x| x as u8)),
                },
                DType::U16 => Self {
                    data: ArrayData::U16(arr.mapv(|x| x as u16)),
                },
                DType::U32 => Self {
                    data: ArrayData::U32(arr.mapv(|x| x as u32)),
                },
                DType::U64 => Self {
                    data: ArrayData::U64(arr.mapv(|x| x as u64)),
                },
                DType::F32 => Self {
                    data: ArrayData::F32(arr.mapv(f32::from)),
                },
                DType::F64 => Self {
                    data: ArrayData::F64(arr.mapv(f64::from)),
                },
                DType::Complex64 => Self {
                    data: ArrayData::Complex64(arr.mapv(|x| Complex::new(f32::from(x), 0.0f32))),
                },
                DType::Complex128 => Self {
                    data: ArrayData::Complex128(arr.mapv(|x| Complex::new(f64::from(x), 0.0f64))),
                },
                DType::Pauli => panic!("Cannot convert to Pauli type"),
                DType::PauliString => panic!("Cannot convert to PauliString type"),
            },
            ArrayData::I32(arr) => match target_dtype {
                DType::Bool => Self {
                    data: ArrayData::Bool(arr.mapv(|x| x != 0)),
                },
                DType::I8 => Self {
                    data: ArrayData::I8(arr.mapv(|x| x as i8)),
                },
                DType::I16 => Self {
                    data: ArrayData::I16(arr.mapv(|x| x as i16)),
                },
                DType::I32 => Self {
                    data: ArrayData::I32(arr.clone()),
                },
                DType::I64 => Self {
                    data: ArrayData::I64(arr.mapv(i64::from)),
                },
                DType::U8 => Self {
                    data: ArrayData::U8(arr.mapv(|x| x as u8)),
                },
                DType::U16 => Self {
                    data: ArrayData::U16(arr.mapv(|x| x as u16)),
                },
                DType::U32 => Self {
                    data: ArrayData::U32(arr.mapv(|x| x as u32)),
                },
                DType::U64 => Self {
                    data: ArrayData::U64(arr.mapv(|x| x as u64)),
                },
                DType::F32 => Self {
                    data: ArrayData::F32(arr.mapv(|x| x as f32)),
                },
                DType::F64 => Self {
                    data: ArrayData::F64(arr.mapv(f64::from)),
                },
                DType::Complex64 => Self {
                    data: ArrayData::Complex64(arr.mapv(|x| Complex::new(x as f32, 0.0f32))),
                },
                DType::Complex128 => Self {
                    data: ArrayData::Complex128(arr.mapv(|x| Complex::new(f64::from(x), 0.0f64))),
                },
                DType::Pauli => panic!("Cannot convert to Pauli type"),
                DType::PauliString => panic!("Cannot convert to PauliString type"),
            },
            ArrayData::I64(arr) => match target_dtype {
                DType::Bool => Self {
                    data: ArrayData::Bool(arr.mapv(|x| x != 0)),
                },
                DType::I8 => Self {
                    data: ArrayData::I8(arr.mapv(|x| x as i8)),
                },
                DType::I16 => Self {
                    data: ArrayData::I16(arr.mapv(|x| x as i16)),
                },
                DType::I32 => Self {
                    data: ArrayData::I32(arr.mapv(|x| x as i32)),
                },
                DType::I64 => Self {
                    data: ArrayData::I64(arr.clone()),
                },
                DType::U8 => Self {
                    data: ArrayData::U8(arr.mapv(|x| x as u8)),
                },
                DType::U16 => Self {
                    data: ArrayData::U16(arr.mapv(|x| x as u16)),
                },
                DType::U32 => Self {
                    data: ArrayData::U32(arr.mapv(|x| x as u32)),
                },
                DType::U64 => Self {
                    data: ArrayData::U64(arr.mapv(|x| x as u64)),
                },
                DType::F32 => Self {
                    data: ArrayData::F32(arr.mapv(|x| x as f32)),
                },
                DType::F64 => Self {
                    data: ArrayData::F64(arr.mapv(|x| x as f64)),
                },
                DType::Complex64 => Self {
                    data: ArrayData::Complex64(arr.mapv(|x| Complex::new(x as f32, 0.0f32))),
                },
                DType::Complex128 => Self {
                    data: ArrayData::Complex128(arr.mapv(|x| Complex::new(x as f64, 0.0f64))),
                },
                DType::Pauli => panic!("Cannot convert to Pauli type"),
                DType::PauliString => panic!("Cannot convert to PauliString type"),
            },
            ArrayData::U8(arr) => match target_dtype {
                DType::Bool => Self {
                    data: ArrayData::Bool(arr.mapv(|x| x != 0)),
                },
                DType::I8 => Self {
                    data: ArrayData::I8(arr.mapv(|x| x as i8)),
                },
                DType::I16 => Self {
                    data: ArrayData::I16(arr.mapv(i16::from)),
                },
                DType::I32 => Self {
                    data: ArrayData::I32(arr.mapv(i32::from)),
                },
                DType::I64 => Self {
                    data: ArrayData::I64(arr.mapv(i64::from)),
                },
                DType::U8 => Self {
                    data: ArrayData::U8(arr.clone()),
                },
                DType::U16 => Self {
                    data: ArrayData::U16(arr.mapv(u16::from)),
                },
                DType::U32 => Self {
                    data: ArrayData::U32(arr.mapv(u32::from)),
                },
                DType::U64 => Self {
                    data: ArrayData::U64(arr.mapv(u64::from)),
                },
                DType::F32 => Self {
                    data: ArrayData::F32(arr.mapv(f32::from)),
                },
                DType::F64 => Self {
                    data: ArrayData::F64(arr.mapv(f64::from)),
                },
                DType::Complex64 => Self {
                    data: ArrayData::Complex64(arr.mapv(|x| Complex::new(f32::from(x), 0.0f32))),
                },
                DType::Complex128 => Self {
                    data: ArrayData::Complex128(arr.mapv(|x| Complex::new(f64::from(x), 0.0f64))),
                },
                DType::Pauli => panic!("Cannot convert to Pauli type"),
                DType::PauliString => panic!("Cannot convert to PauliString type"),
            },
            ArrayData::U16(arr) => match target_dtype {
                DType::Bool => Self {
                    data: ArrayData::Bool(arr.mapv(|x| x != 0)),
                },
                DType::I8 => Self {
                    data: ArrayData::I8(arr.mapv(|x| x as i8)),
                },
                DType::I16 => Self {
                    data: ArrayData::I16(arr.mapv(|x| x as i16)),
                },
                DType::I32 => Self {
                    data: ArrayData::I32(arr.mapv(i32::from)),
                },
                DType::I64 => Self {
                    data: ArrayData::I64(arr.mapv(i64::from)),
                },
                DType::U8 => Self {
                    data: ArrayData::U8(arr.mapv(|x| x as u8)),
                },
                DType::U16 => Self {
                    data: ArrayData::U16(arr.clone()),
                },
                DType::U32 => Self {
                    data: ArrayData::U32(arr.mapv(u32::from)),
                },
                DType::U64 => Self {
                    data: ArrayData::U64(arr.mapv(u64::from)),
                },
                DType::F32 => Self {
                    data: ArrayData::F32(arr.mapv(f32::from)),
                },
                DType::F64 => Self {
                    data: ArrayData::F64(arr.mapv(f64::from)),
                },
                DType::Complex64 => Self {
                    data: ArrayData::Complex64(arr.mapv(|x| Complex::new(f32::from(x), 0.0f32))),
                },
                DType::Complex128 => Self {
                    data: ArrayData::Complex128(arr.mapv(|x| Complex::new(f64::from(x), 0.0f64))),
                },
                DType::Pauli => panic!("Cannot convert to Pauli type"),
                DType::PauliString => panic!("Cannot convert to PauliString type"),
            },
            ArrayData::U32(arr) => match target_dtype {
                DType::Bool => Self {
                    data: ArrayData::Bool(arr.mapv(|x| x != 0)),
                },
                DType::I8 => Self {
                    data: ArrayData::I8(arr.mapv(|x| x as i8)),
                },
                DType::I16 => Self {
                    data: ArrayData::I16(arr.mapv(|x| x as i16)),
                },
                DType::I32 => Self {
                    data: ArrayData::I32(arr.mapv(|x| x as i32)),
                },
                DType::I64 => Self {
                    data: ArrayData::I64(arr.mapv(i64::from)),
                },
                DType::U8 => Self {
                    data: ArrayData::U8(arr.mapv(|x| x as u8)),
                },
                DType::U16 => Self {
                    data: ArrayData::U16(arr.mapv(|x| x as u16)),
                },
                DType::U32 => Self {
                    data: ArrayData::U32(arr.clone()),
                },
                DType::U64 => Self {
                    data: ArrayData::U64(arr.mapv(u64::from)),
                },
                DType::F32 => Self {
                    data: ArrayData::F32(arr.mapv(|x| x as f32)),
                },
                DType::F64 => Self {
                    data: ArrayData::F64(arr.mapv(f64::from)),
                },
                DType::Complex64 => Self {
                    data: ArrayData::Complex64(arr.mapv(|x| Complex::new(x as f32, 0.0f32))),
                },
                DType::Complex128 => Self {
                    data: ArrayData::Complex128(arr.mapv(|x| Complex::new(f64::from(x), 0.0f64))),
                },
                DType::Pauli => panic!("Cannot convert to Pauli type"),
                DType::PauliString => panic!("Cannot convert to PauliString type"),
            },
            ArrayData::U64(arr) => match target_dtype {
                DType::Bool => Self {
                    data: ArrayData::Bool(arr.mapv(|x| x != 0)),
                },
                DType::I8 => Self {
                    data: ArrayData::I8(arr.mapv(|x| x as i8)),
                },
                DType::I16 => Self {
                    data: ArrayData::I16(arr.mapv(|x| x as i16)),
                },
                DType::I32 => Self {
                    data: ArrayData::I32(arr.mapv(|x| x as i32)),
                },
                DType::I64 => Self {
                    data: ArrayData::I64(arr.mapv(|x| x as i64)),
                },
                DType::U8 => Self {
                    data: ArrayData::U8(arr.mapv(|x| x as u8)),
                },
                DType::U16 => Self {
                    data: ArrayData::U16(arr.mapv(|x| x as u16)),
                },
                DType::U32 => Self {
                    data: ArrayData::U32(arr.mapv(|x| x as u32)),
                },
                DType::U64 => Self {
                    data: ArrayData::U64(arr.clone()),
                },
                DType::F32 => Self {
                    data: ArrayData::F32(arr.mapv(|x| x as f32)),
                },
                DType::F64 => Self {
                    data: ArrayData::F64(arr.mapv(|x| x as f64)),
                },
                DType::Complex64 => Self {
                    data: ArrayData::Complex64(arr.mapv(|x| Complex::new(x as f32, 0.0f32))),
                },
                DType::Complex128 => Self {
                    data: ArrayData::Complex128(arr.mapv(|x| Complex::new(x as f64, 0.0f64))),
                },
                DType::Pauli => panic!("Cannot convert to Pauli type"),
                DType::PauliString => panic!("Cannot convert to PauliString type"),
            },
            ArrayData::F32(arr) => match target_dtype {
                DType::Bool => Self {
                    data: ArrayData::Bool(arr.mapv(|x| x != 0.0)),
                },
                DType::I8 => Self {
                    data: ArrayData::I8(arr.mapv(|x| x as i8)),
                },
                DType::I16 => Self {
                    data: ArrayData::I16(arr.mapv(|x| x as i16)),
                },
                DType::I32 => Self {
                    data: ArrayData::I32(arr.mapv(|x| x as i32)),
                },
                DType::I64 => Self {
                    data: ArrayData::I64(arr.mapv(|x| x as i64)),
                },
                DType::U8 => Self {
                    data: ArrayData::U8(arr.mapv(|x| x as u8)),
                },
                DType::U16 => Self {
                    data: ArrayData::U16(arr.mapv(|x| x as u16)),
                },
                DType::U32 => Self {
                    data: ArrayData::U32(arr.mapv(|x| x as u32)),
                },
                DType::U64 => Self {
                    data: ArrayData::U64(arr.mapv(|x| x as u64)),
                },
                DType::F32 => Self {
                    data: ArrayData::F32(arr.clone()),
                },
                DType::F64 => Self {
                    data: ArrayData::F64(arr.mapv(f64::from)),
                },
                DType::Complex64 => Self {
                    data: ArrayData::Complex64(arr.mapv(|x| Complex::new(x, 0.0f32))),
                },
                DType::Complex128 => Self {
                    data: ArrayData::Complex128(arr.mapv(|x| Complex::new(f64::from(x), 0.0f64))),
                },
                DType::Pauli => panic!("Cannot convert to Pauli type"),
                DType::PauliString => panic!("Cannot convert to PauliString type"),
            },
            ArrayData::F64(arr) => match target_dtype {
                DType::Bool => Self {
                    data: ArrayData::Bool(arr.mapv(|x| x != 0.0)),
                },
                DType::I8 => Self {
                    data: ArrayData::I8(arr.mapv(|x| x as i8)),
                },
                DType::I16 => Self {
                    data: ArrayData::I16(arr.mapv(|x| x as i16)),
                },
                DType::I32 => Self {
                    data: ArrayData::I32(arr.mapv(|x| x as i32)),
                },
                DType::I64 => Self {
                    data: ArrayData::I64(arr.mapv(|x| x as i64)),
                },
                DType::U8 => Self {
                    data: ArrayData::U8(arr.mapv(|x| x as u8)),
                },
                DType::U16 => Self {
                    data: ArrayData::U16(arr.mapv(|x| x as u16)),
                },
                DType::U32 => Self {
                    data: ArrayData::U32(arr.mapv(|x| x as u32)),
                },
                DType::U64 => Self {
                    data: ArrayData::U64(arr.mapv(|x| x as u64)),
                },
                DType::F32 => Self {
                    data: ArrayData::F32(arr.mapv(|x| x as f32)),
                },
                DType::F64 => Self {
                    data: ArrayData::F64(arr.clone()),
                },
                DType::Complex64 => Self {
                    data: ArrayData::Complex64(arr.mapv(|x| Complex::new(x as f32, 0.0f32))),
                },
                DType::Complex128 => Self {
                    data: ArrayData::Complex128(arr.mapv(|x| Complex::new(x, 0.0f64))),
                },
                DType::Pauli => panic!("Cannot convert to Pauli type"),
                DType::PauliString => panic!("Cannot convert to PauliString type"),
            },
            ArrayData::Complex64(arr) => match target_dtype {
                DType::Bool => Self {
                    data: ArrayData::Bool(arr.mapv(|x| x.re != 0.0)),
                },
                DType::I8 => Self {
                    data: ArrayData::I8(arr.mapv(|x| x.re as i8)),
                },
                DType::I16 => Self {
                    data: ArrayData::I16(arr.mapv(|x| x.re as i16)),
                },
                DType::I32 => Self {
                    data: ArrayData::I32(arr.mapv(|x| x.re as i32)),
                },
                DType::I64 => Self {
                    data: ArrayData::I64(arr.mapv(|x| x.re as i64)),
                },
                DType::U8 => Self {
                    data: ArrayData::U8(arr.mapv(|x| x.re as u8)),
                },
                DType::U16 => Self {
                    data: ArrayData::U16(arr.mapv(|x| x.re as u16)),
                },
                DType::U32 => Self {
                    data: ArrayData::U32(arr.mapv(|x| x.re as u32)),
                },
                DType::U64 => Self {
                    data: ArrayData::U64(arr.mapv(|x| x.re as u64)),
                },
                DType::F32 => Self {
                    data: ArrayData::F32(arr.mapv(|x| x.re)),
                },
                DType::F64 => Self {
                    data: ArrayData::F64(arr.mapv(|x| f64::from(x.re))),
                },
                DType::Complex64 => Self {
                    data: ArrayData::Complex64(arr.clone()),
                },
                DType::Complex128 => Self {
                    data: ArrayData::Complex128(
                        arr.mapv(|x| Complex::new(f64::from(x.re), f64::from(x.im))),
                    ),
                },
                DType::Pauli => panic!("Cannot convert to Pauli type"),
                DType::PauliString => panic!("Cannot convert to PauliString type"),
            },
            ArrayData::Complex128(arr) => match target_dtype {
                DType::Bool => Self {
                    data: ArrayData::Bool(arr.mapv(|x| x.re != 0.0)),
                },
                DType::I8 => Self {
                    data: ArrayData::I8(arr.mapv(|x| x.re as i8)),
                },
                DType::I16 => Self {
                    data: ArrayData::I16(arr.mapv(|x| x.re as i16)),
                },
                DType::I32 => Self {
                    data: ArrayData::I32(arr.mapv(|x| x.re as i32)),
                },
                DType::I64 => Self {
                    data: ArrayData::I64(arr.mapv(|x| x.re as i64)),
                },
                DType::U8 => Self {
                    data: ArrayData::U8(arr.mapv(|x| x.re as u8)),
                },
                DType::U16 => Self {
                    data: ArrayData::U16(arr.mapv(|x| x.re as u16)),
                },
                DType::U32 => Self {
                    data: ArrayData::U32(arr.mapv(|x| x.re as u32)),
                },
                DType::U64 => Self {
                    data: ArrayData::U64(arr.mapv(|x| x.re as u64)),
                },
                DType::F32 => Self {
                    data: ArrayData::F32(arr.mapv(|x| x.re as f32)),
                },
                DType::F64 => Self {
                    data: ArrayData::F64(arr.mapv(|x| x.re)),
                },
                DType::Complex64 => Self {
                    data: ArrayData::Complex64(
                        arr.mapv(|x| Complex::new(x.re as f32, x.im as f32)),
                    ),
                },
                DType::Complex128 => Self {
                    data: ArrayData::Complex128(arr.clone()),
                },
                DType::Pauli => panic!("Cannot convert to Pauli type"),
                DType::PauliString => panic!("Cannot convert to PauliString type"),
            },
            ArrayData::Pauli(arr) => match target_dtype {
                DType::Pauli => Self {
                    data: ArrayData::Pauli(arr.clone()),
                },
                _ => panic!("Cannot convert Pauli array to numeric type"),
            },
            ArrayData::PauliString(arr) => match target_dtype {
                DType::PauliString => Self {
                    data: ArrayData::PauliString(arr.clone()),
                },
                _ => panic!("Cannot convert PauliString array to numeric type"),
            },
        })
    }

    /// `NumPy` truth-value semantics, shared by `Array.__bool__` and the
    /// `dtypes.bool_` constructor: exactly one element yields that element's
    /// truth; empty and multi-element arrays are ambiguous and raise with
    /// `NumPy`'s error messages.
    pub(crate) fn truth_value(&self) -> PyResult<bool> {
        let truth_values = self.data.to_bool_array();
        match truth_values.len() {
            0 => Err(pyo3::exceptions::PyValueError::new_err(
                "The truth value of an empty array is ambiguous. Use `array.size > 0` to check that an array is not empty.",
            )),
            1 => Ok(truth_values
                .first()
                .copied()
                .expect("length-1 array has a first element")),
            _ => Err(pyo3::exceptions::PyValueError::new_err(
                "The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()",
            )),
        }
    }

    fn array_view_to_list<'py, T, U, F>(
        array: ArrayViewD<'_, T>,
        py: Python<'py>,
        scalar_to_native: &F,
    ) -> PyResult<Py<PyAny>>
    where
        U: IntoPyObject<'py>,
        F: Fn(&T) -> U,
    {
        if array.ndim() == 0 {
            let value = array.first().ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err(
                    "zero-dimensional array unexpectedly contained no scalar",
                )
            })?;
            return scalar_to_native(value).into_py_any(py);
        }

        if array.ndim() == 1 {
            return Ok(PyList::new(py, array.iter().map(scalar_to_native))?
                .into_any()
                .unbind());
        }

        let items = array
            .outer_iter()
            .map(|subarray| Self::array_view_to_list(subarray.into_dyn(), py, scalar_to_native))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyList::new(py, items)?.into_any().unbind())
    }

    fn array_view_to_object_list<T, F>(
        array: ArrayViewD<'_, T>,
        py: Python<'_>,
        scalar_to_object: &F,
    ) -> PyResult<Py<PyAny>>
    where
        F: Fn(&T, Python<'_>) -> PyResult<Py<PyAny>>,
    {
        if array.ndim() == 0 {
            let value = array.first().ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err(
                    "zero-dimensional array unexpectedly contained no scalar",
                )
            })?;
            return scalar_to_object(value, py);
        }

        if array.ndim() == 1 {
            let items = array
                .iter()
                .map(|value| scalar_to_object(value, py))
                .collect::<PyResult<Vec<_>>>()?;
            return Ok(PyList::new(py, items)?.into_any().unbind());
        }

        let items = array
            .outer_iter()
            .map(|subarray| {
                Self::array_view_to_object_list(subarray.into_dyn(), py, scalar_to_object)
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyList::new(py, items)?.into_any().unbind())
    }

    fn slice_indices(start: isize, stop: isize, step: isize) -> Vec<usize> {
        let mut indices = Vec::new();
        let mut index = start;
        while (step > 0 && index < stop) || (step < 0 && index > stop) {
            indices.push(index as usize);
            index += step;
        }
        indices
    }

    fn normalize_advanced_index(index: i128, axis: usize, axis_len: usize) -> PyResult<usize> {
        let axis_len_i128 = axis_len as i128;
        let resolved = if index < 0 {
            axis_len_i128.checked_add(index)
        } else {
            Some(index)
        };
        resolved
            .filter(|&value| value >= 0 && value < axis_len_i128)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| {
                pyo3::exceptions::PyIndexError::new_err(format!(
                    "index {index} is out of bounds for axis {axis} of length {axis_len}"
                ))
            })
    }

    fn integer_index_array(
        values: &ArrayData,
        axis: usize,
        axis_len: usize,
    ) -> PyResult<ArrayD<usize>> {
        macro_rules! normalize_signed {
            ($array:expr) => {{
                let normalized = $array
                    .iter()
                    .map(|&index| Self::normalize_advanced_index(i128::from(index), axis, axis_len))
                    .collect::<PyResult<Vec<_>>>()?;
                ArrayD::from_shape_vec($array.raw_dim(), normalized).map_err(|error| {
                    pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "internal error resolving integer index array: {error}"
                    ))
                })
            }};
        }

        match values {
            ArrayData::I8(array) => normalize_signed!(array),
            ArrayData::I16(array) => normalize_signed!(array),
            ArrayData::I32(array) => normalize_signed!(array),
            ArrayData::I64(array) => normalize_signed!(array),
            ArrayData::U8(array) => normalize_signed!(array),
            ArrayData::U16(array) => normalize_signed!(array),
            ArrayData::U32(array) => normalize_signed!(array),
            ArrayData::U64(array) => normalize_signed!(array),
            _ => Err(pyo3::exceptions::PyTypeError::new_err(
                "advanced indices must have integer or bool dtype",
            )),
        }
    }

    fn boolean_mask_index(
        mask: &ArrayD<bool>,
        axis: usize,
        source_shape: &[usize],
    ) -> PyResult<IndexOp> {
        if mask.ndim() == 0 {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "zero-dimensional boolean indices are not supported",
            ));
        }
        let end_axis = axis
            .checked_add(mask.ndim())
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("too many indices for array"))?;
        if end_axis > source_shape.len() || mask.shape() != &source_shape[axis..end_axis] {
            if mask.ndim() == 1 && axis < source_shape.len() {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "Boolean mask length {} does not match axis {axis} length {}",
                    mask.len(),
                    source_shape[axis]
                )));
            }
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "boolean mask shape {:?} does not match indexed axes {:?}",
                mask.shape(),
                source_shape.get(axis..end_axis).unwrap_or(&[])
            )));
        }

        let selected_count = mask.iter().filter(|&&selected| selected).count();
        let mut coordinates = (0..mask.ndim())
            .map(|_| Vec::with_capacity(selected_count))
            .collect::<Vec<_>>();
        if mask.ndim() == 1 {
            for (coordinate, &selected) in mask.iter().enumerate() {
                if selected {
                    coordinates[0].push(coordinate);
                }
            }
        } else {
            let mut mask_strides = vec![1usize; mask.ndim()];
            for axis in (0..mask.ndim() - 1).rev() {
                mask_strides[axis] = mask_strides[axis + 1] * mask.shape()[axis + 1];
            }
            for (linear_index, &selected) in mask.iter().enumerate() {
                if !selected {
                    continue;
                }
                let mut remainder = linear_index;
                for (axis_coordinates, &stride) in coordinates.iter_mut().zip(&mask_strides) {
                    axis_coordinates.push(remainder / stride);
                    remainder %= stride;
                }
            }
        }
        let arrays = coordinates
            .into_iter()
            .map(|values| {
                ArrayD::from_shape_vec(IxDyn(&[selected_count]), values).map_err(|error| {
                    pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "internal error resolving boolean mask: {error}"
                    ))
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(IndexOp::Advanced(arrays))
    }

    fn collect_sequence_indices(
        value: &Bound<'_, PyAny>,
        depth: usize,
        shape: &[usize],
        all_bool: &mut bool,
        bool_values: &mut Vec<bool>,
        integer_values: &mut Vec<i128>,
    ) -> PyResult<()> {
        if depth < shape.len() {
            if let Ok(list) = value.cast::<PyList>() {
                if list.len() != shape[depth] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "advanced index sequences must have a rectangular shape",
                    ));
                }
                for item in list.iter() {
                    Self::collect_sequence_indices(
                        &item,
                        depth + 1,
                        shape,
                        all_bool,
                        bool_values,
                        integer_values,
                    )?;
                }
                return Ok(());
            }
            if let Ok(tuple) = value.cast::<PyTuple>() {
                if tuple.len() != shape[depth] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "advanced index sequences must have a rectangular shape",
                    ));
                }
                for item in tuple.iter() {
                    Self::collect_sequence_indices(
                        &item,
                        depth + 1,
                        shape,
                        all_bool,
                        bool_values,
                        integer_values,
                    )?;
                }
                return Ok(());
            }
            let sequence = value.cast::<PySequence>().map_err(|_| {
                pyo3::exceptions::PyValueError::new_err(
                    "advanced index sequences must have a rectangular shape",
                )
            })?;
            if sequence.len()? != shape[depth] {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "advanced index sequences must have a rectangular shape",
                ));
            }
            for position in 0..shape[depth] {
                Self::collect_sequence_indices(
                    &sequence.get_item(position)?,
                    depth + 1,
                    shape,
                    all_bool,
                    bool_values,
                    integer_values,
                )?;
            }
            return Ok(());
        }

        if value.cast::<PySequence>().is_ok() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "advanced index sequences must have a rectangular shape",
            ));
        }
        if value.is_instance_of::<PyBool>() {
            let bool_value = value.extract::<bool>()?;
            bool_values.push(bool_value);
            integer_values.push(i128::from(bool_value));
            return Ok(());
        }

        *all_bool = false;
        let indexed = if value.is_exact_instance_of::<PyInt>() {
            value.clone()
        } else {
            value.call_method0("__index__").map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(
                    "advanced indices must contain only integers or only booleans",
                )
            })?
        };
        let integer = if let Ok(signed) = indexed.extract::<i64>() {
            i128::from(signed)
        } else if let Ok(unsigned) = indexed.extract::<u64>() {
            i128::from(unsigned)
        } else {
            return Err(pyo3::exceptions::PyOverflowError::new_err(
                "advanced index is outside the supported integer range",
            ));
        };
        integer_values.push(integer);
        Ok(())
    }

    /// Parse one integer-array or boolean-mask component of an index tuple.
    fn parse_flat_builtin_index_list(
        list: &Bound<'_, PyList>,
        axis: usize,
        source_shape: &[usize],
    ) -> PyResult<Option<IndexOp>> {
        let len = list.len();
        let Some(first) = list.iter().next() else {
            return Ok(Some(IndexOp::Advanced(vec![
                ArrayD::from_shape_vec(IxDyn(&[0]), Vec::new()).map_err(|error| {
                    pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "internal error constructing empty index: {error}"
                    ))
                })?,
            ])));
        };

        if first.is_exact_instance_of::<PyBool>() {
            let mut values = Vec::with_capacity(len);
            for item in list.iter() {
                if !item.is_exact_instance_of::<PyBool>() {
                    return Ok(None);
                }
                values.push(item.extract::<bool>()?);
            }
            let mask = ArrayD::from_shape_vec(IxDyn(&[len]), values).map_err(|error| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "internal error constructing boolean index: {error}"
                ))
            })?;
            return Self::boolean_mask_index(&mask, axis, source_shape).map(Some);
        }

        if first.is_exact_instance_of::<PyInt>() {
            let mut values = Vec::with_capacity(len);
            for item in list.iter() {
                if !item.is_exact_instance_of::<PyInt>() {
                    return Ok(None);
                }
                let value = if let Ok(signed) = item.extract::<i64>() {
                    i128::from(signed)
                } else if let Ok(unsigned) = item.extract::<u64>() {
                    i128::from(unsigned)
                } else {
                    return Ok(None);
                };
                values.push(Self::normalize_advanced_index(
                    value,
                    axis,
                    source_shape[axis],
                )?);
            }
            return Ok(Some(IndexOp::Advanced(vec![
                ArrayD::from_shape_vec(IxDyn(&[len]), values).map_err(|error| {
                    pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "internal error constructing integer index: {error}"
                    ))
                })?,
            ])));
        }

        Ok(None)
    }

    fn parse_advanced_index(
        index: &Bound<'_, PyAny>,
        axis: usize,
        source_shape: &[usize],
    ) -> PyResult<IndexOp> {
        if let Ok(array) = index.extract::<PyRef<Array>>() {
            return match &array.data {
                ArrayData::Bool(mask) => Self::boolean_mask_index(mask, axis, source_shape),
                data => Ok(IndexOp::Advanced(vec![Self::integer_index_array(
                    data,
                    axis,
                    source_shape[axis],
                )?])),
            };
        }

        if index.hasattr("__array_interface__")? {
            let array = Self::from_python_value(index, None)?;
            return match &array.data {
                ArrayData::Bool(mask) => Self::boolean_mask_index(mask, axis, source_shape),
                data => Ok(IndexOp::Advanced(vec![Self::integer_index_array(
                    data,
                    axis,
                    source_shape[axis],
                )?])),
            };
        }

        if let Ok(list) = index.cast::<PyList>()
            && let Some(parsed) = Self::parse_flat_builtin_index_list(list, axis, source_shape)?
        {
            return Ok(parsed);
        }

        let shape = Self::infer_shape(index)?;
        let mut all_bool = true;
        let mut bool_values = Vec::new();
        let mut integer_values = Vec::new();
        Self::collect_sequence_indices(
            index,
            0,
            &shape,
            &mut all_bool,
            &mut bool_values,
            &mut integer_values,
        )?;
        if all_bool && !integer_values.is_empty() {
            let mask = ArrayD::from_shape_vec(IxDyn(&shape), bool_values).map_err(|error| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "invalid boolean mask shape: {error}"
                ))
            })?;
            return Self::boolean_mask_index(&mask, axis, source_shape);
        }

        let normalized = integer_values
            .into_iter()
            .map(|value| Self::normalize_advanced_index(value, axis, source_shape[axis]))
            .collect::<PyResult<Vec<_>>>()?;
        let array = ArrayD::from_shape_vec(IxDyn(&shape), normalized).map_err(|error| {
            pyo3::exceptions::PyValueError::new_err(format!("invalid integer index shape: {error}"))
        })?;
        Ok(IndexOp::Advanced(vec![array]))
    }

    /// Parse a tuple index into basic and advanced components against source axes.
    fn parse_tuple_index(tuple: &Bound<'_, PyTuple>, shape: &[usize]) -> PyResult<Vec<IndexOp>> {
        let mut index_ops = Vec::with_capacity(tuple.len());
        let mut source_axis = 0;
        for item in tuple.iter() {
            if item.is_instance_of::<PyEllipsis>() {
                return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                    "Ellipsis indexing is not supported",
                ));
            }
            if item.is_none() {
                return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                    "newaxis indexing is not supported",
                ));
            }
            if source_axis >= shape.len() {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "Too many indices for array: array is {}-dimensional",
                    shape.len()
                )));
            }

            let operation = if let Ok(slice) = item.cast::<PySlice>() {
                let (start, stop, step) = Self::parse_slice(slice, shape[source_axis])?;
                IndexOp::Slice(Self::slice_indices(start, stop, step))
            } else if let Ok(idx) = item.extract::<isize>() {
                IndexOp::Integer(Self::normalize_advanced_index(
                    idx as i128,
                    source_axis,
                    shape[source_axis],
                )?)
            } else if item.extract::<PyRef<Array>>().is_ok()
                || item.cast::<PySequence>().is_ok()
                || item.hasattr("__array_interface__")?
            {
                Self::parse_advanced_index(&item, source_axis, shape)?
            } else {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "indices must be integers, slices, integer arrays, or boolean masks",
                ));
            };

            source_axis += match &operation {
                IndexOp::Integer(_) | IndexOp::Slice(_) => 1,
                IndexOp::Advanced(arrays) => arrays.len(),
            };
            if source_axis > shape.len() {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "Too many indices for array: array is {}-dimensional",
                    shape.len()
                )));
            }
            index_ops.push(operation);
        }

        Ok(index_ops)
    }

    fn parse_reshape_shape(shape: &Bound<'_, PyTuple>) -> PyResult<Vec<isize>> {
        if shape.is_empty() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "reshape() takes at least one shape argument",
            ));
        }

        let dimensions: Vec<Bound<'_, PyAny>> = if shape.len() == 1 {
            let first = shape.get_item(0)?;
            if let Ok(sequence) = first.cast::<PySequence>() {
                (0..sequence.len()?)
                    .map(|index| sequence.get_item(index))
                    .collect::<PyResult<_>>()?
            } else {
                vec![first]
            }
        } else {
            shape.iter().collect()
        };

        dimensions
            .into_iter()
            .map(|dimension| {
                if dimension.is_instance_of::<PyBool>() {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "shape dimensions must be integers",
                    ));
                }
                dimension.extract::<isize>().map_err(|_| {
                    pyo3::exceptions::PyTypeError::new_err("shape dimensions must be integers")
                })
            })
            .collect()
    }

    fn reshape_shape_string(shape: &[isize]) -> String {
        match shape {
            [] => "()".to_string(),
            [dimension] => format!("({dimension},)"),
            dimensions => format!(
                "({})",
                dimensions
                    .iter()
                    .map(isize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }

    fn reshape_size_error(size: usize, shape: &[isize]) -> PyErr {
        pyo3::exceptions::PyValueError::new_err(format!(
            "cannot reshape array of size {size} into requested shape {}",
            Self::reshape_shape_string(shape)
        ))
    }

    fn resolve_reshape_shape(size: usize, requested: &[isize]) -> PyResult<Vec<usize>> {
        let mut inferred_axis = None;
        let mut known_size = 1_usize;

        for (axis, &dimension) in requested.iter().enumerate() {
            match dimension {
                -1 => {
                    if inferred_axis.replace(axis).is_some() {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "can only specify one unknown dimension",
                        ));
                    }
                }
                dimension if dimension < 0 => {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "negative dimensions are not allowed",
                    ));
                }
                dimension => {
                    let dimension = usize::try_from(dimension)
                        .map_err(|_| Self::reshape_size_error(size, requested))?;
                    known_size = known_size
                        .checked_mul(dimension)
                        .ok_or_else(|| Self::reshape_size_error(size, requested))?;
                }
            }
        }

        let inferred_size = if inferred_axis.is_some() {
            if known_size == 0 || !size.is_multiple_of(known_size) {
                return Err(Self::reshape_size_error(size, requested));
            }
            Some(size / known_size)
        } else {
            if known_size != size {
                return Err(Self::reshape_size_error(size, requested));
            }
            None
        };

        requested
            .iter()
            .enumerate()
            .map(|(axis, &dimension)| {
                if inferred_axis == Some(axis) {
                    inferred_size.ok_or_else(|| Self::reshape_size_error(size, requested))
                } else {
                    usize::try_from(dimension)
                        .map_err(|_| Self::reshape_size_error(size, requested))
                }
            })
            .collect()
    }

    pub(crate) fn reshape_to_shape(&self, shape: &[usize]) -> PyResult<Self> {
        macro_rules! reshape_array {
            ($array:expr, $variant:ident) => {{
                let reshaped = $array
                    .as_standard_layout()
                    .into_owned()
                    .into_shape_with_order(IxDyn(shape))
                    .map_err(|error| {
                        pyo3::exceptions::PyRuntimeError::new_err(format!(
                            "internal error reshaping array: {error}"
                        ))
                    })?;
                Ok(Self {
                    data: ArrayData::$variant(reshaped),
                })
            }};
        }

        match &self.data {
            ArrayData::Bool(array) => reshape_array!(array, Bool),
            ArrayData::I8(array) => reshape_array!(array, I8),
            ArrayData::I16(array) => reshape_array!(array, I16),
            ArrayData::I32(array) => reshape_array!(array, I32),
            ArrayData::I64(array) => reshape_array!(array, I64),
            ArrayData::U8(array) => reshape_array!(array, U8),
            ArrayData::U16(array) => reshape_array!(array, U16),
            ArrayData::U32(array) => reshape_array!(array, U32),
            ArrayData::U64(array) => reshape_array!(array, U64),
            ArrayData::F32(array) => reshape_array!(array, F32),
            ArrayData::F64(array) => reshape_array!(array, F64),
            ArrayData::Complex64(array) => reshape_array!(array, Complex64),
            ArrayData::Complex128(array) => reshape_array!(array, Complex128),
            ArrayData::Pauli(array) => reshape_array!(array, Pauli),
            ArrayData::PauliString(array) => reshape_array!(array, PauliString),
        }
    }

    fn validate_cast(&self, target_dtype: DType) -> PyResult<()> {
        if matches!(target_dtype, DType::Pauli | DType::PauliString)
            || matches!(self.data, ArrayData::Pauli(_) | ArrayData::PauliString(_))
        {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "cannot convert {} array to {}",
                self.data.dtype().to_numpy_str(),
                target_dtype.to_numpy_str()
            )));
        }

        let integer_range = |dtype| match dtype {
            DType::Bool => Some((0, 1)),
            DType::I8 => Some((i128::from(i8::MIN), i128::from(i8::MAX))),
            DType::I16 => Some((i128::from(i16::MIN), i128::from(i16::MAX))),
            DType::I32 => Some((i128::from(i32::MIN), i128::from(i32::MAX))),
            DType::I64 => Some((i128::from(i64::MIN), i128::from(i64::MAX))),
            DType::U8 => Some((0, i128::from(u8::MAX))),
            DType::U16 => Some((0, i128::from(u16::MAX))),
            DType::U32 => Some((0, i128::from(u32::MAX))),
            DType::U64 => Some((0, i128::from(u64::MAX))),
            DType::F32
            | DType::F64
            | DType::Complex64
            | DType::Complex128
            | DType::Pauli
            | DType::PauliString => None,
        };
        if let (Some((source_minimum, source_maximum)), Some((target_minimum, target_maximum))) = (
            integer_range(self.data.dtype()),
            integer_range(target_dtype),
        ) && source_minimum >= target_minimum
            && source_maximum <= target_maximum
        {
            return Ok(());
        }

        let Some((minimum, maximum_exclusive)) = (match target_dtype {
            DType::I8 => Some((i128::from(i8::MIN), i128::from(i8::MAX) + 1)),
            DType::I16 => Some((i128::from(i16::MIN), i128::from(i16::MAX) + 1)),
            DType::I32 => Some((i128::from(i32::MIN), i128::from(i32::MAX) + 1)),
            DType::I64 => Some((i128::from(i64::MIN), i128::from(i64::MAX) + 1)),
            DType::U8 => Some((0, i128::from(u8::MAX) + 1)),
            DType::U16 => Some((0, i128::from(u16::MAX) + 1)),
            DType::U32 => Some((0, i128::from(u32::MAX) + 1)),
            DType::U64 => Some((0, i128::from(u64::MAX) + 1)),
            _ => None,
        }) else {
            return Ok(());
        };

        let out_of_range = |value: &dyn std::fmt::Display| {
            pyo3::exceptions::PyOverflowError::new_err(format!(
                "value {value} is out of range for {}",
                target_dtype.to_numpy_str()
            ))
        };

        macro_rules! validate_signed {
            ($array:expr) => {
                for &value in $array {
                    let value = i128::from(value);
                    if value < minimum || value >= maximum_exclusive {
                        return Err(out_of_range(&value));
                    }
                }
            };
        }
        macro_rules! validate_unsigned {
            ($array:expr) => {
                for &value in $array {
                    let value = i128::from(value);
                    if value < minimum || value >= maximum_exclusive {
                        return Err(out_of_range(&value));
                    }
                }
            };
        }
        macro_rules! validate_float {
            ($array:expr, $value:expr) => {{
                let minimum = minimum as f64;
                let maximum_exclusive = maximum_exclusive as f64;
                for &item in $array {
                    let value = $value(item);
                    if !value.is_finite() || value < minimum || value >= maximum_exclusive {
                        return Err(out_of_range(&value));
                    }
                }
            }};
        }

        match &self.data {
            ArrayData::Bool(_) => {}
            ArrayData::I8(array) => validate_signed!(array),
            ArrayData::I16(array) => validate_signed!(array),
            ArrayData::I32(array) => validate_signed!(array),
            ArrayData::I64(array) => validate_signed!(array),
            ArrayData::U8(array) => validate_unsigned!(array),
            ArrayData::U16(array) => validate_unsigned!(array),
            ArrayData::U32(array) => validate_unsigned!(array),
            ArrayData::U64(array) => validate_unsigned!(array),
            ArrayData::F32(array) => validate_float!(array, |value: f32| f64::from(value)),
            ArrayData::F64(array) => validate_float!(array, |value: f64| value),
            ArrayData::Complex64(array) => {
                validate_float!(array, |value: num_complex::Complex<f32>| f64::from(
                    value.re
                ));
            }
            ArrayData::Complex128(array) => {
                validate_float!(array, |value: num_complex::Complex<f64>| value.re);
            }
            ArrayData::Pauli(_) | ArrayData::PauliString(_) => unreachable!("validated above"),
        }
        Ok(())
    }

    /// Normalize a possibly-negative axis index and bounds-check it.
    fn normalize_axis(axis: isize, ndim: usize) -> PyResult<Option<usize>> {
        if ndim == 0 && matches!(axis, -1 | 0) {
            return Ok(None);
        }
        let normalized = if axis < 0 { ndim as isize + axis } else { axis };
        if normalized < 0 || normalized as usize >= ndim {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "axis {axis} is out of bounds for array of dimension {ndim}"
            )));
        }
        Ok(Some(normalized as usize))
    }

    /// Create a new `Array` from `ArrayData`
    pub fn new(data: ArrayData) -> Self {
        Self { data }
    }

    /// Create an Array from Python value (`NumPy` array or sequence)
    pub fn from_python_value(
        data: &Bound<'_, PyAny>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        use pyo3::types::PySequence;

        let resolved = dtype.map(resolve_dtype).transpose()?;

        // First check if it's already an Array object
        if let Ok(arr) = data.extract::<PyRef<Array>>() {
            Self::check_dimensions(0, arr.data.shape().len())?;
            // If dtype is specified and different, convert; otherwise just copy
            if let Some(dtype) = resolved {
                return arr.astype(dtype);
            }
            return Ok(arr.copy());
        }

        // Then try an array-interface provider directly. Once an object advertises the
        // protocol, preserve any precise dtype/buffer error instead of masking it as a
        // generic non-array input error.
        if let Some(shape) = Self::interface_shape(data)? {
            Self::check_dimensions(0, shape.len())?;
            let array = Self::try_from_numpy(data)?;
            if let Some(dtype) = resolved {
                return array.astype(dtype);
            }
            return Ok(array);
        }

        // Finally try Python sequence (list/tuple) - parse using pure Rust
        if let Ok(_seq) = data.cast::<PySequence>() {
            return Self::from_nested_sequence(data, resolved);
        }

        Err(pyo3::exceptions::PyTypeError::new_err(
            "Input must be a numpy array, Array, or Python sequence (list/tuple)",
        ))
    }

    /// Extend native ingestion with the sequence-element scalar conversion rules.
    pub(crate) fn from_python_array_or_scalar(
        data: &Bound<'_, PyAny>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if data.is_instance_of::<Array>()
            || data.cast::<PySequence>().is_ok()
            || Self::interface_shape(data)?.is_some_and(|shape| !shape.is_empty())
        {
            return Self::from_python_value(data, dtype);
        }
        let singleton = PyList::new(data.py(), [data])?;
        Self::from_python_value(singleton.as_any(), dtype)?.reshape_to_shape(&[])
    }

    /// Normalize an `array_equal` operand through the native array ingestion paths.
    pub(crate) fn from_array_equal_value(data: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(array) = data.extract::<PyRef<Array>>() {
            return Ok(array.copy());
        }
        if data.hasattr("__array_interface__")? && Self::array_interface_typestr(data)? == "|O" {
            // NumPy stores custom Pauli values in object arrays, which cannot use
            // the raw numeric buffer ingester. Expose those Python objects to the
            // existing sequence parser without changing general Array ingestion.
            let objects = data.call_method0("tolist")?;
            if objects.cast::<PySequence>().is_ok() {
                return Self::from_nested_sequence(&objects, None);
            }
            let singleton = PyList::new(data.py(), [objects])?;
            return Self::from_nested_sequence(&singleton, None)?.reshape_to_shape(&[]);
        }
        Self::from_python_value(data, None)
    }

    /// Convert `DType` to `ElemType`
    fn dtype_to_elemtype(dtype: DType) -> PyResult<ElemType> {
        use crate::dtypes::DType;

        match dtype {
            DType::Bool => Ok(ElemType::Bool),
            DType::I8 => Ok(ElemType::I8),
            DType::I16 => Ok(ElemType::I16),
            DType::I32 => Ok(ElemType::I32),
            DType::I64 => Ok(ElemType::I64),
            DType::U8 => Ok(ElemType::U8),
            DType::U16 => Ok(ElemType::U16),
            DType::U32 => Ok(ElemType::U32),
            DType::U64 => Ok(ElemType::U64),
            DType::F32 => Ok(ElemType::F32),
            DType::F64 => Ok(ElemType::F64),
            DType::Complex64 => Ok(ElemType::Complex64),
            DType::Complex128 => Ok(ElemType::Complex128),
            DType::Pauli => Ok(ElemType::Pauli),
            DType::PauliString => Ok(ElemType::PauliString),
        }
    }

    /// Visit rectangular builtin lists, dispatching once per leaf row.
    /// The first branch supplies the shape; every row is checked while collecting.
    fn visit_builtin_list_rows(
        data: &Bound<'_, PyList>,
        shape: &[usize],
        collect: &mut impl FnMut(&Bound<'_, PyList>) -> Option<()>,
    ) -> Option<()> {
        let (&len, child_shape) = shape.split_first()?;
        if data.len() != len {
            return None;
        }
        if child_shape.is_empty() {
            return collect(data);
        }
        for item in data.iter() {
            let row = item.cast_exact::<PyList>().ok()?;
            Self::visit_builtin_list_rows(row, child_shape, collect)?;
        }
        Some(())
    }

    /// Build homogeneous builtin lists of any supported depth in one typed pass.
    /// Unsupported shapes, leaves and conversions fall back without invoking Python protocols.
    fn try_from_builtin_list(data: &Bound<'_, PyList>, dtype: Option<DType>) -> Option<Self> {
        // Inspect only the first branch, not all leaves. Exact lists exclude
        // subclasses whose sequence or array protocols may have side effects.
        let mut shape = Vec::new();
        let mut first = data.clone().into_any();
        while let Ok(row) = first.cast_exact::<PyList>() {
            if shape.len() == MAX_ARRAY_DIMENSIONS {
                return None;
            }
            shape.push(row.len());
            // An empty row declines here; the general path owns empty shapes.
            first = row.iter().next()?;
        }
        let len = shape
            .iter()
            .try_fold(1_usize, |len, &dim| len.checked_mul(dim))?;
        let shape_view = IxDyn(&shape);

        // The pass touches only exact builtin objects, so no Python code runs and,
        // with the GIL held (abi3 on CPython 3.12+, where the cyclic GC runs only at
        // the eval breaker), no list can change between the shape scan and the copy.
        // Every row is length-checked against `shape`, so each buffer below holds
        // exactly `len` values when the pass completes.
        let storage = if first.is_exact_instance_of::<PyBool>() {
            if dtype.is_some_and(|dtype| dtype != DType::Bool) {
                return None;
            }
            let mut values = Vec::new();
            values.try_reserve_exact(len).ok()?;
            Self::visit_builtin_list_rows(data, &shape, &mut |row| {
                for item in row.iter() {
                    values.push(item.cast_exact::<PyBool>().ok()?.is_true());
                }
                Some(())
            })?;
            ArrayData::Bool(
                ArrayD::from_shape_vec(shape_view, values)
                    .expect("every collected row matched the inferred shape"),
            )
        } else if first.is_exact_instance_of::<PyInt>() {
            if dtype.is_some_and(|dtype| !matches!(dtype, DType::I64 | DType::U64)) {
                return None;
            }
            // Promotion state spans all rows, exactly as for a flat list.
            let mut signed = Vec::new();
            signed.try_reserve_exact(len).ok()?;
            let mut unsigned = None::<Vec<u64>>;
            Self::visit_builtin_list_rows(data, &shape, &mut |row| {
                for item in row.iter() {
                    let integer = item.cast_exact::<PyInt>().ok()?;
                    if let Ok(value) = integer.extract::<i64>() {
                        if let Some(values) = &mut unsigned {
                            values.push(u64::try_from(value).ok()?);
                        } else {
                            signed.push(value);
                        }
                    } else {
                        let value = integer.extract::<u64>().ok()?;
                        let values = if let Some(values) = &mut unsigned {
                            values
                        } else {
                            if signed.iter().any(|&value| value < 0) {
                                return None;
                            }
                            let mut values = Vec::new();
                            values.try_reserve_exact(len).ok()?;
                            values.extend(signed.drain(..).map(|value| value as u64));
                            unsigned.insert(values)
                        };
                        values.push(value);
                    }
                }
                Some(())
            })?;
            if let Some(values) = unsigned {
                if dtype.is_some_and(|dtype| dtype != DType::U64) {
                    return None;
                }
                ArrayData::U64(
                    ArrayD::from_shape_vec(shape_view, values)
                        .expect("every collected row matched the inferred shape"),
                )
            } else if dtype == Some(DType::U64) {
                // Every value fits i64; a requested u64 takes them when none is negative.
                let values = signed
                    .into_iter()
                    .map(u64::try_from)
                    .collect::<Result<Vec<_>, _>>()
                    .ok()?;
                ArrayData::U64(
                    ArrayD::from_shape_vec(shape_view, values)
                        .expect("every collected row matched the inferred shape"),
                )
            } else {
                ArrayData::I64(
                    ArrayD::from_shape_vec(shape_view, signed)
                        .expect("every collected row matched the inferred shape"),
                )
            }
        } else if first.is_exact_instance_of::<PyFloat>() {
            if dtype.is_some_and(|dtype| dtype != DType::F64) {
                return None;
            }
            let mut values = Vec::new();
            values.try_reserve_exact(len).ok()?;
            Self::visit_builtin_list_rows(data, &shape, &mut |row| {
                for item in row.iter() {
                    values.push(item.cast_exact::<PyFloat>().ok()?.value());
                }
                Some(())
            })?;
            ArrayData::F64(
                ArrayD::from_shape_vec(shape_view, values)
                    .expect("every collected row matched the inferred shape"),
            )
        } else {
            return None;
        };
        Some(Self { data: storage })
    }

    /// Parse nested Python sequences into an array using native storage.
    fn from_nested_sequence(data: &Bound<'_, PyAny>, dtype: Option<DType>) -> PyResult<Self> {
        if let Ok(list) = data.cast_exact::<PyList>()
            && let Some(array) = Self::try_from_builtin_list(list, dtype)
        {
            return Ok(array);
        }

        // Determine shape and element type
        let shape = Self::infer_shape(data)?;
        let ndim = shape.len();

        if ndim == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Cannot create array from empty sequence",
            ));
        }

        // Parse dtype if provided, otherwise auto-detect
        let elem_type = if let Some(dt) = dtype {
            Self::dtype_to_elemtype(dt)?
        } else {
            // Use Int64 as default for auto-detection, will promote to float/complex if needed
            ElemType::I64
        };

        // Flatten and collect all elements
        let mut bufs = FlatBuffers::new(elem_type);
        Self::flatten_sequence(data, &mut bufs, dtype.is_some(), 0, &shape)?;
        if dtype.is_none() && !bufs.has_values() {
            bufs.elem_type = ElemType::F64;
        }
        let elem_type = bufs.elem_type;

        // Create ndarray with the inferred shape
        match elem_type {
            ElemType::Bool => {
                let arr = ArrayD::from_shape_vec(shape, bufs.bools).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                })?;
                Ok(Self {
                    data: ArrayData::Bool(arr),
                })
            }
            ElemType::I8 => {
                let flat_i8: Vec<i8> = bufs
                    .i64s
                    .into_iter()
                    .map(|value| {
                        i8::try_from(value).map_err(|_| {
                            pyo3::exceptions::PyOverflowError::new_err(format!(
                                "value {value} is out of range for int8"
                            ))
                        })
                    })
                    .collect::<PyResult<_>>()?;
                let arr = ArrayD::from_shape_vec(shape, flat_i8).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                })?;
                Ok(Self {
                    data: ArrayData::I8(arr),
                })
            }
            ElemType::I16 => {
                let flat_i16: Vec<i16> = bufs
                    .i64s
                    .into_iter()
                    .map(|value| {
                        i16::try_from(value).map_err(|_| {
                            pyo3::exceptions::PyOverflowError::new_err(format!(
                                "value {value} is out of range for int16"
                            ))
                        })
                    })
                    .collect::<PyResult<_>>()?;
                let arr = ArrayD::from_shape_vec(shape, flat_i16).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                })?;
                Ok(Self {
                    data: ArrayData::I16(arr),
                })
            }
            ElemType::I32 => {
                let flat_i32: Vec<i32> = bufs
                    .i64s
                    .into_iter()
                    .map(|value| {
                        i32::try_from(value).map_err(|_| {
                            pyo3::exceptions::PyOverflowError::new_err(format!(
                                "value {value} is out of range for int32"
                            ))
                        })
                    })
                    .collect::<PyResult<_>>()?;
                let arr = ArrayD::from_shape_vec(shape, flat_i32).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                })?;
                Ok(Self {
                    data: ArrayData::I32(arr),
                })
            }
            ElemType::I64 => {
                let arr = ArrayD::from_shape_vec(shape, bufs.i64s).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                })?;
                Ok(Self {
                    data: ArrayData::I64(arr),
                })
            }
            ElemType::U8 => {
                let flat_u8: Vec<u8> = bufs
                    .u64s
                    .into_iter()
                    .map(|value| {
                        u8::try_from(value).map_err(|_| {
                            pyo3::exceptions::PyOverflowError::new_err(format!(
                                "value {value} is out of range for uint8"
                            ))
                        })
                    })
                    .collect::<PyResult<_>>()?;
                let arr = ArrayD::from_shape_vec(shape, flat_u8).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                })?;
                Ok(Self {
                    data: ArrayData::U8(arr),
                })
            }
            ElemType::U16 => {
                let flat_u16: Vec<u16> = bufs
                    .u64s
                    .into_iter()
                    .map(|value| {
                        u16::try_from(value).map_err(|_| {
                            pyo3::exceptions::PyOverflowError::new_err(format!(
                                "value {value} is out of range for uint16"
                            ))
                        })
                    })
                    .collect::<PyResult<_>>()?;
                let arr = ArrayD::from_shape_vec(shape, flat_u16).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                })?;
                Ok(Self {
                    data: ArrayData::U16(arr),
                })
            }
            ElemType::U32 => {
                let flat_u32: Vec<u32> = bufs
                    .u64s
                    .into_iter()
                    .map(|value| {
                        u32::try_from(value).map_err(|_| {
                            pyo3::exceptions::PyOverflowError::new_err(format!(
                                "value {value} is out of range for uint32"
                            ))
                        })
                    })
                    .collect::<PyResult<_>>()?;
                let arr = ArrayD::from_shape_vec(shape, flat_u32).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                })?;
                Ok(Self {
                    data: ArrayData::U32(arr),
                })
            }
            ElemType::U64 => {
                let arr = ArrayD::from_shape_vec(shape, bufs.u64s).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                })?;
                Ok(Self {
                    data: ArrayData::U64(arr),
                })
            }
            ElemType::F32 => {
                // Convert f64 to f32
                let flat_f32: Vec<f32> = bufs.f64s.iter().map(|&x| x as f32).collect();
                let arr = ArrayD::from_shape_vec(shape, flat_f32).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                })?;
                Ok(Self {
                    data: ArrayData::F32(arr),
                })
            }
            ElemType::F64 => {
                let arr = ArrayD::from_shape_vec(shape, bufs.f64s).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                })?;
                Ok(Self {
                    data: ArrayData::F64(arr),
                })
            }
            ElemType::Complex64 => {
                // Convert Complex<f64> to Complex<f32>
                let flat_c64: Vec<num_complex::Complex<f32>> = bufs
                    .complexes
                    .iter()
                    .map(|&c| num_complex::Complex::new(c.re as f32, c.im as f32))
                    .collect();
                let arr = ArrayD::from_shape_vec(shape, flat_c64).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                })?;
                Ok(Self {
                    data: ArrayData::Complex64(arr),
                })
            }
            ElemType::Complex128 => {
                let arr = ArrayD::from_shape_vec(shape, bufs.complexes).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                })?;
                Ok(Self {
                    data: ArrayData::Complex128(arr),
                })
            }
            ElemType::Pauli => {
                let arr = ArrayD::from_shape_vec(shape, bufs.paulis).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                })?;
                Ok(Self {
                    data: ArrayData::Pauli(arr),
                })
            }
            ElemType::PauliString => {
                let arr = ArrayD::from_shape_vec(shape, bufs.paulistrings).map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                })?;
                Ok(Self {
                    data: ArrayData::PauliString(arr),
                })
            }
        }
    }

    fn check_dimensions(depth: usize, ndim: usize) -> PyResult<()> {
        if depth > MAX_ARRAY_DIMENSIONS || ndim > MAX_ARRAY_DIMENSIONS - depth {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "array nesting exceeds the limit of {MAX_ARRAY_DIMENSIONS} dimensions; use a shallower sequence"
            )));
        }
        Ok(())
    }

    fn is_builtin_leaf(data: &Bound<'_, PyAny>) -> bool {
        data.is_exact_instance_of::<PyBool>()
            || data.is_exact_instance_of::<PyInt>()
            || data.is_exact_instance_of::<PyFloat>()
            || data.is_exact_instance_of::<PyComplex>()
    }

    fn read_interface<'py>(data: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match data.getattr("__array_interface__") {
            Ok(interface) => Ok(Some(interface.cast_into::<PyDict>()?)),
            Err(error) if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(data.py()) => {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    fn shape_from_interface(interface: &Bound<'_, PyDict>) -> PyResult<Vec<usize>> {
        interface
            .get_item("shape")?
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("Missing 'shape' in __array_interface__")
            })?
            .extract()
    }

    /// Read shape metadata without copying or accessing the advertised buffer.
    pub(crate) fn interface_shape(data: &Bound<'_, PyAny>) -> PyResult<Option<Vec<usize>>> {
        Self::read_interface(data)?
            .as_ref()
            .map(Self::shape_from_interface)
            .transpose()
    }

    fn validate_ingest_shape(actual: &[usize], expected: &[usize]) -> PyResult<()> {
        if actual != expected {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "inhomogeneous shape: expected {expected:?}, got {actual:?}; use rectangular sequences with stable shapes"
            )));
        }
        Ok(())
    }

    /// Infer and validate every dimension before flattening a nested sequence.
    fn infer_shape(data: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        Self::infer_shape_at_depth(data, 0)
    }

    fn infer_shape_at_depth(data: &Bound<'_, PyAny>, depth: usize) -> PyResult<Vec<usize>> {
        Self::check_dimensions(depth, 0)?;
        if Self::is_builtin_leaf(data) {
            return Ok(Vec::new());
        }
        if data.is_instance_of::<pyo3::types::PyString>() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Arrays cannot contain string objects. Use Pauli objects instead of strings for Pauli symbols.",
            ));
        }
        if let Ok(array) = data.extract::<PyRef<Array>>() {
            Self::check_dimensions(depth, array.data.shape().len())?;
            return Ok(array.data.shape().to_vec());
        }
        if let Some(interface) = Self::read_interface(data)? {
            let shape = Self::shape_from_interface(&interface)?;
            Self::check_dimensions(depth, shape.len())?;
            if !shape.is_empty() {
                let typestr = Self::typestr_from_interface(&interface)?;
                if Self::native_buffer_dtype(&typestr).is_some() {
                    return Ok(shape);
                }
                Self::require_buffer_sequence(data, &typestr)?;
                return Self::infer_sequence_shape(data, depth);
            }
            if !data.is_instance_of::<pyo3::types::PyBytes>() {
                return Ok(shape);
            }
        }
        if data.cast::<PySequence>().is_ok() {
            return Self::infer_sequence_shape(data, depth);
        }
        Self::check_dimensions(depth, 0)?;
        Ok(Vec::new())
    }

    fn infer_sequence_shape(data: &Bound<'_, PyAny>, depth: usize) -> PyResult<Vec<usize>> {
        Self::check_dimensions(depth, 1)?;
        let len = data.len()?;
        let mut shape = vec![len];
        if len > 0 {
            let child_shape = Self::infer_shape_at_depth(&data.get_item(0)?, depth + 1)?;
            for index in 1..len {
                let actual = Self::infer_shape_at_depth(&data.get_item(index)?, depth + 1)?;
                if actual != child_shape {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "inhomogeneous shape at element {index}: expected {child_shape:?}, got {actual:?}; use rectangular sequences"
                    )));
                }
            }
            shape.extend(child_shape);
        }
        Ok(shape)
    }

    /// Flatten a nested sequence, validating shapes against the inference pass.
    fn flatten_sequence(
        data: &Bound<'_, PyAny>,
        bufs: &mut FlatBuffers,
        explicit_dtype: bool,
        depth: usize,
        expected: &[usize],
    ) -> PyResult<()> {
        Self::check_dimensions(depth, expected.len())?;
        if Self::is_builtin_leaf(data) {
            Self::validate_ingest_shape(&[], expected)?;
            return Self::push_python_scalar(data, bufs, explicit_dtype);
        }
        if data.is_instance_of::<pyo3::types::PyString>() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Arrays cannot contain string objects. Use Pauli objects instead of strings for Pauli symbols.",
            ));
        }
        if let Ok(arr) = data.extract::<PyRef<Array>>() {
            Self::validate_ingest_shape(arr.data.shape(), expected)?;
            return Self::flatten_native_array(&arr, bufs, explicit_dtype);
        }
        if let Some(interface) = Self::read_interface(data)? {
            let shape = Self::shape_from_interface(&interface)?;
            Self::check_dimensions(depth, shape.len())?;
            if !shape.is_empty() {
                let typestr = Self::typestr_from_interface(&interface)?;
                if Self::native_buffer_dtype(&typestr).is_some() {
                    Self::validate_ingest_shape(&shape, expected)?;
                    let arr = Self::try_from_numpy_interface(&interface)?
                        .ok_or_else(|| Self::unsupported_buffer_dtype(&typestr))?;
                    Self::validate_ingest_shape(arr.data.shape(), expected)?;
                    return Self::flatten_native_array(&arr, bufs, explicit_dtype);
                }
                Self::require_buffer_sequence(data, &typestr)?;
                // Unsupported storage (e.g. float16/object) still has usable
                // sequence elements; let their ordinary conversions decide.
                let len = data.len()?;
                if expected.first() != Some(&len) {
                    return Self::validate_ingest_shape(&[len], expected);
                }
                for index in 0..len {
                    Self::flatten_sequence(
                        &data.get_item(index)?,
                        bufs,
                        explicit_dtype,
                        depth + 1,
                        &expected[1..],
                    )?;
                }
                return Ok(());
            } else if !data.is_instance_of::<pyo3::types::PyBytes>() {
                Self::validate_ingest_shape(&[], expected)?;
                if !explicit_dtype {
                    let typestr: String = interface
                        .get_item("typestr")?
                        .ok_or_else(|| {
                            pyo3::exceptions::PyValueError::new_err(
                                "Missing 'typestr' in __array_interface__",
                            )
                        })?
                        .extract()?;
                    match typestr
                        .trim_start_matches(['<', '>', '=', '|'])
                        .chars()
                        .next()
                    {
                        Some('b') => return Self::push_inferred_bool(data.is_truthy()?, bufs),
                        Some('c') => return Self::push_inferred_complex(data.extract()?, bufs),
                        _ => {}
                    }
                }
                return Self::push_python_scalar(data, bufs, explicit_dtype);
            }
        }
        if let Ok(seq) = data.cast::<PySequence>() {
            Self::check_dimensions(depth, 1)?;
            let len = seq.len()?;
            if expected.first() != Some(&len) {
                return Self::validate_ingest_shape(&[len], expected);
            }
            let child_shape = &expected[1..];
            if let Ok(list) = data.cast::<PyList>() {
                for item in list.iter() {
                    Self::flatten_sequence(&item, bufs, explicit_dtype, depth + 1, child_shape)?;
                }
            } else if let Ok(tuple) = data.cast::<PyTuple>() {
                for item in tuple.iter() {
                    Self::flatten_sequence(&item, bufs, explicit_dtype, depth + 1, child_shape)?;
                }
            } else {
                for index in 0..len {
                    Self::flatten_sequence(
                        &seq.get_item(index)?,
                        bufs,
                        explicit_dtype,
                        depth + 1,
                        child_shape,
                    )?;
                }
            }
            return Ok(());
        }
        Self::validate_ingest_shape(&[], expected)?;
        Self::push_python_scalar(data, bufs, explicit_dtype)
    }

    fn push_python_scalar(
        data: &Bound<'_, PyAny>,
        bufs: &mut FlatBuffers,
        explicit_dtype: bool,
    ) -> PyResult<()> {
        if explicit_dtype {
            Self::extract_and_convert_value(data, bufs.elem_type, bufs)
        } else {
            Self::extract_and_infer_type(data, bufs)
        }
    }

    fn flatten_native_array(
        array: &Self,
        bufs: &mut FlatBuffers,
        explicit_dtype: bool,
    ) -> PyResult<()> {
        macro_rules! push_values {
            ($values:expr, $variant:ident, $convert:expr) => {
                for value in $values {
                    Self::push_native_scalar(
                        NativeScalar::$variant($convert(value)),
                        bufs,
                        explicit_dtype,
                    )?;
                }
            };
        }
        match &array.data {
            ArrayData::Bool(values) => push_values!(values, Bool, |v: &bool| *v),
            ArrayData::I8(values) => push_values!(values, Signed, |v: &i8| i64::from(*v)),
            ArrayData::I16(values) => push_values!(values, Signed, |v: &i16| i64::from(*v)),
            ArrayData::I32(values) => push_values!(values, Signed, |v: &i32| i64::from(*v)),
            ArrayData::I64(values) => push_values!(values, Signed, |v: &i64| *v),
            ArrayData::U8(values) => push_values!(values, Unsigned, |v: &u8| u64::from(*v)),
            ArrayData::U16(values) => push_values!(values, Unsigned, |v: &u16| u64::from(*v)),
            ArrayData::U32(values) => push_values!(values, Unsigned, |v: &u32| u64::from(*v)),
            ArrayData::U64(values) => push_values!(values, Unsigned, |v: &u64| *v),
            ArrayData::F32(values) => push_values!(values, Float, |v: &f32| f64::from(*v)),
            ArrayData::F64(values) => push_values!(values, Float, |v: &f64| *v),
            ArrayData::Complex64(values) => {
                push_values!(values, Complex, |v: &Complex32| Complex64::new(
                    f64::from(v.re),
                    f64::from(v.im)
                ))
            }
            ArrayData::Complex128(values) => push_values!(values, Complex, |v: &Complex64| *v),
            ArrayData::Pauli(values) => push_values!(values, Pauli, |v: &Pauli| *v),
            ArrayData::PauliString(values) => {
                push_values!(values, PauliString, |v: &PauliString| v.clone())
            }
        }
        Ok(())
    }

    fn push_native_scalar(
        value: NativeScalar,
        bufs: &mut FlatBuffers,
        explicit_dtype: bool,
    ) -> PyResult<()> {
        if !explicit_dtype {
            return match value {
                NativeScalar::Signed(value) => Self::push_inferred_signed(value, bufs),
                NativeScalar::Unsigned(value) => Self::push_inferred_unsigned(value, bufs),
                NativeScalar::Float(value) => Self::push_inferred_float(value, bufs),
                NativeScalar::Bool(value) => Self::push_inferred_bool(value, bufs),
                NativeScalar::Complex(value) => Self::push_inferred_complex(value, bufs),
                NativeScalar::Pauli(value) => {
                    bufs.elem_type = ElemType::Pauli;
                    bufs.paulis.push(value);
                    Ok(())
                }
                NativeScalar::PauliString(value) => {
                    bufs.elem_type = ElemType::PauliString;
                    bufs.paulistrings.push(value);
                    Ok(())
                }
            };
        }
        let invalid = || {
            Python::attach(|py| {
                value
                    .to_python(py)
                    .and_then(|value| Self::conversion_error(value.bind(py), bufs))
                    .unwrap_or_else(|error| error)
            })
        };
        match bufs.elem_type {
            ElemType::I8
            | ElemType::I16
            | ElemType::I32
            | ElemType::I64
            | ElemType::U8
            | ElemType::U16
            | ElemType::U32
            | ElemType::U64 => match value {
                NativeScalar::Bool(value) => bufs.push_signed_integer(i64::from(value))?,
                NativeScalar::Signed(value) => bufs.push_signed_integer(value)?,
                NativeScalar::Unsigned(value) => bufs.push_unsigned_integer(value)?,
                _ => return Err(invalid()),
            },
            ElemType::Bool => bufs
                .bools
                .push(value.real_value().ok_or_else(invalid)? != 0.0),
            ElemType::F32 | ElemType::F64 => {
                bufs.f64s.push(value.real_value().ok_or_else(invalid)?);
            }
            ElemType::Complex64 | ElemType::Complex128 => {
                let converted = if let NativeScalar::Complex(value) = value {
                    value
                } else {
                    Complex64::new(value.real_value().ok_or_else(invalid)?, 0.0)
                };
                bufs.complexes.push(converted);
            }
            ElemType::Pauli => {
                if let NativeScalar::Pauli(value) = value {
                    bufs.paulis.push(value);
                } else {
                    return Err(invalid());
                }
            }
            ElemType::PauliString => {
                if let NativeScalar::PauliString(value) = value {
                    bufs.paulistrings.push(value);
                } else {
                    return Err(invalid());
                }
            }
        }
        Ok(())
    }

    fn conversion_error(data: &Bound<'_, PyAny>, bufs: &FlatBuffers) -> PyResult<PyErr> {
        let value = data.repr()?;
        let kind = data.get_type().name()?;
        let target = bufs.target_name();
        let message = if matches!(
            bufs.elem_type,
            ElemType::I8
                | ElemType::I16
                | ElemType::I32
                | ElemType::I64
                | ElemType::U8
                | ElemType::U16
                | ElemType::U32
                | ElemType::U64
        ) {
            let article = if target.starts_with('i') { "an" } else { "a" };
            format!(
                "value {value} is a {kind}; {article} {target} array requires an integer -- cast explicitly"
            )
        } else {
            format!(
                "value {value} of type {kind} cannot be converted to {target}; cast explicitly before constructing the array"
            )
        };
        Ok(pyo3::exceptions::PyTypeError::new_err(message))
    }

    fn extract_real_for_dtype(data: &Bound<'_, PyAny>, bufs: &FlatBuffers) -> PyResult<f64> {
        data.extract::<f64>().map_err(|error| {
            if error.is_instance_of::<pyo3::exceptions::PyTypeError>(data.py()) {
                Self::conversion_error(data, bufs).unwrap_or_else(|error| error)
            } else {
                error
            }
        })
    }

    /// Extract value and convert to explicit dtype
    fn extract_and_convert_value(
        data: &Bound<'_, PyAny>,
        target_type: ElemType,
        bufs: &mut FlatBuffers,
    ) -> PyResult<()> {
        let indexed = if matches!(
            target_type,
            ElemType::I8
                | ElemType::I16
                | ElemType::I32
                | ElemType::I64
                | ElemType::U8
                | ElemType::U16
                | ElemType::U32
                | ElemType::U64
        ) {
            Some(match data.call_method0("__index__") {
                Ok(indexed) => indexed,
                Err(error)
                    if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(data.py()) =>
                {
                    return Err(Self::conversion_error(data, bufs)?);
                }
                Err(error) => return Err(error),
            })
        } else {
            None
        };

        match target_type {
            ElemType::Bool => {
                // Try bool first, then convert from int
                if let Ok(val) = data.extract::<bool>() {
                    bufs.bools.push(val);
                } else if let Ok(val) = data.extract::<i64>() {
                    bufs.bools.push(val != 0);
                } else {
                    let val = Self::extract_real_for_dtype(data, bufs)?;
                    bufs.bools.push(val != 0.0);
                }
            }
            ElemType::I8 | ElemType::I16 | ElemType::I32 | ElemType::I64 => {
                let indexed = indexed.ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err(
                        "internal error normalizing integer value",
                    )
                })?;
                if let Ok(value) = indexed.extract::<i64>() {
                    bufs.push_signed_integer(value)?;
                } else if let Ok(value) = indexed.extract::<u64>() {
                    bufs.push_unsigned_integer(value)?;
                } else {
                    let value = indexed.repr()?.to_string_lossy().into_owned();
                    return Err(pyo3::exceptions::PyOverflowError::new_err(format!(
                        "value {value} is out of range for {}",
                        bufs.target_name()
                    )));
                }
            }
            ElemType::U8 | ElemType::U16 | ElemType::U32 | ElemType::U64 => {
                let indexed = indexed.ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err(
                        "internal error normalizing integer value",
                    )
                })?;
                if let Ok(value) = indexed.extract::<u64>() {
                    bufs.push_unsigned_integer(value)?;
                } else if let Ok(value) = indexed.extract::<i64>() {
                    bufs.push_signed_integer(value)?;
                } else {
                    let value = indexed.repr()?.to_string_lossy().into_owned();
                    return Err(pyo3::exceptions::PyOverflowError::new_err(format!(
                        "value {value} is out of range for {}",
                        bufs.target_name()
                    )));
                }
            }
            ElemType::F32 | ElemType::F64 => {
                let val = Self::extract_real_for_dtype(data, bufs)?;
                bufs.f64s.push(val);
            }
            ElemType::Complex64 | ElemType::Complex128 => {
                // Try complex first, then convert float
                if let Ok(val) = data.extract::<num_complex::Complex<f64>>() {
                    bufs.complexes.push(val);
                } else {
                    let val = Self::extract_real_for_dtype(data, bufs)?;
                    bufs.complexes.push(num_complex::Complex::new(val, 0.0));
                }
            }
            ElemType::Pauli => {
                if !data.is_instance_of::<Pauli>() {
                    return Err(Self::conversion_error(data, bufs)?);
                }
                let val = data.extract::<Pauli>()?;
                bufs.paulis.push(val);
            }
            ElemType::PauliString => {
                if !data.is_instance_of::<PauliString>() {
                    return Err(Self::conversion_error(data, bufs)?);
                }
                let val = data.extract::<PauliString>()?;
                bufs.paulistrings.push(val);
            }
        }
        Ok(())
    }

    fn push_inferred_integer(indexed: &Bound<'_, PyAny>, bufs: &mut FlatBuffers) -> PyResult<bool> {
        if let Ok(value) = indexed.extract::<i64>() {
            Self::push_inferred_signed(value, bufs)?;
        } else if let Ok(value) = indexed.extract::<u64>() {
            Self::push_inferred_unsigned(value, bufs)?;
        } else {
            return Ok(false);
        }
        Ok(true)
    }

    fn push_inferred_signed(value: i64, bufs: &mut FlatBuffers) -> PyResult<()> {
        match bufs.elem_type {
            ElemType::Complex128 | ElemType::Complex64 => {
                bufs.complexes.push(Complex64::new(value as f64, 0.0));
            }
            ElemType::F64 | ElemType::F32 => bufs.f64s.push(value as f64),
            ElemType::Bool => {
                bufs.promote_bools_to_i64();
                bufs.i64s.push(value);
            }
            ElemType::U64 if value < 0 => return Self::push_inferred_float(value as f64, bufs),
            ElemType::U64 => bufs.u64s.push(value as u64),
            _ => {
                bufs.elem_type = ElemType::I64;
                bufs.i64s.push(value);
            }
        }
        Ok(())
    }

    fn push_inferred_unsigned(value: u64, bufs: &mut FlatBuffers) -> PyResult<()> {
        if let Ok(signed) = i64::try_from(value) {
            return Self::push_inferred_signed(signed, bufs);
        }
        match bufs.elem_type {
            ElemType::Complex128 | ElemType::Complex64 => {
                bufs.complexes.push(Complex64::new(value as f64, 0.0));
            }
            ElemType::F64 | ElemType::F32 => bufs.f64s.push(value as f64),
            ElemType::Bool | ElemType::I64 | ElemType::U64 => {
                if bufs.elem_type == ElemType::Bool {
                    bufs.promote_bools_to_i64();
                }
                if bufs.i64s.iter().any(|&signed| signed < 0) {
                    return Self::push_inferred_float(value as f64, bufs);
                }
                bufs.u64s
                    .extend(bufs.i64s.drain(..).map(|signed| signed as u64));
                bufs.elem_type = ElemType::U64;
                bufs.u64s.push(value);
            }
            _ => bufs.u64s.push(value),
        }
        Ok(())
    }

    fn push_inferred_float(value: f64, bufs: &mut FlatBuffers) -> PyResult<()> {
        if matches!(bufs.elem_type, ElemType::I64) {
            Self::promote_type_to_float(&mut bufs.elem_type, &mut bufs.f64s, &mut bufs.i64s)?;
        }
        if bufs.elem_type == ElemType::U64 {
            bufs.f64s
                .extend(bufs.u64s.drain(..).map(|value| value as f64));
            bufs.elem_type = ElemType::F64;
        }
        if bufs.elem_type == ElemType::Bool {
            bufs.promote_bools_to_f64();
        }
        if bufs.elem_type == ElemType::Complex128 {
            bufs.complexes.push(num_complex::Complex::new(value, 0.0));
        } else {
            bufs.elem_type = ElemType::F64;
            bufs.f64s.push(value);
        }
        Ok(())
    }

    fn push_inferred_bool(val: bool, bufs: &mut FlatBuffers) -> PyResult<()> {
        match bufs.elem_type {
            ElemType::Bool => bufs.bools.push(val),
            ElemType::I64 if !bufs.has_values() => {
                bufs.elem_type = ElemType::Bool;
                bufs.bools.push(val);
            }
            ElemType::I64 => bufs.i64s.push(i64::from(val)),
            ElemType::U64 => bufs.u64s.push(u64::from(val)),
            ElemType::F64 => bufs.f64s.push(f64::from(u8::from(val))),
            ElemType::Complex128 => bufs
                .complexes
                .push(num_complex::Complex::new(f64::from(u8::from(val)), 0.0)),
            _ => {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "cannot mix booleans with non-numeric elements in an array literal",
                ));
            }
        }
        Ok(())
    }

    fn push_inferred_complex(val: Complex64, bufs: &mut FlatBuffers) -> PyResult<()> {
        if bufs.elem_type == ElemType::U64 {
            bufs.complexes.extend(
                bufs.u64s
                    .drain(..)
                    .map(|value| num_complex::Complex::new(value as f64, 0.0)),
            );
            bufs.elem_type = ElemType::Complex128;
        }
        // Found complex - promote if needed
        if matches!(
            bufs.elem_type,
            ElemType::F64 | ElemType::I64 | ElemType::Bool
        ) {
            Self::promote_type_to_complex(
                &mut bufs.elem_type,
                &mut bufs.complexes,
                &mut bufs.f64s,
                &mut bufs.i64s,
                &mut bufs.bools,
            )?;
        }
        bufs.elem_type = ElemType::Complex128;
        bufs.complexes.push(val);
        Ok(())
    }

    /// Extract value and infer type automatically
    fn extract_and_infer_type(data: &Bound<'_, PyAny>, bufs: &mut FlatBuffers) -> PyResult<()> {
        // Exact builtin leaves avoid protocol probes and extension-type checks.
        if data.is_exact_instance_of::<PyFloat>() {
            return Self::push_inferred_float(data.cast::<PyFloat>()?.value(), bufs);
        }
        if data.is_exact_instance_of::<PyInt>() {
            if Self::push_inferred_integer(data, bufs)? {
                return Ok(());
            }
            return Self::push_inferred_float(data.extract()?, bufs);
        }
        if data.is_exact_instance_of::<PyBool>() {
            return Self::push_inferred_bool(data.extract()?, bufs);
        }
        if data.is_exact_instance_of::<PyComplex>() {
            return Self::push_inferred_complex(data.extract()?, bufs);
        }
        // Priority order: PauliString > Pauli > Bool > Int > Complex > Float
        if data.is_instance_of::<PauliString>() {
            bufs.elem_type = ElemType::PauliString;
            let paulistring = data.extract::<PauliString>()?;
            bufs.paulistrings.push(paulistring);
        } else if data.is_instance_of::<Pauli>() {
            bufs.elem_type = ElemType::Pauli;
            let pauli = data.extract::<Pauli>()?;
            bufs.paulis.push(pauli);
        } else if data.is_instance_of::<PyBool>() {
            Self::push_inferred_bool(data.extract()?, bufs)?;
        } else if data.is_instance_of::<pyo3::types::PyComplex>() {
            Self::push_inferred_complex(data.extract()?, bufs)?;
        } else if let Ok(value) = data.cast::<PyFloat>() {
            Self::push_inferred_float(value.value(), bufs)?;
        } else {
            // Priority 3: Normalize Python and NumPy integer-like scalars through
            // __index__, so every integer source reaches the same checked buffers.
            if let Ok(indexed) = data.call_method0("__index__")
                && Self::push_inferred_integer(&indexed, bufs)?
            {
                return Ok(());
            }

            // Try as float
            if let Ok(value) = data.extract::<f64>() {
                return Self::push_inferred_float(value, bufs);
            }

            if data.hasattr("__complex__")? {
                return Self::push_inferred_complex(data.extract()?, bufs);
            }

            // If we got here, extraction failed
            let type_name = data.get_type().name()?;
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Cannot extract numeric value from {type_name}"
            )));
        }

        Ok(())
    }

    /// Promote existing values to bool
    /// Promote existing values to float
    fn promote_type_to_float(
        elem_type: &mut ElemType,
        flat_f64: &mut Vec<f64>,
        flat_i64: &mut Vec<i64>,
    ) -> PyResult<()> {
        for &i in flat_i64.iter() {
            flat_f64.push(i as f64);
        }
        flat_i64.clear();
        *elem_type = ElemType::F64;
        Ok(())
    }

    /// Promote existing values to complex
    fn promote_type_to_complex(
        elem_type: &mut ElemType,
        flat_complex: &mut Vec<num_complex::Complex<f64>>,
        flat_f64: &mut Vec<f64>,
        flat_i64: &mut Vec<i64>,
        flat_bool: &mut Vec<bool>,
    ) -> PyResult<()> {
        match elem_type {
            ElemType::F64 => {
                for &f in flat_f64.iter() {
                    flat_complex.push(num_complex::Complex::new(f, 0.0));
                }
                flat_f64.clear();
            }
            ElemType::I64 => {
                for &i in flat_i64.iter() {
                    flat_complex.push(num_complex::Complex::new(i as f64, 0.0));
                }
                flat_i64.clear();
            }
            ElemType::Bool => {
                for &b in flat_bool.iter() {
                    flat_complex.push(num_complex::Complex::new(if b { 1.0 } else { 0.0 }, 0.0));
                }
                flat_bool.clear();
            }
            _ => {}
        }
        *elem_type = ElemType::Complex128;
        Ok(())
    }

    fn array_interface_typestr(array: &Bound<'_, PyAny>) -> PyResult<String> {
        use pyo3::types::PyDict;

        // Get __array_interface__ dict from the Python object
        // IMPORTANT: Always use Python's builtin getattr() instead of PyO3's .getattr()
        // because PyO3's getattr doesn't correctly handle data descriptors in abi3 mode.
        // NumPy's __array_interface__ is implemented as a data descriptor.
        //
        // We cannot use py.import("builtins").getattr("getattr") because .getattr() has the
        // bug we're trying to work around. Instead, we use eval to directly access the function.
        let py = array.py();
        let getattr_fn = py.eval(c"getattr", None, None)?;
        let array_iface = getattr_fn.call1((array, "__array_interface__"))?;
        let interface: &Bound<'_, PyDict> = &array_iface.cast_into::<PyDict>()?;

        // Extract typestr to determine dtype
        let typestr = interface.get_item("typestr")?.ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("Missing 'typestr' in __array_interface__")
        })?;
        typestr.extract()
    }

    fn typestr_from_interface(interface: &Bound<'_, PyDict>) -> PyResult<String> {
        interface
            .get_item("typestr")?
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("Missing 'typestr' in __array_interface__")
            })?
            .extract()
    }

    fn native_buffer_dtype(typestr: &str) -> Option<DType> {
        match typestr {
            "<f8" | ">f8" | "=f8" => Some(DType::F64),
            "<i8" | ">i8" | "=i8" => Some(DType::I64),
            "<c16" | ">c16" | "=c16" => Some(DType::Complex128),
            "<f4" | ">f4" | "=f4" => Some(DType::F32),
            "<i4" | ">i4" | "=i4" => Some(DType::I32),
            "<i2" | ">i2" | "=i2" => Some(DType::I16),
            "|i1" | "i1" | "=i1" | "<i1" | ">i1" => Some(DType::I8),
            "|u1" | "u1" | "=u1" | "<u1" | ">u1" => Some(DType::U8),
            "<u2" | ">u2" | "=u2" => Some(DType::U16),
            "<u4" | ">u4" | "=u4" => Some(DType::U32),
            "<u8" | ">u8" | "=u8" => Some(DType::U64),
            "<c8" | ">c8" | "=c8" => Some(DType::Complex64),
            "|b1" | "=b1" | "?1" => Some(DType::Bool),
            _ => None,
        }
    }

    fn unsupported_buffer_dtype(typestr: &str) -> PyErr {
        pyo3::exceptions::PyTypeError::new_err(format!(
            "Unsupported dtype: {typestr}. Supported typestring kinds: 'b', 'i', 'u', 'f', 'c'"
        ))
    }

    fn require_buffer_sequence(data: &Bound<'_, PyAny>, typestr: &str) -> PyResult<()> {
        let ty = data.get_type();
        if !ty.hasattr("__len__")? || !ty.hasattr("__getitem__")? {
            return Err(Self::unsupported_buffer_dtype(typestr));
        }
        Ok(())
    }

    /// Try to create Array from a NumPy-compatible buffer.
    fn try_from_numpy(array: &Bound<'_, PyAny>) -> PyResult<Self> {
        let interface = Self::read_interface(array)?.ok_or_else(|| {
            pyo3::exceptions::PyTypeError::new_err("Input does not expose __array_interface__")
        })?;
        let typestr = Self::typestr_from_interface(&interface)?;
        Self::try_from_numpy_interface(&interface)?
            .ok_or_else(|| Self::unsupported_buffer_dtype(&typestr))
    }

    fn try_from_numpy_interface(interface: &Bound<'_, PyDict>) -> PyResult<Option<Self>> {
        use crate::array_buffer;
        let typestr = Self::typestr_from_interface(interface)?;
        let data = match Self::native_buffer_dtype(&typestr) {
            Some(DType::F64) => {
                ArrayData::F64(array_buffer::extract_f64_array_from_interface(interface)?)
            }
            Some(DType::I64) => {
                ArrayData::I64(array_buffer::extract_i64_array_from_interface(interface)?)
            }
            Some(DType::Complex128) => ArrayData::Complex128(
                array_buffer::extract_complex64_array_from_interface(interface)?,
            ),
            Some(DType::F32) => {
                ArrayData::F32(array_buffer::extract_f32_array_from_interface(interface)?)
            }
            Some(DType::I32) => {
                ArrayData::I32(array_buffer::extract_i32_array_from_interface(interface)?)
            }
            Some(DType::I16) => {
                ArrayData::I16(array_buffer::extract_i16_array_from_interface(interface)?)
            }
            Some(DType::I8) => {
                ArrayData::I8(array_buffer::extract_i8_array_from_interface(interface)?)
            }
            Some(DType::U8) => {
                ArrayData::U8(array_buffer::extract_u8_array_from_interface(interface)?)
            }
            Some(DType::U16) => {
                ArrayData::U16(array_buffer::extract_u16_array_from_interface(interface)?)
            }
            Some(DType::U32) => {
                ArrayData::U32(array_buffer::extract_u32_array_from_interface(interface)?)
            }
            Some(DType::U64) => {
                ArrayData::U64(array_buffer::extract_u64_array_from_interface(interface)?)
            }
            Some(DType::Complex64) => ArrayData::Complex64(
                array_buffer::extract_complex32_array_from_interface(interface)?,
            ),
            Some(DType::Bool) => {
                ArrayData::Bool(array_buffer::extract_bool_array_from_interface(interface)?)
            }
            _ => return Ok(None),
        };
        Ok(Some(Self { data }))
    }

    /// Create a new `Array` from a typed ndarray
    pub fn from_array_i64(arr: ArrayD<i64>) -> Self {
        Self {
            data: ArrayData::I64(arr),
        }
    }

    pub fn from_array_f64(arr: ArrayD<f64>) -> Self {
        Self {
            data: ArrayData::F64(arr),
        }
    }

    pub fn from_array_c128(arr: ArrayD<num_complex::Complex<f64>>) -> Self {
        Self {
            data: ArrayData::Complex128(arr),
        }
    }

    pub fn from_array_u64(arr: ArrayD<u64>) -> Self {
        Self {
            data: ArrayData::U64(arr),
        }
    }

    pub fn from_array_u32(arr: ArrayD<u32>) -> Self {
        Self {
            data: ArrayData::U32(arr),
        }
    }

    pub fn from_array_u16(arr: ArrayD<u16>) -> Self {
        Self {
            data: ArrayData::U16(arr),
        }
    }

    pub fn from_array_u8(arr: ArrayD<u8>) -> Self {
        Self {
            data: ArrayData::U8(arr),
        }
    }

    pub fn from_array_f32(arr: ArrayD<f32>) -> Self {
        Self {
            data: ArrayData::F32(arr),
        }
    }

    pub fn from_array_i32(arr: ArrayD<i32>) -> Self {
        Self {
            data: ArrayData::I32(arr),
        }
    }

    pub fn from_array_i16(arr: ArrayD<i16>) -> Self {
        Self {
            data: ArrayData::I16(arr),
        }
    }

    pub fn from_array_i8(arr: ArrayD<i8>) -> Self {
        Self {
            data: ArrayData::I8(arr),
        }
    }

    pub fn from_array_bool(arr: ArrayD<bool>) -> Self {
        Self {
            data: ArrayData::Bool(arr),
        }
    }

    /// Compute the broadcast shape for two arrays following `NumPy` broadcasting rules.
    ///
    /// `NumPy` broadcasting rules:
    /// 1. If arrays have different number of dimensions, prepend 1s to the smaller one
    /// 2. For each dimension, the sizes must either:
    ///    - Be equal, or
    ///    - One of them is 1
    /// 3. The output shape is the maximum of the two shapes in each dimension
    ///
    /// Returns `Ok(broadcast_shape)` if broadcasting is possible, Err otherwise.
    fn broadcast_shape(shape1: &[usize], shape2: &[usize]) -> Result<Vec<usize>, String> {
        let ndim1 = shape1.len();
        let ndim2 = shape2.len();
        let max_ndim = ndim1.max(ndim2);

        let mut result = Vec::with_capacity(max_ndim);

        // Iterate from the trailing dimensions
        for i in 0..max_ndim {
            let dim1 = if i < ndim1 { shape1[ndim1 - 1 - i] } else { 1 };
            let dim2 = if i < ndim2 { shape2[ndim2 - 1 - i] } else { 1 };

            if dim1 == dim2 {
                result.push(dim1);
            } else if dim1 == 1 {
                result.push(dim2);
            } else if dim2 == 1 {
                result.push(dim1);
            } else {
                return Err(format!(
                    "Shape mismatch: cannot broadcast shapes {shape1:?} and {shape2:?}"
                ));
            }
        }

        // Reverse to get the correct order (we built it backwards)
        result.reverse();
        Ok(result)
    }

    /// Helper method for binary arithmetic operations: self op other
    /// Handles both scalar and array operands
    /// F is a closure that performs the actual operation (e.g., |a, b| a + b)
    fn binary_op<F>(
        &self,
        other: &Bound<'_, PyAny>,
        py: Python<'_>,
        op: F,
        op_name: &str,
    ) -> PyResult<Py<PyAny>>
    where
        F: Fn(f64, f64) -> f64 + Copy,
    {
        use pyo3::types::PyComplex;

        // Try to extract as f64 scalar first
        if let Ok(scalar) = other.extract::<f64>() {
            // Scalar operation: apply to all elements
            match &self.data {
                ArrayData::Bool(_) => Err(pyo3::exceptions::PyTypeError::new_err(
                    "Arithmetic operations not supported on boolean arrays",
                )),
                ArrayData::I8(arr) => {
                    let result = arr.mapv(|x| op(f64::from(x), scalar) as i8);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::I8(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::I16(arr) => {
                    let result = arr.mapv(|x| op(f64::from(x), scalar) as i16);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::I16(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::I32(arr) => {
                    let result = arr.mapv(|x| op(f64::from(x), scalar) as i32);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::I32(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::I64(arr) => {
                    let result = arr.mapv(|x| op(x as f64, scalar) as i64);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::I64(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::U8(arr) => {
                    let result = arr.mapv(|x| op(f64::from(x), scalar) as u8);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::U8(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::U16(arr) => {
                    let result = arr.mapv(|x| op(f64::from(x), scalar) as u16);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::U16(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::U32(arr) => {
                    let result = arr.mapv(|x| op(f64::from(x), scalar) as u32);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::U32(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::U64(arr) => {
                    let result = arr.mapv(|x| op(x as f64, scalar) as u64);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::U64(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::F32(arr) => {
                    let result = arr.mapv(|x| op(f64::from(x), scalar) as f32);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::F32(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::F64(arr) => {
                    let result = arr.mapv(|x| op(x, scalar));
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::F64(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::Complex64(arr) => {
                    // Treat f64 scalar as complex: scalar + 0i
                    let s = Complex64::new(scalar, 0.0);
                    let result = match op_name {
                        "add" | "subtract" => arr.mapv(|x| {
                            let re = op(f64::from(x.re), scalar);
                            Complex32::new(re as f32, x.im)
                        }),
                        "multiply" | "divide" => arr.mapv(|x| {
                            let re = op(f64::from(x.re), scalar);
                            let im = op(f64::from(x.im), scalar);
                            Complex32::new(re as f32, im as f32)
                        }),
                        "power" => arr.mapv(|x| {
                            let x64 = Complex64::new(f64::from(x.re), f64::from(x.im));
                            let res = x64.powc(s);
                            Complex32::new(res.re as f32, res.im as f32)
                        }),
                        _ => {
                            return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
                                "Operation {op_name} is not implemented for Complex64 with f64 scalar"
                            )));
                        }
                    };
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::Complex64(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::Complex128(arr) => {
                    // Treat f64 scalar as complex: scalar + 0i
                    let s = Complex64::new(scalar, 0.0);
                    let result = match op_name {
                        "add" | "subtract" => arr.mapv(|x| {
                            let re = op(x.re, scalar);
                            Complex64::new(re, x.im)
                        }),
                        "multiply" | "divide" => arr.mapv(|x| {
                            let re = op(x.re, scalar);
                            let im = op(x.im, scalar);
                            Complex64::new(re, im)
                        }),
                        "power" => arr.mapv(|x| x.powc(s)),
                        _ => {
                            return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
                                "Operation {op_name} is not implemented for Complex128 with f64 scalar"
                            )));
                        }
                    };
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::Complex128(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::Pauli(_) => Err(pyo3::exceptions::PyTypeError::new_err(
                    "Arithmetic operations not supported on Pauli arrays",
                )),
                ArrayData::PauliString(_) => Err(pyo3::exceptions::PyTypeError::new_err(
                    "Arithmetic operations not supported on PauliString arrays",
                )),
            }
        } else if let Ok(complex_scalar) = other.cast::<PyComplex>() {
            // Complex scalar operation
            let c_real = complex_scalar.real();
            let c_imag = complex_scalar.imag();
            let c = Complex64::new(c_real, c_imag);

            // Complex scalar operations are only defined for complex arrays
            // and need special handling based on the operation
            match &self.data {
                ArrayData::Complex64(arr) => {
                    let result: PyResult<Vec<Complex32>> = arr
                        .iter()
                        .map(|&x| {
                            let x64 = Complex64::new(f64::from(x.re), f64::from(x.im));
                            let res = match op_name {
                                "add" => x64 + c,
                                "subtract" => x64 - c,
                                "multiply" => x64 * c,
                                "divide" => x64 / c,
                                _ => {
                                    return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                                        format!("Complex scalar {op_name} is not implemented"),
                                    ));
                                }
                            };
                            Ok(Complex32::new(res.re as f32, res.im as f32))
                        })
                        .collect();
                    let result_vec = result?;
                    let result_arr =
                        ArrayD::from_shape_vec(arr.raw_dim(), result_vec).map_err(|e| {
                            pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                        })?;
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::Complex64(result_arr),
                        },
                    )?
                    .into_any())
                }
                ArrayData::Complex128(arr) => {
                    let result: PyResult<Vec<Complex64>> = arr
                        .iter()
                        .map(|&x| {
                            let res = match op_name {
                                "add" => x + c,
                                "subtract" => x - c,
                                "multiply" => x * c,
                                "divide" => x / c,
                                _ => {
                                    return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                                        format!("Complex scalar {op_name} is not implemented"),
                                    ));
                                }
                            };
                            Ok(res)
                        })
                        .collect();
                    let result_vec = result?;
                    let result_arr =
                        ArrayD::from_shape_vec(arr.raw_dim(), result_vec).map_err(|e| {
                            pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                        })?;
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::Complex128(result_arr),
                        },
                    )?
                    .into_any())
                }
                ArrayData::F64(arr) => {
                    // Promote F64 to Complex128
                    let result: PyResult<Vec<Complex64>> = arr
                        .iter()
                        .map(|&x| {
                            let x_c = Complex64::new(x, 0.0);
                            let res = match op_name {
                                "add" => x_c + c,
                                "subtract" => x_c - c,
                                "multiply" => x_c * c,
                                "divide" => x_c / c,
                                "power" => x_c.powc(c),
                                _ => {
                                    return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                                        format!("Complex scalar {op_name} is not implemented"),
                                    ));
                                }
                            };
                            Ok(res)
                        })
                        .collect();
                    let result_vec = result?;
                    let result_arr =
                        ArrayD::from_shape_vec(arr.raw_dim(), result_vec).map_err(|e| {
                            pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                        })?;
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::Complex128(result_arr),
                        },
                    )?
                    .into_any())
                }
                _ => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "Complex scalar {op_name} is not supported for this dtype"
                ))),
            }
        } else if let Ok(other_array) = other.cast::<Array>() {
            // Array-array operation
            let other_data = &other_array.borrow().data;

            match (&self.data, other_data) {
                (ArrayData::F64(a), ArrayData::F64(b)) => {
                    // Compute broadcast shape
                    let broadcast_shape = Self::broadcast_shape(a.shape(), b.shape())
                        .map_err(pyo3::exceptions::PyValueError::new_err)?;

                    // Convert to IxDyn for broadcasting
                    let target_shape = IxDyn(&broadcast_shape);

                    // Broadcast both arrays to the target shape
                    let a_broadcast = a.broadcast(target_shape.clone()).ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Failed to broadcast array with shape {:?} to {:?}",
                            a.shape(),
                            broadcast_shape
                        ))
                    })?;
                    let b_broadcast = b.broadcast(target_shape.clone()).ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Failed to broadcast array with shape {:?} to {:?}",
                            b.shape(),
                            broadcast_shape
                        ))
                    })?;

                    // Apply operation element-wise on broadcasted arrays
                    let result = a_broadcast
                        .iter()
                        .zip(b_broadcast.iter())
                        .map(|(x, y)| op(*x, *y))
                        .collect::<Vec<_>>();

                    let result_arr = ArrayD::from_shape_vec(target_shape, result).map_err(|e| {
                        pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                    })?;

                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::F64(result_arr),
                        },
                    )?
                    .into_any())
                }
                (ArrayData::I64(a), ArrayData::I64(b)) => {
                    // Compute broadcast shape
                    let broadcast_shape = Self::broadcast_shape(a.shape(), b.shape())
                        .map_err(pyo3::exceptions::PyValueError::new_err)?;

                    // Convert to IxDyn for broadcasting
                    let target_shape = IxDyn(&broadcast_shape);

                    // Broadcast both arrays to the target shape
                    let a_broadcast = a.broadcast(target_shape.clone()).ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Failed to broadcast array with shape {:?} to {:?}",
                            a.shape(),
                            broadcast_shape
                        ))
                    })?;
                    let b_broadcast = b.broadcast(target_shape.clone()).ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Failed to broadcast array with shape {:?} to {:?}",
                            b.shape(),
                            broadcast_shape
                        ))
                    })?;

                    // Apply operation element-wise on broadcasted arrays
                    let result = a_broadcast
                        .iter()
                        .zip(b_broadcast.iter())
                        .map(|(x, y)| op(*x as f64, *y as f64) as i64)
                        .collect::<Vec<_>>();

                    let result_arr = ArrayD::from_shape_vec(target_shape, result).map_err(|e| {
                        pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                    })?;

                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::I64(result_arr),
                        },
                    )?
                    .into_any())
                }
                (ArrayData::Complex128(a), ArrayData::Complex128(b)) => {
                    // Compute broadcast shape
                    let broadcast_shape = Self::broadcast_shape(a.shape(), b.shape())
                        .map_err(pyo3::exceptions::PyValueError::new_err)?;

                    // Convert to IxDyn for broadcasting
                    let target_shape = IxDyn(&broadcast_shape);

                    // Broadcast both arrays to the target shape
                    let a_broadcast = a.broadcast(target_shape.clone()).ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Failed to broadcast array with shape {:?} to {:?}",
                            a.shape(),
                            broadcast_shape
                        ))
                    })?;
                    let b_broadcast = b.broadcast(target_shape.clone()).ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Failed to broadcast array with shape {:?} to {:?}",
                            b.shape(),
                            broadcast_shape
                        ))
                    })?;

                    // Use proper complex arithmetic -- component-wise f64 ops are
                    // only correct for add/subtract.
                    let complex_op: ComplexBinOp = match op_name {
                        "add" => Box::new(|x, y| x + y),
                        "subtract" => Box::new(|x, y| x - y),
                        "multiply" => Box::new(|x, y| x * y),
                        "divide" => Box::new(|x, y| x / y),
                        "power" => Box::new(|x, y| x.powc(*y)),
                        _ => {
                            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                                "Operation {op_name} is not supported for complex arrays"
                            )));
                        }
                    };

                    let result = a_broadcast
                        .iter()
                        .zip(b_broadcast.iter())
                        .map(|(x, y)| complex_op(x, y))
                        .collect::<Vec<_>>();

                    let result_arr = ArrayD::from_shape_vec(target_shape, result).map_err(|e| {
                        pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                    })?;

                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::Complex128(result_arr),
                        },
                    )?
                    .into_any())
                }
                (ArrayData::Complex64(a), ArrayData::Complex64(b)) => {
                    let broadcast_shape = Self::broadcast_shape(a.shape(), b.shape())
                        .map_err(pyo3::exceptions::PyValueError::new_err)?;
                    let target_shape = IxDyn(&broadcast_shape);

                    let a_broadcast = a.broadcast(target_shape.clone()).ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Failed to broadcast array with shape {:?} to {:?}",
                            a.shape(),
                            broadcast_shape
                        ))
                    })?;
                    let b_broadcast = b.broadcast(target_shape.clone()).ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Failed to broadcast array with shape {:?} to {:?}",
                            b.shape(),
                            broadcast_shape
                        ))
                    })?;

                    let complex_op: Box<dyn Fn(Complex64, Complex64) -> Complex64> = match op_name {
                        "add" => Box::new(|x, y| x + y),
                        "subtract" => Box::new(|x, y| x - y),
                        "multiply" => Box::new(|x, y| x * y),
                        "divide" => Box::new(|x, y| x / y),
                        "power" => Box::new(num_complex::Complex::powc),
                        _ => {
                            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                                "Operation {op_name} is not supported for complex arrays"
                            )));
                        }
                    };

                    let result = a_broadcast
                        .iter()
                        .zip(b_broadcast.iter())
                        .map(|(x, y)| {
                            let x64 = Complex64::new(f64::from(x.re), f64::from(x.im));
                            let y64 = Complex64::new(f64::from(y.re), f64::from(y.im));
                            let res = complex_op(x64, y64);
                            Complex32::new(res.re as f32, res.im as f32)
                        })
                        .collect::<Vec<_>>();

                    let result_arr = ArrayD::from_shape_vec(target_shape, result).map_err(|e| {
                        pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                    })?;

                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::Complex64(result_arr),
                        },
                    )?
                    .into_any())
                }
                // Cross-type: promote F64 to Complex128
                (ArrayData::F64(a), ArrayData::Complex128(b)) => {
                    let broadcast_shape = Self::broadcast_shape(a.shape(), b.shape())
                        .map_err(pyo3::exceptions::PyValueError::new_err)?;
                    let target_shape = IxDyn(&broadcast_shape);

                    let a_c = a.mapv(|x| Complex64::new(x, 0.0));
                    let a_broadcast = a_c.broadcast(target_shape.clone()).ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Failed to broadcast array with shape {:?} to {:?}",
                            a.shape(),
                            broadcast_shape
                        ))
                    })?;
                    let b_broadcast = b.broadcast(target_shape.clone()).ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Failed to broadcast array with shape {:?} to {:?}",
                            b.shape(),
                            broadcast_shape
                        ))
                    })?;

                    let complex_op: ComplexBinOp = match op_name {
                        "add" => Box::new(|x, y| x + y),
                        "subtract" => Box::new(|x, y| x - y),
                        "multiply" => Box::new(|x, y| x * y),
                        "divide" => Box::new(|x, y| x / y),
                        "power" => Box::new(|x, y| x.powc(*y)),
                        _ => {
                            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                                "Operation {op_name} is not supported for complex arrays"
                            )));
                        }
                    };

                    let result = a_broadcast
                        .iter()
                        .zip(b_broadcast.iter())
                        .map(|(x, y)| complex_op(x, y))
                        .collect::<Vec<_>>();

                    let result_arr = ArrayD::from_shape_vec(target_shape, result).map_err(|e| {
                        pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                    })?;

                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::Complex128(result_arr),
                        },
                    )?
                    .into_any())
                }
                (ArrayData::Complex128(a), ArrayData::F64(b)) => {
                    let broadcast_shape = Self::broadcast_shape(a.shape(), b.shape())
                        .map_err(pyo3::exceptions::PyValueError::new_err)?;
                    let target_shape = IxDyn(&broadcast_shape);

                    let a_broadcast = a.broadcast(target_shape.clone()).ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Failed to broadcast array with shape {:?} to {:?}",
                            a.shape(),
                            broadcast_shape
                        ))
                    })?;
                    let b_c = b.mapv(|x| Complex64::new(x, 0.0));
                    let b_broadcast = b_c.broadcast(target_shape.clone()).ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Failed to broadcast array with shape {:?} to {:?}",
                            b.shape(),
                            broadcast_shape
                        ))
                    })?;

                    let complex_op: ComplexBinOp = match op_name {
                        "add" => Box::new(|x, y| x + y),
                        "subtract" => Box::new(|x, y| x - y),
                        "multiply" => Box::new(|x, y| x * y),
                        "divide" => Box::new(|x, y| x / y),
                        "power" => Box::new(|x, y| x.powc(*y)),
                        _ => {
                            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                                "Operation {op_name} is not supported for complex arrays"
                            )));
                        }
                    };

                    let result = a_broadcast
                        .iter()
                        .zip(b_broadcast.iter())
                        .map(|(x, y)| complex_op(x, y))
                        .collect::<Vec<_>>();

                    let result_arr = ArrayD::from_shape_vec(target_shape, result).map_err(|e| {
                        pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                    })?;

                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::Complex128(result_arr),
                        },
                    )?
                    .into_any())
                }
                _ => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "Unsupported dtype combination for {op_name}"
                ))),
            }
        } else if let Ok(other_arr) = crate::array_buffer::extract_f64_array(other) {
            // Numpy array operation

            match &self.data {
                ArrayData::F64(a) => {
                    // Compute broadcast shape
                    let broadcast_shape = Self::broadcast_shape(a.shape(), other_arr.shape())
                        .map_err(pyo3::exceptions::PyValueError::new_err)?;

                    // Convert to IxDyn for broadcasting
                    let target_shape = IxDyn(&broadcast_shape);

                    // Broadcast both arrays to the target shape
                    let a_broadcast = a.broadcast(target_shape.clone()).ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Failed to broadcast array with shape {:?} to {:?}",
                            a.shape(),
                            broadcast_shape
                        ))
                    })?;
                    let b_broadcast =
                        other_arr.broadcast(target_shape.clone()).ok_or_else(|| {
                            pyo3::exceptions::PyValueError::new_err(format!(
                                "Failed to broadcast array with shape {:?} to {:?}",
                                other_arr.shape(),
                                broadcast_shape
                            ))
                        })?;

                    // Apply operation element-wise on broadcasted arrays
                    let result = a_broadcast
                        .iter()
                        .zip(b_broadcast.iter())
                        .map(|(x, y)| op(*x, *y))
                        .collect::<Vec<_>>();

                    let result_arr = ArrayD::from_shape_vec(target_shape, result).map_err(|e| {
                        pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                    })?;

                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::F64(result_arr),
                        },
                    )?
                    .into_any())
                }
                _ => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "Dtype mismatch for {op_name}"
                ))),
            }
        } else {
            Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Unsupported operand type for {op_name}"
            )))
        }
    }

    /// Helper method for reverse binary arithmetic operations: other op self
    /// Handles scalar op array (e.g., 2.0 - array)
    fn binary_op_reverse<F>(
        &self,
        other: &Bound<'_, PyAny>,
        py: Python<'_>,
        op: F,
        op_name: &str,
    ) -> PyResult<Py<PyAny>>
    where
        F: Fn(f64, f64) -> f64 + Copy,
    {
        // Try to extract as scalar
        if let Ok(scalar) = other.extract::<f64>() {
            // Scalar operation: apply to all elements with reversed operands
            match &self.data {
                ArrayData::Bool(_) => Err(pyo3::exceptions::PyTypeError::new_err(
                    "Arithmetic operations not supported on boolean arrays",
                )),
                ArrayData::I8(arr) => {
                    let result = arr.mapv(|x| op(scalar, f64::from(x)) as i8);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::I8(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::I16(arr) => {
                    let result = arr.mapv(|x| op(scalar, f64::from(x)) as i16);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::I16(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::I32(arr) => {
                    let result = arr.mapv(|x| op(scalar, f64::from(x)) as i32);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::I32(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::I64(arr) => {
                    let result = arr.mapv(|x| op(scalar, x as f64) as i64);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::I64(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::U8(arr) => {
                    let result = arr.mapv(|x| op(scalar, f64::from(x)) as u8);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::U8(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::U16(arr) => {
                    let result = arr.mapv(|x| op(scalar, f64::from(x)) as u16);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::U16(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::U32(arr) => {
                    let result = arr.mapv(|x| op(scalar, f64::from(x)) as u32);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::U32(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::U64(arr) => {
                    let result = arr.mapv(|x| op(scalar, x as f64) as u64);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::U64(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::F32(arr) => {
                    let result = arr.mapv(|x| op(scalar, f64::from(x)) as f32);
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::F32(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::F64(arr) => {
                    let result = arr.mapv(|x| op(scalar, x));
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::F64(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::Complex64(arr) => {
                    // Treat scalar as complex: scalar + 0i
                    let s = Complex64::new(scalar, 0.0);
                    let result = arr.mapv(|x| {
                        let x64 = Complex64::new(f64::from(x.re), f64::from(x.im));
                        let res = match op_name {
                            "subtract" => s - x64,
                            "divide" => s / x64,
                            "power" => s.powc(x64),
                            _ => Complex64::new(
                                op(scalar, f64::from(x.re)),
                                op(scalar, f64::from(x.im)),
                            ),
                        };
                        Complex32::new(res.re as f32, res.im as f32)
                    });
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::Complex64(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::Complex128(arr) => {
                    // Treat scalar as complex: scalar + 0i
                    let s = Complex64::new(scalar, 0.0);
                    let result = arr.mapv(|x| match op_name {
                        "subtract" => s - x,
                        "divide" => s / x,
                        "power" => s.powc(x),
                        _ => Complex64::new(op(scalar, x.re), op(scalar, x.im)),
                    });
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::Complex128(result),
                        },
                    )?
                    .into_any())
                }
                ArrayData::Pauli(_) => Err(pyo3::exceptions::PyTypeError::new_err(
                    "Arithmetic operations not supported on Pauli arrays",
                )),
                ArrayData::PauliString(_) => Err(pyo3::exceptions::PyTypeError::new_err(
                    "Arithmetic operations not supported on PauliString arrays",
                )),
            }
        } else if let Ok(complex_scalar) = other.cast::<pyo3::types::PyComplex>() {
            // Complex scalar reverse operation: complex_scalar op array
            let c_real = complex_scalar.real();
            let c_imag = complex_scalar.imag();
            let c = Complex64::new(c_real, c_imag);

            let complex_rev_op = |c: Complex64, x: Complex64| -> PyResult<Complex64> {
                match op_name {
                    "add" => Ok(c + x),
                    "subtract" => Ok(c - x),
                    "multiply" => Ok(c * x),
                    "divide" => Ok(c / x),
                    "power" => Ok(c.powc(x)),
                    _ => Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
                        "Reverse complex scalar {op_name} is not implemented"
                    ))),
                }
            };

            match &self.data {
                ArrayData::Complex64(arr) => {
                    let result: PyResult<Vec<Complex32>> = arr
                        .iter()
                        .map(|&x| {
                            let x64 = Complex64::new(f64::from(x.re), f64::from(x.im));
                            let res = complex_rev_op(c, x64)?;
                            Ok(Complex32::new(res.re as f32, res.im as f32))
                        })
                        .collect();
                    let result_vec = result?;
                    let result_arr =
                        ArrayD::from_shape_vec(arr.raw_dim(), result_vec).map_err(|e| {
                            pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                        })?;
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::Complex64(result_arr),
                        },
                    )?
                    .into_any())
                }
                ArrayData::Complex128(arr) => {
                    let result: PyResult<Vec<Complex64>> =
                        arr.iter().map(|&x| complex_rev_op(c, x)).collect();
                    let result_vec = result?;
                    let result_arr =
                        ArrayD::from_shape_vec(arr.raw_dim(), result_vec).map_err(|e| {
                            pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                        })?;
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::Complex128(result_arr),
                        },
                    )?
                    .into_any())
                }
                ArrayData::F64(arr) => {
                    // Promote F64 to Complex128
                    let result: PyResult<Vec<Complex64>> = arr
                        .iter()
                        .map(|&x| {
                            let x_c = Complex64::new(x, 0.0);
                            complex_rev_op(c, x_c)
                        })
                        .collect();
                    let result_vec = result?;
                    let result_arr =
                        ArrayD::from_shape_vec(arr.raw_dim(), result_vec).map_err(|e| {
                            pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}"))
                        })?;
                    Ok(Py::new(
                        py,
                        Array {
                            data: ArrayData::Complex128(result_arr),
                        },
                    )?
                    .into_any())
                }
                _ => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "Reverse complex scalar {op_name} is not supported for this dtype"
                ))),
            }
        } else {
            Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Unsupported operand type for reverse {op_name}"
            )))
        }
    }

    /// Produce the element-wise equality result shared by `__eq__` and `array_equal`.
    #[allow(clippy::float_cmp)] // Exact equality is intentional for NumPy compatibility.
    fn equality_data(&self, other: &Array, negate: bool, equal_nan: bool) -> PyResult<ArrayData> {
        if self.data.shape() != other.data.shape() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "cannot compare arrays with shapes {:?} and {:?}",
                self.data.shape(),
                other.data.shape()
            )));
        }

        let left_dtype = self.data.dtype();
        let right_dtype = other.data.dtype();
        if left_dtype != right_dtype
            && let (Some(left), Some(right)) =
                (self.data.to_i128_array(), other.data.to_i128_array())
        {
            let result = ndarray::Zip::from(&left)
                .and(&right)
                .map_collect(|left, right| {
                    let equal = left == right;
                    if negate { !equal } else { equal }
                });
            return Ok(ArrayData::Bool(result));
        }

        let (left, right) = if left_dtype == right_dtype {
            (self, other)
        } else {
            let comparison_dtype = left_dtype.comparison_dtype(right_dtype).ok_or_else(|| {
                pyo3::exceptions::PyTypeError::new_err(format!(
                    "Cannot compare {left_dtype:?} with {right_dtype:?}"
                ))
            })?;
            return self.astype(comparison_dtype)?.equality_data(
                &other.astype(comparison_dtype)?,
                negate,
                equal_nan,
            );
        };

        macro_rules! eq_impl {
            ($a:expr, $b:expr) => {{
                let result = if negate {
                    ndarray::Zip::from($a).and($b).map_collect(|a, b| a != b)
                } else {
                    ndarray::Zip::from($a).and($b).map_collect(|a, b| a == b)
                };
                Ok(ArrayData::Bool(result))
            }};
        }
        macro_rules! eq_nan_impl {
            ($a:expr, $b:expr, $is_nan:expr) => {{
                let result = ndarray::Zip::from($a).and($b).map_collect(|a, b| {
                    let equal = a == b || (equal_nan && $is_nan(a) && $is_nan(b));
                    if negate { !equal } else { equal }
                });
                Ok(ArrayData::Bool(result))
            }};
        }
        macro_rules! eq_with_impl {
            ($a:expr, $b:expr, $equals:expr) => {{
                let result = ndarray::Zip::from($a).and($b).map_collect(|a, b| {
                    let equal = $equals(a, b);
                    if negate { !equal } else { equal }
                });
                Ok(ArrayData::Bool(result))
            }};
        }
        match (&left.data, &right.data) {
            (ArrayData::F64(a), ArrayData::F64(b)) => {
                eq_nan_impl!(a, b, |value: &f64| value.is_nan())
            }
            (ArrayData::F32(a), ArrayData::F32(b)) => {
                eq_nan_impl!(a, b, |value: &f32| value.is_nan())
            }
            (ArrayData::I64(a), ArrayData::I64(b)) => eq_impl!(a, b),
            (ArrayData::I32(a), ArrayData::I32(b)) => eq_impl!(a, b),
            (ArrayData::Bool(a), ArrayData::Bool(b)) => eq_impl!(a, b),
            (ArrayData::Complex128(a), ArrayData::Complex128(b)) => {
                eq_nan_impl!(a, b, |value: &Complex64| value.re.is_nan()
                    || value.im.is_nan())
            }
            (ArrayData::Complex64(a), ArrayData::Complex64(b)) => {
                eq_nan_impl!(a, b, |value: &Complex32| value.re.is_nan()
                    || value.im.is_nan())
            }
            (ArrayData::U64(a), ArrayData::U64(b)) => eq_impl!(a, b),
            (ArrayData::U32(a), ArrayData::U32(b)) => eq_impl!(a, b),
            (ArrayData::U16(a), ArrayData::U16(b)) => eq_impl!(a, b),
            (ArrayData::U8(a), ArrayData::U8(b)) => eq_impl!(a, b),
            (ArrayData::I16(a), ArrayData::I16(b)) => eq_impl!(a, b),
            (ArrayData::I8(a), ArrayData::I8(b)) => eq_impl!(a, b),
            (ArrayData::Pauli(a), ArrayData::Pauli(b)) => eq_impl!(a, b),
            (ArrayData::PauliString(a), ArrayData::PauliString(b)) => {
                eq_with_impl!(a, b, |left: &PauliString, right: &PauliString| left.inner
                    == right.inner)
            }
            _ => unreachable!("comparison operands were normalized to a common dtype"),
        }
    }

    /// Return whether two arrays have exactly equal shapes and values.
    pub(crate) fn array_equal(&self, other: &Array, equal_nan: bool) -> PyResult<bool> {
        if self.data.shape() != other.data.shape() {
            return Ok(false);
        }

        let left_dtype = self.data.dtype();
        let right_dtype = other.data.dtype();
        if left_dtype != right_dtype
            && (left_dtype.comparison_dtype(right_dtype).is_none()
                || right_dtype.comparison_dtype(left_dtype).is_none())
        {
            return Ok(false);
        }

        let ArrayData::Bool(equal) = self.equality_data(other, false, equal_nan)? else {
            unreachable!("element-wise equality always returns a boolean array")
        };
        Ok(equal.iter().all(|value| *value))
    }

    /// Helper for element-wise Array == Array (or !=) comparison.
    /// `negate`: if true, returns != instead of ==.
    fn eq_array(&self, other: &Array, py: Python<'_>, negate: bool) -> PyResult<Py<PyAny>> {
        let data = self.equality_data(other, negate, false)?;
        Ok(Py::new(py, Array { data })?.into_any())
    }

    /// Helper for matrix multiplication (used by __mul__, dot, etc.)
    fn matmul_impl(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let other_arr = other.extract::<PyRef<Array>>()?;
        self.matmul_impl_inner(&other_arr, py)
    }

    /// Inner matrix multiplication on two Array references
    fn matmul_impl_inner(&self, other: &Array, py: Python<'_>) -> PyResult<Py<PyAny>> {
        // Helper to do 2D dot product for a given element type
        macro_rules! matmul_same {
            ($a:expr, $b:expr, $variant:ident) => {{
                let a2 = $a.clone().into_dimensionality::<Ix2>().map_err(|_| {
                    pyo3::exceptions::PyValueError::new_err("matmul requires 2D arrays")
                })?;
                let b2 = $b.clone().into_dimensionality::<Ix2>().map_err(|_| {
                    pyo3::exceptions::PyValueError::new_err("matmul requires 2D arrays")
                })?;
                let result = a2.dot(&b2).into_dyn();
                Ok(Py::new(
                    py,
                    Array {
                        data: ArrayData::$variant(result),
                    },
                )?
                .into_any())
            }};
        }

        match (&self.data, &other.data) {
            (ArrayData::F64(a), ArrayData::F64(b)) => matmul_same!(a, b, F64),
            (ArrayData::F32(a), ArrayData::F32(b)) => matmul_same!(a, b, F32),
            (ArrayData::Complex128(a), ArrayData::Complex128(b)) => matmul_same!(a, b, Complex128),
            (ArrayData::Complex64(a), ArrayData::Complex64(b)) => matmul_same!(a, b, Complex64),
            // Cross-type: promote F64 -> Complex128
            (ArrayData::Complex128(a), ArrayData::F64(b)) => {
                let b_c = b.mapv(|x| Complex64::new(x, 0.0));
                matmul_same!(a, b_c, Complex128)
            }
            (ArrayData::F64(a), ArrayData::Complex128(b)) => {
                let a_c = a.mapv(|x| Complex64::new(x, 0.0));
                matmul_same!(a_c, b, Complex128)
            }
            // Integer types: promote to F64
            (ArrayData::I64(a), ArrayData::I64(b)) => {
                let a_f = a.mapv(|x| x as f64);
                let b_f = b.mapv(|x| x as f64);
                matmul_same!(a_f, b_f, F64)
            }
            _ => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "matmul not supported for {:?} * {:?}",
                self.data.dtype(),
                other.data.dtype()
            ))),
        }
    }

    /// Helper for Kronecker product (used by __and__ and __rand__)
    fn kron_impl(&self, other: &Array, py: Python<'_>) -> PyResult<Py<PyAny>> {
        macro_rules! to_2d {
            ($arr:expr) => {
                $arr.clone().into_dimensionality::<Ix2>().map_err(|_| {
                    pyo3::exceptions::PyValueError::new_err("kron requires 2D arrays")
                })?
            };
        }

        let result_data = match (&self.data, &other.data) {
            (ArrayData::F64(a), ArrayData::F64(b)) => {
                ArrayData::F64(pecos_num::linalg::kron(&to_2d!(a), &to_2d!(b)).into_dyn())
            }
            (ArrayData::Complex128(a), ArrayData::Complex128(b)) => {
                ArrayData::Complex128(pecos_num::linalg::kron(&to_2d!(a), &to_2d!(b)).into_dyn())
            }
            (ArrayData::Complex128(a), ArrayData::F64(b)) => {
                let b_c = b.mapv(|x| Complex64::new(x, 0.0));
                ArrayData::Complex128(pecos_num::linalg::kron(&to_2d!(a), &to_2d!(b_c)).into_dyn())
            }
            (ArrayData::F64(a), ArrayData::Complex128(b)) => {
                let a_c = a.mapv(|x| Complex64::new(x, 0.0));
                ArrayData::Complex128(pecos_num::linalg::kron(&to_2d!(a_c), &to_2d!(b)).into_dyn())
            }
            _ => {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "kron not supported for {:?} and {:?}",
                    self.data.dtype(),
                    other.data.dtype()
                )));
            }
        };
        Ok(Py::new(py, Array::new(result_data))?.into_any())
    }

    /// Helper method for comparison operations: self op other
    /// Always returns a float64 array with 1.0 for True and 0.0 for False
    /// F is a closure that performs the comparison (e.g., |a, b| if a > b { 1.0 } else { 0.0 })
    fn comparison_op<F>(
        &self,
        other: &Bound<'_, PyAny>,
        py: Python<'_>,
        op: F,
        op_name: &str,
    ) -> PyResult<Py<PyAny>>
    where
        F: Fn(f64, f64) -> f64 + Copy,
    {
        // Try to extract as f64 scalar first
        if let Ok(scalar) = other.extract::<f64>() {
            // Scalar comparison: apply to all elements, always return float64 array
            match &self.data {
                ArrayData::Bool(_) => Err(pyo3::exceptions::PyTypeError::new_err(
                    "Comparison operations with numeric scalars not supported on boolean arrays",
                )),
                ArrayData::I8(arr) => {
                    let result = arr.mapv(|x| op(f64::from(x), scalar));
                    Ok(Py::new(py, Array::from_array_f64(result))?.into_any())
                }
                ArrayData::I16(arr) => {
                    let result = arr.mapv(|x| op(f64::from(x), scalar));
                    Ok(Py::new(py, Array::from_array_f64(result))?.into_any())
                }
                ArrayData::I32(arr) => {
                    let result = arr.mapv(|x| op(f64::from(x), scalar));
                    Ok(Py::new(py, Array::from_array_f64(result))?.into_any())
                }
                ArrayData::I64(arr) => {
                    let result = arr.mapv(|x| op(x as f64, scalar));
                    Ok(Py::new(py, Array::from_array_f64(result))?.into_any())
                }
                ArrayData::U8(arr) => {
                    let result = arr.mapv(|x| op(f64::from(x), scalar));
                    Ok(Py::new(py, Array::from_array_f64(result))?.into_any())
                }
                ArrayData::U16(arr) => {
                    let result = arr.mapv(|x| op(f64::from(x), scalar));
                    Ok(Py::new(py, Array::from_array_f64(result))?.into_any())
                }
                ArrayData::U32(arr) => {
                    let result = arr.mapv(|x| op(f64::from(x), scalar));
                    Ok(Py::new(py, Array::from_array_f64(result))?.into_any())
                }
                ArrayData::U64(arr) => {
                    let result = arr.mapv(|x| op(x as f64, scalar));
                    Ok(Py::new(py, Array::from_array_f64(result))?.into_any())
                }
                ArrayData::F32(arr) => {
                    let result = arr.mapv(|x| op(f64::from(x), scalar));
                    Ok(Py::new(py, Array::from_array_f64(result))?.into_any())
                }
                ArrayData::F64(arr) => {
                    let result = arr.mapv(|x| op(x, scalar));
                    Ok(Py::new(py, Array::from_array_f64(result))?.into_any())
                }
                ArrayData::Complex64(_) | ArrayData::Complex128(_) => {
                    Err(pyo3::exceptions::PyTypeError::new_err(format!(
                        "Comparison {op_name} not supported for complex arrays"
                    )))
                }
                ArrayData::Pauli(_) => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "Comparison {op_name} not supported for Pauli arrays"
                ))),
                ArrayData::PauliString(_) => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "Comparison {op_name} not supported for PauliString arrays"
                ))),
            }
        } else {
            Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Unsupported operand type for comparison {op_name}"
            )))
        }
    }

    /// Parse a Python slice object into (start, end, step) for a given axis size
    /// This properly handles:
    /// - Negative indices (converted to positive)
    /// - None values (replaced with defaults)
    /// - Out of bounds clamping
    /// - Step direction validation
    ///
    /// IMPORTANT: For negative-step slices with default bounds, `slice.indices()`
    /// returns stop=-1 (meaning "one past the beginning"). When used with ndarray
    /// slicing, we need to handle this specially to avoid misinterpretation as
    /// negative indexing.
    ///
    /// Returns: (start, stop, step, `needs_special_handling`)
    /// - `needs_special_handling=true` means stop should be treated as None (go to beginning)
    fn parse_slice(
        slice: &Bound<'_, PySlice>,
        axis_size: usize,
    ) -> PyResult<(isize, isize, isize)> {
        let indices: PySliceIndices = slice.indices(axis_size as isize)?;

        // For negative steps, if stop=-1, this indicates we should slice all the
        // way to the beginning. Python's slice.indices() returns stop=-1 which works
        // with range() but causes problems with ndarray's slice indexing where -1
        // means "second-to-last element", not "one past the beginning".
        //
        // We handle this by converting stop=-1 to a sentinel value that calling
        // code can recognize and handle appropriately.

        Ok((indices.start, indices.stop, indices.step))
    }

    /// Apply 1D slice assignment
    /// This leverages ndarray's built-in mutable slicing capabilities
    /// Only supports 1D arrays for now
    ///
    /// The value can be:
    /// - A scalar (broadcast to all elements in the slice)
    /// - A numpy array matching the slice shape
    fn apply_1d_slice_assignment(
        &mut self,
        start: usize,
        stop: usize,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        // Apply 1D slice assignment based on data type
        // Use ndarray's slice_mut() with Slice::from() for unit-step slicing
        match &mut self.data {
            ArrayData::Bool(arr) => {
                let slice = Slice::from(start..stop);
                let mut view = arr.slice_mut(ndarray::s![slice]);
                if let Ok(scalar_val) = value.extract::<bool>() {
                    view.fill(scalar_val);
                } else if let Ok(np_arr) = crate::array_buffer::extract_bool_array(value) {
                    view.assign(&np_arr);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::I8(arr) => {
                let slice = Slice::from(start..stop);
                let mut view = arr.slice_mut(ndarray::s![slice]);
                if let Ok(scalar_val) = value.extract::<i8>() {
                    view.fill(scalar_val);
                } else if let Ok(np_arr) = crate::array_buffer::extract_i8_array(value) {
                    view.assign(&np_arr);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::I16(arr) => {
                let slice = Slice::from(start..stop);
                let mut view = arr.slice_mut(ndarray::s![slice]);
                if let Ok(scalar_val) = value.extract::<i16>() {
                    view.fill(scalar_val);
                } else if let Ok(np_arr) = crate::array_buffer::extract_i16_array(value) {
                    view.assign(&np_arr);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::I32(arr) => {
                let slice = Slice::from(start..stop);
                let mut view = arr.slice_mut(ndarray::s![slice]);
                if let Ok(scalar_val) = value.extract::<i32>() {
                    view.fill(scalar_val);
                } else if let Ok(np_arr) = crate::array_buffer::extract_i32_array(value) {
                    view.assign(&np_arr);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::I64(arr) => {
                let slice = Slice::from(start..stop);
                let mut view = arr.slice_mut(ndarray::s![slice]);
                if let Ok(scalar_val) = value.extract::<i64>() {
                    view.fill(scalar_val);
                } else if let Ok(np_arr) = crate::array_buffer::extract_i64_array(value) {
                    view.assign(&np_arr);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::U8(arr) => {
                let slice = Slice::from(start..stop);
                let mut view = arr.slice_mut(ndarray::s![slice]);
                if let Ok(scalar_val) = value.extract::<u8>() {
                    view.fill(scalar_val);
                } else if let Ok(np_arr) = crate::array_buffer::extract_u8_array(value) {
                    view.assign(&np_arr);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::U16(arr) => {
                let slice = Slice::from(start..stop);
                let mut view = arr.slice_mut(ndarray::s![slice]);
                if let Ok(scalar_val) = value.extract::<u16>() {
                    view.fill(scalar_val);
                } else if let Ok(np_arr) = crate::array_buffer::extract_u16_array(value) {
                    view.assign(&np_arr);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::U32(arr) => {
                let slice = Slice::from(start..stop);
                let mut view = arr.slice_mut(ndarray::s![slice]);
                if let Ok(scalar_val) = value.extract::<u32>() {
                    view.fill(scalar_val);
                } else if let Ok(np_arr) = crate::array_buffer::extract_u32_array(value) {
                    view.assign(&np_arr);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::U64(arr) => {
                let slice = Slice::from(start..stop);
                let mut view = arr.slice_mut(ndarray::s![slice]);
                if let Ok(scalar_val) = value.extract::<u64>() {
                    view.fill(scalar_val);
                } else if let Ok(np_arr) = crate::array_buffer::extract_u64_array(value) {
                    view.assign(&np_arr);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::F32(arr) => {
                let slice = Slice::from(start..stop);
                let mut view = arr.slice_mut(ndarray::s![slice]);
                if let Ok(scalar_val) = value.extract::<f32>() {
                    view.fill(scalar_val);
                } else if let Ok(np_arr) = crate::array_buffer::extract_f32_array(value) {
                    view.assign(&np_arr);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::F64(arr) => {
                let slice = Slice::from(start..stop);
                let mut view = arr.slice_mut(ndarray::s![slice]);
                if let Ok(scalar_val) = value.extract::<f64>() {
                    view.fill(scalar_val);
                } else if let Ok(np_arr) = crate::array_buffer::extract_f64_array(value) {
                    view.assign(&np_arr);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::Complex64(arr) => {
                let slice = Slice::from(start..stop);
                let mut view = arr.slice_mut(ndarray::s![slice]);
                if let Ok(scalar_val) = value.extract::<num_complex::Complex<f32>>() {
                    view.fill(scalar_val);
                } else if let Ok(np_arr) = crate::array_buffer::extract_complex32_array(value) {
                    view.assign(&np_arr);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::Complex128(arr) => {
                let slice = Slice::from(start..stop);
                let mut view = arr.slice_mut(ndarray::s![slice]);
                if let Ok(scalar_val) = value.extract::<num_complex::Complex<f64>>() {
                    view.fill(scalar_val);
                } else if let Ok(np_arr) = crate::array_buffer::extract_complex64_array(value) {
                    view.assign(&np_arr);
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::Pauli(_) => {
                return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                    "Slice assignment not yet implemented for Pauli arrays",
                ));
            }
            ArrayData::PauliString(_) => {
                return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                    "Slice assignment not yet implemented for PauliString arrays",
                ));
            }
        }

        Ok(())
    }

    /// Apply 1D slice assignment with arbitrary step support
    /// Handles both unit-step (step=1) and non-unit step slicing
    ///
    /// For unit steps, uses ndarray's built-in `slice_mut()` for efficiency.
    /// For non-unit steps, manually iterates through indices.
    ///
    /// The value can be:
    /// - A scalar (broadcast to all elements in the slice)
    /// - A numpy array matching the slice shape
    fn apply_1d_slice_assignment_with_step(
        &mut self,
        start: isize,
        stop: isize,
        step: isize,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        // Handle unit-step case efficiently using existing method
        if step == 1 {
            let start_usize = start.max(0) as usize;
            let stop_usize = stop.max(0) as usize;
            return self.apply_1d_slice_assignment(start_usize, stop_usize, value);
        }

        // Handle non-unit step case by manually iterating through indices
        // Generate the list of indices: start, start+step, start+2*step, ..., < stop
        #[allow(clippy::maybe_infinite_iter)] // False positive: iteration is bounded by take_while
        let indices: Vec<usize> = if step > 0 {
            (0..)
                .map(|i| start + i * step)
                .take_while(|&idx| idx < stop)
                .map(|idx| idx as usize)
                .collect()
        } else {
            // Negative step
            (0..)
                .map(|i| start + i * step)
                .take_while(|&idx| idx > stop)
                .map(|idx| idx as usize)
                .collect()
        };

        if indices.is_empty() {
            return Ok(()); // Nothing to assign
        }

        // Apply assignment based on data type
        match &mut self.data {
            ArrayData::Bool(arr) => {
                if let Ok(scalar_val) = value.extract::<bool>() {
                    for &idx in &indices {
                        arr[idx] = scalar_val;
                    }
                } else if let Ok(np_arr) = crate::array_buffer::extract_bool_array(value) {
                    if np_arr.len() != indices.len() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Array length {} does not match slice length {}",
                            np_arr.len(),
                            indices.len()
                        )));
                    }
                    for (i, &idx) in indices.iter().enumerate() {
                        arr[idx] = np_arr[i];
                    }
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::I8(arr) => {
                if let Ok(scalar_val) = value.extract::<i8>() {
                    for &idx in &indices {
                        arr[idx] = scalar_val;
                    }
                } else if let Ok(np_arr) = crate::array_buffer::extract_i8_array(value) {
                    let np_slice = np_arr.view();
                    if np_slice.len() != indices.len() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Shape mismatch: cannot assign array of length {} to slice of length {}",
                            np_slice.len(),
                            indices.len()
                        )));
                    }
                    for (i, &idx) in indices.iter().enumerate() {
                        arr[idx] = np_slice[i];
                    }
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::I16(arr) => {
                if let Ok(scalar_val) = value.extract::<i16>() {
                    for &idx in &indices {
                        arr[idx] = scalar_val;
                    }
                } else if let Ok(np_arr) = crate::array_buffer::extract_i16_array(value) {
                    let np_slice = np_arr.view();
                    if np_slice.len() != indices.len() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Shape mismatch: cannot assign array of length {} to slice of length {}",
                            np_slice.len(),
                            indices.len()
                        )));
                    }
                    for (i, &idx) in indices.iter().enumerate() {
                        arr[idx] = np_slice[i];
                    }
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::I32(arr) => {
                if let Ok(scalar_val) = value.extract::<i32>() {
                    for &idx in &indices {
                        arr[idx] = scalar_val;
                    }
                } else if let Ok(np_arr) = crate::array_buffer::extract_i32_array(value) {
                    let np_slice = np_arr.view();
                    if np_slice.len() != indices.len() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Shape mismatch: cannot assign array of length {} to slice of length {}",
                            np_slice.len(),
                            indices.len()
                        )));
                    }
                    for (i, &idx) in indices.iter().enumerate() {
                        arr[idx] = np_slice[i];
                    }
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::I64(arr) => {
                if let Ok(scalar_val) = value.extract::<i64>() {
                    for &idx in &indices {
                        arr[idx] = scalar_val;
                    }
                } else if let Ok(np_arr) = crate::array_buffer::extract_i64_array(value) {
                    let np_slice = np_arr.view();
                    if np_slice.len() != indices.len() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Shape mismatch: cannot assign array of length {} to slice of length {}",
                            np_slice.len(),
                            indices.len()
                        )));
                    }
                    for (i, &idx) in indices.iter().enumerate() {
                        arr[idx] = np_slice[i];
                    }
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::U8(arr) => {
                if let Ok(scalar_val) = value.extract::<u8>() {
                    for &idx in &indices {
                        arr[idx] = scalar_val;
                    }
                } else if let Ok(np_arr) = crate::array_buffer::extract_u8_array(value) {
                    let np_slice = np_arr.view();
                    if np_slice.len() != indices.len() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Shape mismatch: cannot assign array of length {} to slice of length {}",
                            np_slice.len(),
                            indices.len()
                        )));
                    }
                    for (i, &idx) in indices.iter().enumerate() {
                        arr[idx] = np_slice[i];
                    }
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::U16(arr) => {
                if let Ok(scalar_val) = value.extract::<u16>() {
                    for &idx in &indices {
                        arr[idx] = scalar_val;
                    }
                } else if let Ok(np_arr) = crate::array_buffer::extract_u16_array(value) {
                    let np_slice = np_arr.view();
                    if np_slice.len() != indices.len() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Shape mismatch: cannot assign array of length {} to slice of length {}",
                            np_slice.len(),
                            indices.len()
                        )));
                    }
                    for (i, &idx) in indices.iter().enumerate() {
                        arr[idx] = np_slice[i];
                    }
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::U32(arr) => {
                if let Ok(scalar_val) = value.extract::<u32>() {
                    for &idx in &indices {
                        arr[idx] = scalar_val;
                    }
                } else if let Ok(np_arr) = crate::array_buffer::extract_u32_array(value) {
                    let np_slice = np_arr.view();
                    if np_slice.len() != indices.len() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Shape mismatch: cannot assign array of length {} to slice of length {}",
                            np_slice.len(),
                            indices.len()
                        )));
                    }
                    for (i, &idx) in indices.iter().enumerate() {
                        arr[idx] = np_slice[i];
                    }
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::U64(arr) => {
                if let Ok(scalar_val) = value.extract::<u64>() {
                    for &idx in &indices {
                        arr[idx] = scalar_val;
                    }
                } else if let Ok(np_arr) = crate::array_buffer::extract_u64_array(value) {
                    let np_slice = np_arr.view();
                    if np_slice.len() != indices.len() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Shape mismatch: cannot assign array of length {} to slice of length {}",
                            np_slice.len(),
                            indices.len()
                        )));
                    }
                    for (i, &idx) in indices.iter().enumerate() {
                        arr[idx] = np_slice[i];
                    }
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::F32(arr) => {
                if let Ok(scalar_val) = value.extract::<f32>() {
                    for &idx in &indices {
                        arr[idx] = scalar_val;
                    }
                } else if let Ok(np_arr) = crate::array_buffer::extract_f32_array(value) {
                    let np_slice = np_arr.view();
                    if np_slice.len() != indices.len() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Shape mismatch: cannot assign array of length {} to slice of length {}",
                            np_slice.len(),
                            indices.len()
                        )));
                    }
                    for (i, &idx) in indices.iter().enumerate() {
                        arr[idx] = np_slice[i];
                    }
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::F64(arr) => {
                if let Ok(scalar_val) = value.extract::<f64>() {
                    for &idx in &indices {
                        arr[idx] = scalar_val;
                    }
                } else if let Ok(np_arr) = crate::array_buffer::extract_f64_array(value) {
                    let np_slice = np_arr.view();
                    if np_slice.len() != indices.len() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Shape mismatch: cannot assign array of length {} to slice of length {}",
                            np_slice.len(),
                            indices.len()
                        )));
                    }
                    for (i, &idx) in indices.iter().enumerate() {
                        arr[idx] = np_slice[i];
                    }
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::Complex64(arr) => {
                if let Ok(scalar_val) = value.extract::<Complex32>() {
                    for &idx in &indices {
                        arr[idx] = scalar_val;
                    }
                } else if let Ok(np_arr) = crate::array_buffer::extract_complex32_array(value) {
                    let np_slice = np_arr.view();
                    if np_slice.len() != indices.len() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Shape mismatch: cannot assign array of length {} to slice of length {}",
                            np_slice.len(),
                            indices.len()
                        )));
                    }
                    for (i, &idx) in indices.iter().enumerate() {
                        arr[idx] = np_slice[i];
                    }
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::Complex128(arr) => {
                if let Ok(scalar_val) = value.extract::<Complex64>() {
                    for &idx in &indices {
                        arr[idx] = scalar_val;
                    }
                } else if let Ok(np_arr) = crate::array_buffer::extract_complex64_array(value) {
                    let np_slice = np_arr.view();
                    if np_slice.len() != indices.len() {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Shape mismatch: cannot assign array of length {} to slice of length {}",
                            np_slice.len(),
                            indices.len()
                        )));
                    }
                    for (i, &idx) in indices.iter().enumerate() {
                        arr[idx] = np_slice[i];
                    }
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "Value must be a scalar or array matching the slice shape and dtype",
                    ));
                }
            }
            ArrayData::Pauli(_) => {
                return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                    "Fancy indexing assignment not yet implemented for Pauli arrays",
                ));
            }
            ArrayData::PauliString(_) => {
                return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                    "Fancy indexing assignment not yet implemented for PauliString arrays",
                ));
            }
        }

        Ok(())
    }

    /// Apply multi-dimensional slicing using iterative `slice_axis()`
    /// This leverages ndarray's built-in slicing capabilities
    /// Supports arbitrary step sizes including negative steps
    fn apply_multidim_slicing(
        &self,
        slices: Vec<(usize, isize, isize, isize)>, // (axis, start, stop, step)
    ) -> PyResult<Self> {
        // Apply slices iteratively using ndarray's slice_axis()
        // For negative steps, we convert to forward slice + invert_axis
        match &self.data {
            ArrayData::Bool(arr) => {
                let mut result = arr.clone();
                for (axis, start, stop, step) in slices {
                    if step < 0 {
                        // ndarray's Slice doesn't match NumPy for negative steps
                        // We need to manually implement NumPy's behavior:
                        // 1. Slice forward [stop+1, start+1] with step=1
                        // 2. Reverse the axis
                        // 3. Apply step magnitude if > 1
                        let actual_start = if stop == -1 { 0 } else { stop + 1 };
                        let actual_end = start + 1;
                        let slice_info = Slice::new(actual_start, Some(actual_end), 1);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                        result.invert_axis(Axis(axis));

                        // Now apply step magnitude if it's not -1
                        let step_magnitude = step.abs();
                        if step_magnitude > 1 {
                            let slice_stepped = Slice::new(0, None, step_magnitude);
                            result = result.slice_axis(Axis(axis), slice_stepped).to_owned();
                        }
                    } else {
                        let slice_info = Slice::new(start, Some(stop), step);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                    }
                }
                Ok(Array {
                    data: ArrayData::Bool(result),
                })
            }
            ArrayData::I8(arr) => {
                let mut result = arr.clone();
                for (axis, start, stop, step) in slices {
                    if step < 0 {
                        // ndarray's Slice doesn't match NumPy for negative steps
                        // We need to manually implement NumPy's behavior:
                        // 1. Slice forward [stop+1, start+1] with step=1
                        // 2. Reverse the axis
                        // 3. Apply step magnitude if > 1
                        let actual_start = if stop == -1 { 0 } else { stop + 1 };
                        let actual_end = start + 1;
                        let slice_info = Slice::new(actual_start, Some(actual_end), 1);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                        result.invert_axis(Axis(axis));

                        // Now apply step magnitude if it's not -1
                        let step_magnitude = step.abs();
                        if step_magnitude > 1 {
                            let slice_stepped = Slice::new(0, None, step_magnitude);
                            result = result.slice_axis(Axis(axis), slice_stepped).to_owned();
                        }
                    } else {
                        let slice_info = Slice::new(start, Some(stop), step);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                    }
                }
                Ok(Array {
                    data: ArrayData::I8(result),
                })
            }
            ArrayData::I16(arr) => {
                let mut result = arr.clone();
                for (axis, start, stop, step) in slices {
                    if step < 0 {
                        // ndarray's Slice doesn't match NumPy for negative steps
                        // We need to manually implement NumPy's behavior:
                        // 1. Slice forward [stop+1, start+1] with step=1
                        // 2. Reverse the axis
                        // 3. Apply step magnitude if > 1
                        let actual_start = if stop == -1 { 0 } else { stop + 1 };
                        let actual_end = start + 1;
                        let slice_info = Slice::new(actual_start, Some(actual_end), 1);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                        result.invert_axis(Axis(axis));

                        // Now apply step magnitude if it's not -1
                        let step_magnitude = step.abs();
                        if step_magnitude > 1 {
                            let slice_stepped = Slice::new(0, None, step_magnitude);
                            result = result.slice_axis(Axis(axis), slice_stepped).to_owned();
                        }
                    } else {
                        let slice_info = Slice::new(start, Some(stop), step);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                    }
                }
                Ok(Array {
                    data: ArrayData::I16(result),
                })
            }
            ArrayData::I32(arr) => {
                let mut result = arr.clone();
                for (axis, start, stop, step) in slices {
                    if step < 0 {
                        // ndarray's Slice doesn't match NumPy for negative steps
                        // We need to manually implement NumPy's behavior:
                        // 1. Slice forward [stop+1, start+1] with step=1
                        // 2. Reverse the axis
                        // 3. Apply step magnitude if > 1
                        let actual_start = if stop == -1 { 0 } else { stop + 1 };
                        let actual_end = start + 1;
                        let slice_info = Slice::new(actual_start, Some(actual_end), 1);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                        result.invert_axis(Axis(axis));

                        // Now apply step magnitude if it's not -1
                        let step_magnitude = step.abs();
                        if step_magnitude > 1 {
                            let slice_stepped = Slice::new(0, None, step_magnitude);
                            result = result.slice_axis(Axis(axis), slice_stepped).to_owned();
                        }
                    } else {
                        let slice_info = Slice::new(start, Some(stop), step);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                    }
                }
                Ok(Array {
                    data: ArrayData::I32(result),
                })
            }
            ArrayData::I64(arr) => {
                let mut result = arr.clone();
                for (axis, start, stop, step) in slices {
                    if step < 0 {
                        // ndarray's Slice doesn't match NumPy for negative steps
                        // We need to manually implement NumPy's behavior:
                        // 1. Slice forward [stop+1, start+1] with step=1
                        // 2. Reverse the axis
                        // 3. Apply step magnitude if > 1
                        let actual_start = if stop == -1 { 0 } else { stop + 1 };
                        let actual_end = start + 1;
                        let slice_info = Slice::new(actual_start, Some(actual_end), 1);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                        result.invert_axis(Axis(axis));

                        // Now apply step magnitude if it's not -1
                        let step_magnitude = step.abs();
                        if step_magnitude > 1 {
                            let slice_stepped = Slice::new(0, None, step_magnitude);
                            result = result.slice_axis(Axis(axis), slice_stepped).to_owned();
                        }
                    } else {
                        let slice_info = Slice::new(start, Some(stop), step);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                    }
                }
                Ok(Array {
                    data: ArrayData::I64(result),
                })
            }
            ArrayData::U8(arr) => {
                let mut result = arr.clone();
                for (axis, start, stop, step) in slices {
                    if step < 0 {
                        let actual_start = if stop == -1 { 0 } else { stop + 1 };
                        let actual_end = start + 1;
                        let slice_info = Slice::new(actual_start, Some(actual_end), 1);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                        result.invert_axis(Axis(axis));

                        let step_magnitude = step.abs();
                        if step_magnitude > 1 {
                            let slice_stepped = Slice::new(0, None, step_magnitude);
                            result = result.slice_axis(Axis(axis), slice_stepped).to_owned();
                        }
                    } else {
                        let slice_info = Slice::new(start, Some(stop), step);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                    }
                }
                Ok(Array {
                    data: ArrayData::U8(result),
                })
            }
            ArrayData::U16(arr) => {
                let mut result = arr.clone();
                for (axis, start, stop, step) in slices {
                    if step < 0 {
                        let actual_start = if stop == -1 { 0 } else { stop + 1 };
                        let actual_end = start + 1;
                        let slice_info = Slice::new(actual_start, Some(actual_end), 1);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                        result.invert_axis(Axis(axis));

                        let step_magnitude = step.abs();
                        if step_magnitude > 1 {
                            let slice_stepped = Slice::new(0, None, step_magnitude);
                            result = result.slice_axis(Axis(axis), slice_stepped).to_owned();
                        }
                    } else {
                        let slice_info = Slice::new(start, Some(stop), step);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                    }
                }
                Ok(Array {
                    data: ArrayData::U16(result),
                })
            }
            ArrayData::U32(arr) => {
                let mut result = arr.clone();
                for (axis, start, stop, step) in slices {
                    if step < 0 {
                        let actual_start = if stop == -1 { 0 } else { stop + 1 };
                        let actual_end = start + 1;
                        let slice_info = Slice::new(actual_start, Some(actual_end), 1);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                        result.invert_axis(Axis(axis));

                        let step_magnitude = step.abs();
                        if step_magnitude > 1 {
                            let slice_stepped = Slice::new(0, None, step_magnitude);
                            result = result.slice_axis(Axis(axis), slice_stepped).to_owned();
                        }
                    } else {
                        let slice_info = Slice::new(start, Some(stop), step);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                    }
                }
                Ok(Array {
                    data: ArrayData::U32(result),
                })
            }
            ArrayData::U64(arr) => {
                let mut result = arr.clone();
                for (axis, start, stop, step) in slices {
                    if step < 0 {
                        let actual_start = if stop == -1 { 0 } else { stop + 1 };
                        let actual_end = start + 1;
                        let slice_info = Slice::new(actual_start, Some(actual_end), 1);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                        result.invert_axis(Axis(axis));

                        let step_magnitude = step.abs();
                        if step_magnitude > 1 {
                            let slice_stepped = Slice::new(0, None, step_magnitude);
                            result = result.slice_axis(Axis(axis), slice_stepped).to_owned();
                        }
                    } else {
                        let slice_info = Slice::new(start, Some(stop), step);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                    }
                }
                Ok(Array {
                    data: ArrayData::U64(result),
                })
            }
            ArrayData::F32(arr) => {
                let mut result = arr.clone();
                for (axis, start, stop, step) in slices {
                    if step < 0 {
                        // ndarray's Slice doesn't match NumPy for negative steps
                        // We need to manually implement NumPy's behavior:
                        // 1. Slice forward [stop+1, start+1] with step=1
                        // 2. Reverse the axis
                        // 3. Apply step magnitude if > 1
                        let actual_start = if stop == -1 { 0 } else { stop + 1 };
                        let actual_end = start + 1;
                        let slice_info = Slice::new(actual_start, Some(actual_end), 1);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                        result.invert_axis(Axis(axis));

                        // Now apply step magnitude if it's not -1
                        let step_magnitude = step.abs();
                        if step_magnitude > 1 {
                            let slice_stepped = Slice::new(0, None, step_magnitude);
                            result = result.slice_axis(Axis(axis), slice_stepped).to_owned();
                        }
                    } else {
                        let slice_info = Slice::new(start, Some(stop), step);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                    }
                }
                Ok(Array {
                    data: ArrayData::F32(result),
                })
            }
            ArrayData::F64(arr) => {
                let mut result = arr.clone();
                for (axis, start, stop, step) in slices {
                    if step < 0 {
                        // ndarray's Slice doesn't match NumPy for negative steps
                        // We need to manually implement NumPy's behavior:
                        // 1. Slice forward [stop+1, start+1] with step=1
                        // 2. Reverse the axis
                        // 3. Apply step magnitude if > 1
                        let actual_start = if stop == -1 { 0 } else { stop + 1 };
                        let actual_end = start + 1;
                        let slice_info = Slice::new(actual_start, Some(actual_end), 1);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                        result.invert_axis(Axis(axis));

                        // Now apply step magnitude if it's not -1
                        let step_magnitude = step.abs();
                        if step_magnitude > 1 {
                            let slice_stepped = Slice::new(0, None, step_magnitude);
                            result = result.slice_axis(Axis(axis), slice_stepped).to_owned();
                        }
                    } else {
                        let slice_info = Slice::new(start, Some(stop), step);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                    }
                }
                Ok(Array {
                    data: ArrayData::F64(result),
                })
            }
            ArrayData::Complex64(arr) => {
                let mut result = arr.clone();
                for (axis, start, stop, step) in slices {
                    if step < 0 {
                        // ndarray's Slice doesn't match NumPy for negative steps
                        // We need to manually implement NumPy's behavior:
                        // 1. Slice forward [stop+1, start+1] with step=1
                        // 2. Reverse the axis
                        // 3. Apply step magnitude if > 1
                        let actual_start = if stop == -1 { 0 } else { stop + 1 };
                        let actual_end = start + 1;
                        let slice_info = Slice::new(actual_start, Some(actual_end), 1);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                        result.invert_axis(Axis(axis));

                        // Now apply step magnitude if it's not -1
                        let step_magnitude = step.abs();
                        if step_magnitude > 1 {
                            let slice_stepped = Slice::new(0, None, step_magnitude);
                            result = result.slice_axis(Axis(axis), slice_stepped).to_owned();
                        }
                    } else {
                        let slice_info = Slice::new(start, Some(stop), step);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                    }
                }
                Ok(Array {
                    data: ArrayData::Complex64(result),
                })
            }
            ArrayData::Complex128(arr) => {
                let mut result = arr.clone();
                for (axis, start, stop, step) in slices {
                    if step < 0 {
                        // ndarray's Slice doesn't match NumPy for negative steps
                        // We need to manually implement NumPy's behavior:
                        // 1. Slice forward [stop+1, start+1] with step=1
                        // 2. Reverse the axis
                        // 3. Apply step magnitude if > 1
                        let actual_start = if stop == -1 { 0 } else { stop + 1 };
                        let actual_end = start + 1;
                        let slice_info = Slice::new(actual_start, Some(actual_end), 1);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                        result.invert_axis(Axis(axis));

                        // Now apply step magnitude if it's not -1
                        let step_magnitude = step.abs();
                        if step_magnitude > 1 {
                            let slice_stepped = Slice::new(0, None, step_magnitude);
                            result = result.slice_axis(Axis(axis), slice_stepped).to_owned();
                        }
                    } else {
                        let slice_info = Slice::new(start, Some(stop), step);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                    }
                }
                Ok(Array {
                    data: ArrayData::Complex128(result),
                })
            }
            ArrayData::Pauli(arr) => {
                let mut result = arr.clone();
                for (axis, start, stop, step) in slices {
                    if step < 0 {
                        let actual_start = if stop == -1 { 0 } else { stop + 1 };
                        let actual_end = start + 1;
                        let slice_info = Slice::new(actual_start, Some(actual_end), 1);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                        result.invert_axis(Axis(axis));

                        let step_magnitude = step.abs();
                        if step_magnitude > 1 {
                            let slice_stepped = Slice::new(0, None, step_magnitude);
                            result = result.slice_axis(Axis(axis), slice_stepped).to_owned();
                        }
                    } else {
                        let slice_info = Slice::new(start, Some(stop), step);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                    }
                }
                Ok(Array {
                    data: ArrayData::Pauli(result),
                })
            }
            ArrayData::PauliString(arr) => {
                let mut result = arr.clone();
                for (axis, start, stop, step) in slices {
                    if step < 0 {
                        let actual_start = if stop == -1 { 0 } else { stop + 1 };
                        let actual_end = start + 1;
                        let slice_info = Slice::new(actual_start, Some(actual_end), 1);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                        result.invert_axis(Axis(axis));

                        let step_magnitude = step.abs();
                        if step_magnitude > 1 {
                            let slice_stepped = Slice::new(0, None, step_magnitude);
                            result = result.slice_axis(Axis(axis), slice_stepped).to_owned();
                        }
                    } else {
                        let slice_info = Slice::new(start, Some(stop), step);
                        result = result.slice_axis(Axis(axis), slice_info).to_owned();
                    }
                }
                Ok(Array {
                    data: ArrayData::PauliString(result),
                })
            }
        }
    }

    /// Format the array nicely like numpy
    /// For 1D: [1.0, 2.0, 3.0]
    /// For 2D: [[1.0, 2.0]
    ///          [3.0, 4.0]]
    /// For 3D: [[[1, 2], [3, 4]]
    ///          [[5, 6], [7, 8]]]
    fn format_array(&self) -> String {
        match &self.data {
            ArrayData::Bool(arr) => Self::format_array_typed(arr, "bool"),
            ArrayData::F64(arr) => Self::format_array_typed(arr, "float64"),
            ArrayData::F32(arr) => Self::format_array_typed(arr, "float32"),
            ArrayData::I64(arr) => Self::format_array_typed(arr, "int64"),
            ArrayData::I32(arr) => Self::format_array_typed(arr, "int32"),
            ArrayData::I16(arr) => Self::format_array_typed(arr, "int16"),
            ArrayData::I8(arr) => Self::format_array_typed(arr, "int8"),
            ArrayData::U64(arr) => Self::format_array_typed(arr, "uint64"),
            ArrayData::U32(arr) => Self::format_array_typed(arr, "uint32"),
            ArrayData::U16(arr) => Self::format_array_typed(arr, "uint16"),
            ArrayData::U8(arr) => Self::format_array_typed(arr, "uint8"),
            ArrayData::Complex64(arr) => Self::format_array_complex_f32(arr),
            ArrayData::Complex128(arr) => Self::format_array_complex_f64(arr),
            ArrayData::Pauli(arr) => Self::format_array_pauli(arr),
            ArrayData::PauliString(arr) => Self::format_array_paulistring(arr),
        }
    }

    /// Format a typed array (non-complex)
    fn format_array_typed<T: std::fmt::Display>(arr: &ArrayD<T>, dtype_str: &str) -> String {
        let shape = arr.shape();
        let ndim = shape.len();

        match ndim {
            1 => {
                // 1D: [1.0, 2.0, 3.0]
                let elements: Vec<String> = arr.iter().map(|x| format!("{x}")).collect();
                format!("[{}]", elements.join(", "))
            }
            2 => {
                // 2D: [[1.0, 2.0]
                //      [3.0, 4.0]]
                let rows: Vec<String> = (0..shape[0])
                    .map(|i| {
                        let row_elements: Vec<String> =
                            (0..shape[1]).map(|j| format!("{}", arr[[i, j]])).collect();
                        format!("[{}]", row_elements.join(", "))
                    })
                    .collect();

                if rows.len() == 1 {
                    format!("[{}]", rows[0])
                } else {
                    let first_row = &rows[0];
                    let other_rows: Vec<String> =
                        rows[1..].iter().map(|row| format!(" {row}")).collect();
                    format!("[{}\n{}]", first_row, other_rows.join("\n"))
                }
            }
            3 => {
                // 3D: [[[1, 2], [3, 4]]
                //      [[5, 6], [7, 8]]]
                let planes: Vec<String> = (0..shape[0])
                    .map(|i| {
                        let rows: Vec<String> = (0..shape[1])
                            .map(|j| {
                                let row_elements: Vec<String> = (0..shape[2])
                                    .map(|k| format!("{}", arr[[i, j, k]]))
                                    .collect();
                                format!("[{}]", row_elements.join(", "))
                            })
                            .collect();
                        if rows.len() == 1 {
                            format!("[{}]", rows[0])
                        } else {
                            format!("[{}, {}]", rows[0], rows[1..].join(", "))
                        }
                    })
                    .collect();

                if planes.len() == 1 {
                    format!("[{}]", planes[0])
                } else {
                    let first_plane = &planes[0];
                    let other_planes: Vec<String> = planes[1..]
                        .iter()
                        .map(|plane| format!(" {plane}"))
                        .collect();
                    format!("[{}\n{}]", first_plane, other_planes.join("\n"))
                }
            }
            _ => {
                // For higher dimensions, just show shape and dtype
                format!("Array(shape={shape:?}, dtype={dtype_str})")
            }
        }
    }

    /// Format a complex array for f32
    fn format_array_complex_f32(arr: &ArrayD<num_complex::Complex<f32>>) -> String {
        Self::format_array_complex_generic(arr, 0.0_f32)
    }

    /// Format a complex array for f64
    fn format_array_complex_f64(arr: &ArrayD<num_complex::Complex<f64>>) -> String {
        Self::format_array_complex_generic(arr, 0.0_f64)
    }

    /// Generic complex array formatting
    fn format_array_complex_generic<T>(arr: &ArrayD<num_complex::Complex<T>>, zero: T) -> String
    where
        T: std::fmt::Display + PartialOrd,
    {
        let shape = arr.shape();
        let ndim = shape.len();

        match ndim {
            1 => {
                // 1D: [(1+2j), (3+4j)]
                let elements: Vec<String> = arr
                    .iter()
                    .map(|x| {
                        if x.im >= zero {
                            format!("({}+{}j)", x.re, x.im)
                        } else {
                            format!("({}{}j)", x.re, x.im)
                        }
                    })
                    .collect();
                format!("[{}]", elements.join(", "))
            }
            2 => {
                // 2D formatting for complex
                let rows: Vec<String> = (0..shape[0])
                    .map(|i| {
                        let row_elements: Vec<String> = (0..shape[1])
                            .map(|j| {
                                let x = &arr[[i, j]];
                                if x.im >= zero {
                                    format!("({}+{}j)", x.re, x.im)
                                } else {
                                    format!("({}{}j)", x.re, x.im)
                                }
                            })
                            .collect();
                        format!("[{}]", row_elements.join(", "))
                    })
                    .collect();

                if rows.len() == 1 {
                    format!("[{}]", rows[0])
                } else {
                    let first_row = &rows[0];
                    let other_rows: Vec<String> =
                        rows[1..].iter().map(|row| format!(" {row}")).collect();
                    format!("[{}\n{}]", first_row, other_rows.join("\n"))
                }
            }
            _ => {
                // For 3D+ complex, just show shape and dtype
                format!("Array(shape={shape:?}, dtype=complex)")
            }
        }
    }

    /// Format a Pauli array
    fn format_array_pauli(arr: &ArrayD<crate::pauli_bindings::Pauli>) -> String {
        use crate::prelude::Pauli as RustPauli;
        let shape = arr.shape();
        let ndim = shape.len();

        match ndim {
            1 => {
                // 1D: [Pauli.X, Pauli.Z, Pauli.Y]
                let elements: Vec<String> = arr
                    .iter()
                    .map(|p| {
                        match p.0 {
                            RustPauli::I => "Pauli.I",
                            RustPauli::X => "Pauli.X",
                            RustPauli::Y => "Pauli.Y",
                            RustPauli::Z => "Pauli.Z",
                        }
                        .to_string()
                    })
                    .collect();
                format!("[{}]", elements.join(", "))
            }
            _ => {
                // For 2D+ Pauli, just show shape and dtype
                format!("Array(shape={shape:?}, dtype=pauli)")
            }
        }
    }

    /// Format a `PauliString` array
    fn format_array_paulistring(arr: &ArrayD<crate::pauli_bindings::PauliString>) -> String {
        let shape = arr.shape();
        let ndim = shape.len();

        match ndim {
            1 => {
                // 1D: [PauliString(...), PauliString(...)]
                let elements: Vec<String> = arr.iter().map(|p| format!("{p:?}")).collect();
                format!("[{}]", elements.join(", "))
            }
            _ => {
                // For 2D+ PauliString, just show shape and dtype
                format!("Array(shape={shape:?}, dtype=paulistring)")
            }
        }
    }

    /// Extract scalar value from a 0-dimensional array
    /// Returns the actual Python scalar instead of an Array wrapper
    pub(crate) fn extract_scalar(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if !self.data.shape().is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Cannot extract scalar from non-zero-dimensional array",
            ));
        }

        match &self.data {
            ArrayData::Bool(arr) => {
                let val = *arr.first().expect("0-d array is non-empty");
                Ok(PyBool::new(py, val).to_owned().into_any().unbind())
            }
            ArrayData::I8(arr) => {
                let val = i64::from(*arr.first().expect("0-d array is non-empty"));
                Ok(PyInt::new(py, val).clone().into_any().unbind())
            }
            ArrayData::I16(arr) => {
                let val = i64::from(*arr.first().expect("0-d array is non-empty"));
                Ok(PyInt::new(py, val).clone().into_any().unbind())
            }
            ArrayData::I32(arr) => {
                let val = i64::from(*arr.first().expect("0-d array is non-empty"));
                Ok(PyInt::new(py, val).clone().into_any().unbind())
            }
            ArrayData::I64(arr) => {
                let val = *arr.first().expect("0-d array is non-empty");
                Ok(PyInt::new(py, val).clone().into_any().unbind())
            }
            ArrayData::U8(arr) => {
                let val = u64::from(*arr.first().expect("0-d array is non-empty"));
                Ok(PyInt::new(py, val).clone().into_any().unbind())
            }
            ArrayData::U16(arr) => {
                let val = u64::from(*arr.first().expect("0-d array is non-empty"));
                Ok(PyInt::new(py, val).clone().into_any().unbind())
            }
            ArrayData::U32(arr) => {
                let val = u64::from(*arr.first().expect("0-d array is non-empty"));
                Ok(PyInt::new(py, val).clone().into_any().unbind())
            }
            ArrayData::U64(arr) => {
                let val = *arr.first().expect("0-d array is non-empty");
                Ok(PyInt::new(py, val).clone().into_any().unbind())
            }
            ArrayData::F32(arr) => {
                let val = f64::from(*arr.first().expect("0-d array is non-empty"));
                Ok(PyFloat::new(py, val).clone().into_any().unbind())
            }
            ArrayData::F64(arr) => {
                let val = *arr.first().expect("0-d array is non-empty");
                Ok(PyFloat::new(py, val).clone().into_any().unbind())
            }
            ArrayData::Complex64(arr) => {
                let val = arr.first().expect("0-d array is non-empty");
                Ok(
                    pyo3::types::PyComplex::from_doubles(py, f64::from(val.re), f64::from(val.im))
                        .into(),
                )
            }
            ArrayData::Complex128(arr) => {
                let val = arr.first().expect("0-d array is non-empty");
                Ok(pyo3::types::PyComplex::from_doubles(py, val.re, val.im).into())
            }
            ArrayData::Pauli(arr) => {
                let val = arr.first().expect("0-d array is non-empty");
                Ok(Py::new(py, *val)?.into_any())
            }
            ArrayData::PauliString(arr) => {
                let val = arr.first().expect("0-d array is non-empty");
                Ok(Py::new(py, val.clone())?.into_any())
            }
        }
    }

    /// Resolve the complete index tuple into result-ordered logical source offsets.
    fn resolve_selection(
        index_ops: &[IndexOp],
        source_shape: &[usize],
    ) -> PyResult<ResolvedSelection> {
        enum ResolvedAxis<'a> {
            Constant(usize),
            Basic {
                output_axis: usize,
                indices: Vec<usize>,
            },
            Advanced(ArrayViewD<'a, usize>),
        }

        if source_shape.len() == 1
            && let [IndexOp::Advanced(arrays)] = index_ops
            && let [offsets] = arrays.as_slice()
        {
            return Ok(ResolvedSelection {
                offsets: offsets.clone(),
                shape: offsets.shape().to_vec(),
            });
        }

        let has_advanced = index_ops
            .iter()
            .any(|operation| matches!(operation, IndexOp::Advanced(_)));
        let advanced_positions = if has_advanced {
            index_ops
                .iter()
                .enumerate()
                .filter_map(|(position, operation)| {
                    matches!(operation, IndexOp::Integer(_) | IndexOp::Advanced(_))
                        .then_some(position)
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let separated = advanced_positions
            .windows(2)
            .any(|positions| positions[1] != positions[0] + 1);
        let first_advanced = advanced_positions.first().copied();

        let mut advanced_shape = Vec::new();
        for array in index_ops
            .iter()
            .filter_map(|operation| match operation {
                IndexOp::Advanced(arrays) => Some(arrays),
                _ => None,
            })
            .flatten()
        {
            advanced_shape = Self::broadcast_shape(&advanced_shape, array.shape()).map_err(|_| {
                pyo3::exceptions::PyIndexError::new_err(format!(
                    "shape mismatch: indexing arrays could not be broadcast together with shapes {:?} and {:?}",
                    advanced_shape,
                    array.shape()
                ))
            })?;
        }

        let basic_before_advanced = first_advanced.map_or(0, |position| {
            index_ops[..position]
                .iter()
                .filter(|operation| matches!(operation, IndexOp::Slice(_)))
                .count()
        });
        let advanced_output_start = if separated { 0 } else { basic_before_advanced };
        let advanced_rank = advanced_shape.len();

        let mut basic_lengths = index_ops
            .iter()
            .filter_map(|operation| match operation {
                IndexOp::Slice(indices) => Some(indices.len()),
                _ => None,
            })
            .collect::<Vec<_>>();
        let consumed_axes = index_ops
            .iter()
            .map(|operation| match operation {
                IndexOp::Integer(_) | IndexOp::Slice(_) => 1,
                IndexOp::Advanced(arrays) => arrays.len(),
            })
            .sum::<usize>();
        if consumed_axes > source_shape.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "too many indices for array",
            ));
        }
        basic_lengths.extend_from_slice(&source_shape[consumed_axes..]);

        let mut result_shape = if separated {
            let mut shape = advanced_shape.clone();
            shape.extend_from_slice(&basic_lengths);
            shape
        } else {
            let mut shape = basic_lengths[..basic_before_advanced].to_vec();
            shape.extend_from_slice(&advanced_shape);
            shape.extend_from_slice(&basic_lengths[basic_before_advanced..]);
            shape
        };
        if !has_advanced {
            result_shape.clone_from(&basic_lengths);
        }

        let basic_output_axis = |basic_ordinal: usize| {
            if !has_advanced {
                basic_ordinal
            } else if separated {
                advanced_rank + basic_ordinal
            } else if basic_ordinal < basic_before_advanced {
                basic_ordinal
            } else {
                advanced_rank + basic_ordinal
            }
        };

        let mut resolved_axes = Vec::with_capacity(source_shape.len());
        let mut basic_ordinal = 0;
        for operation in index_ops {
            match operation {
                IndexOp::Integer(index) => resolved_axes.push(ResolvedAxis::Constant(*index)),
                IndexOp::Slice(indices) => {
                    resolved_axes.push(ResolvedAxis::Basic {
                        output_axis: basic_output_axis(basic_ordinal),
                        indices: indices.clone(),
                    });
                    basic_ordinal += 1;
                }
                IndexOp::Advanced(arrays) => {
                    for array in arrays {
                        let broadcast =
                            array.broadcast(IxDyn(&advanced_shape)).ok_or_else(|| {
                                pyo3::exceptions::PyIndexError::new_err(format!(
                                    "shape mismatch: index shape {:?} cannot broadcast to {:?}",
                                    array.shape(),
                                    advanced_shape
                                ))
                            })?;
                        resolved_axes.push(ResolvedAxis::Advanced(broadcast));
                    }
                }
            }
        }
        for &axis_len in &source_shape[consumed_axes..] {
            resolved_axes.push(ResolvedAxis::Basic {
                output_axis: basic_output_axis(basic_ordinal),
                indices: (0..axis_len).collect(),
            });
            basic_ordinal += 1;
        }

        let mut source_strides = vec![1usize; source_shape.len()];
        for axis in (0..source_shape.len().saturating_sub(1)).rev() {
            source_strides[axis] = source_strides[axis + 1]
                .checked_mul(source_shape[axis + 1])
                .ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err(
                        "internal error computing source array strides",
                    )
                })?;
        }

        let offset_options = ArrayD::from_shape_fn(IxDyn(&result_shape), |output_index| {
            let output = output_index.slice();
            let advanced_index = output
                .get(advanced_output_start..advanced_output_start.saturating_add(advanced_rank))?;
            resolved_axes
                .iter()
                .zip(&source_strides)
                .try_fold(0usize, |offset, (axis, &stride)| {
                    let coordinate = match axis {
                        ResolvedAxis::Constant(index) => Some(*index),
                        ResolvedAxis::Basic {
                            output_axis,
                            indices,
                        } => output
                            .get(*output_axis)
                            .and_then(|&position| indices.get(position))
                            .copied(),
                        ResolvedAxis::Advanced(indices) => {
                            indices.get(IxDyn(advanced_index)).copied()
                        }
                    }?;
                    coordinate
                        .checked_mul(stride)
                        .and_then(|component| offset.checked_add(component))
                })
        });
        let offsets = offset_options
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err(
                    "internal error constructing resolved index selection",
                )
            })?;
        let offsets = ArrayD::from_shape_vec(IxDyn(&result_shape), offsets).map_err(|error| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "internal error shaping resolved index selection: {error}"
            ))
        })?;
        Ok(ResolvedSelection {
            offsets,
            shape: result_shape,
        })
    }

    fn gather_resolved<T: Clone>(
        source: &ArrayD<T>,
        selection: &ResolvedSelection,
    ) -> PyResult<ArrayD<T>> {
        let standard_source = source.as_standard_layout();
        let source_values = standard_source.as_slice().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err(
                "internal error obtaining contiguous source array",
            )
        })?;
        let values = selection
            .offsets
            .iter()
            .map(|&offset| source_values.get(offset).cloned())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err(
                    "internal error: resolved index is outside the source array",
                )
            })?;
        ArrayD::from_shape_vec(IxDyn(&selection.shape), values).map_err(|error| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "internal error shaping indexed result: {error}"
            ))
        })
    }

    fn apply_resolved_selection(&self, selection: &ResolvedSelection) -> PyResult<Self> {
        macro_rules! gather_variant {
            ($source:expr, $variant:ident) => {
                Ok(Self {
                    data: ArrayData::$variant(Self::gather_resolved($source, selection)?),
                })
            };
        }

        match &self.data {
            ArrayData::Bool(source) => gather_variant!(source, Bool),
            ArrayData::I8(source) => gather_variant!(source, I8),
            ArrayData::I16(source) => gather_variant!(source, I16),
            ArrayData::I32(source) => gather_variant!(source, I32),
            ArrayData::I64(source) => gather_variant!(source, I64),
            ArrayData::U8(source) => gather_variant!(source, U8),
            ArrayData::U16(source) => gather_variant!(source, U16),
            ArrayData::U32(source) => gather_variant!(source, U32),
            ArrayData::U64(source) => gather_variant!(source, U64),
            ArrayData::F32(source) => gather_variant!(source, F32),
            ArrayData::F64(source) => gather_variant!(source, F64),
            ArrayData::Complex64(source) => gather_variant!(source, Complex64),
            ArrayData::Complex128(source) => gather_variant!(source, Complex128),
            ArrayData::Pauli(source) => gather_variant!(source, Pauli),
            ArrayData::PauliString(source) => gather_variant!(source, PauliString),
        }
    }

    /// Convert an assignment value through the constructor/fill checked-dtype path.
    fn checked_assignment_value(
        &self,
        value: &Bound<'_, PyAny>,
        value_snapshot: Option<&Self>,
    ) -> PyResult<(Self, bool)> {
        if let Some(snapshot) = value_snapshot {
            return Ok((snapshot.copy(), snapshot.data.shape().is_empty()));
        }

        let py = value.py();
        let dtype = Py::new(py, self.data.dtype())?;
        if let Ok(array) = value.extract::<PyRef<Array>>() {
            let converted = array.astype(self.data.dtype())?;
            let is_scalar = converted.data.shape().is_empty();
            return Ok((converted, is_scalar));
        }
        if value.hasattr("__array_interface__")? {
            let converted = if matches!(self.data, ArrayData::Pauli(_) | ArrayData::PauliString(_))
            {
                let sequence = value.call_method0("tolist")?;
                Self::from_nested_sequence(sequence.as_any(), Some(self.data.dtype()))?
            } else {
                Self::from_python_value(value, Some(dtype.bind(py).as_any()))?
            };
            let is_scalar = converted.data.shape().is_empty();
            return Ok((converted, is_scalar));
        }
        let is_scalar = value.cast::<PySequence>().is_err();
        let converted = if is_scalar {
            let singleton = PyTuple::new(py, [value])?;
            Self::from_nested_sequence(singleton.as_any(), Some(self.data.dtype()))?
        } else {
            Self::from_nested_sequence(value, Some(self.data.dtype()))?
        };
        Ok((converted, is_scalar))
    }

    fn apply_converted_assignment<T: Clone>(
        target: &mut ArrayD<T>,
        source: &ArrayD<T>,
        is_scalar: bool,
        selection: &ResolvedSelection,
    ) -> PyResult<()> {
        let target_shape = target.shape().to_vec();
        let mut target_strides = vec![1usize; target_shape.len()];
        for axis in (0..target_shape.len().saturating_sub(1)).rev() {
            target_strides[axis] = target_strides[axis + 1] * target_shape[axis + 1];
        }
        let mut coordinate = vec![0usize; target_shape.len()];
        let resolve_coordinate = |offset: usize, coordinate: &mut [usize]| {
            for ((coordinate, &stride), &axis_len) in coordinate
                .iter_mut()
                .zip(&target_strides)
                .zip(&target_shape)
            {
                *coordinate = (offset / stride) % axis_len;
            }
        };
        if is_scalar {
            let scalar = source.first().cloned().ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err(
                    "internal error converting assignment value",
                )
            })?;
            for &offset in &selection.offsets {
                resolve_coordinate(offset, &mut coordinate);
                let target_value = target.get_mut(IxDyn(&coordinate)).ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err(
                        "internal error: resolved assignment index is outside the target array",
                    )
                })?;
                *target_value = scalar.clone();
            }
        } else {
            if source.shape() != selection.shape {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Shape mismatch: selection has shape {:?}, but source has shape {:?}",
                    selection.shape,
                    source.shape()
                )));
            }
            for (output_index, &offset) in selection.offsets.indexed_iter() {
                let source_value = source.get(output_index).cloned().ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err(
                        "internal error reading converted assignment value",
                    )
                })?;
                resolve_coordinate(offset, &mut coordinate);
                let target_value = target.get_mut(IxDyn(&coordinate)).ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err(
                        "internal error: resolved assignment index is outside the target array",
                    )
                })?;
                *target_value = source_value;
            }
        }
        Ok(())
    }

    /// Apply assignment through the same whole-index selection used by reads.
    fn apply_resolved_assignment(
        &mut self,
        selection: &ResolvedSelection,
        value: &Bound<'_, PyAny>,
        value_snapshot: Option<&Self>,
    ) -> PyResult<()> {
        let (converted, is_scalar) = self.checked_assignment_value(value, value_snapshot)?;

        macro_rules! assign_variant {
            ($target:expr, $source:expr) => {
                Self::apply_converted_assignment($target, $source, is_scalar, selection)
            };
        }

        match (&mut self.data, &converted.data) {
            (ArrayData::Bool(target), ArrayData::Bool(source)) => assign_variant!(target, source),
            (ArrayData::I8(target), ArrayData::I8(source)) => assign_variant!(target, source),
            (ArrayData::I16(target), ArrayData::I16(source)) => assign_variant!(target, source),
            (ArrayData::I32(target), ArrayData::I32(source)) => assign_variant!(target, source),
            (ArrayData::I64(target), ArrayData::I64(source)) => assign_variant!(target, source),
            (ArrayData::U8(target), ArrayData::U8(source)) => assign_variant!(target, source),
            (ArrayData::U16(target), ArrayData::U16(source)) => assign_variant!(target, source),
            (ArrayData::U32(target), ArrayData::U32(source)) => assign_variant!(target, source),
            (ArrayData::U64(target), ArrayData::U64(source)) => assign_variant!(target, source),
            (ArrayData::F32(target), ArrayData::F32(source)) => assign_variant!(target, source),
            (ArrayData::F64(target), ArrayData::F64(source)) => assign_variant!(target, source),
            (ArrayData::Complex64(target), ArrayData::Complex64(source)) => {
                assign_variant!(target, source)
            }
            (ArrayData::Complex128(target), ArrayData::Complex128(source)) => {
                assign_variant!(target, source)
            }
            (ArrayData::Pauli(target), ArrayData::Pauli(source)) => assign_variant!(target, source),
            (ArrayData::PauliString(target), ArrayData::PauliString(source)) => {
                assign_variant!(target, source)
            }
            _ => Err(pyo3::exceptions::PyRuntimeError::new_err(
                "internal error converting assignment value to target dtype",
            )),
        }
    }
}

/// Create an array from a Python sequence or `NumPy` array
///
/// This is a convenience function that wraps the Array constructor,
/// providing a NumPy-like interface without using `NumPy` in the implementation.
///
/// Args:
///     data: A `NumPy` array or Python sequence (list/tuple)
///     dtype: Optional dtype specification (`DType` enum or None for auto-detection)
///
/// Returns:
///     A new Array wrapping the data
///
/// Examples:
///     >>> from `pecos_rslib` import array, Pauli
///     >>> arr = array([1.0, 2.0, 3.0])
///     >>> `pauli_arr` = array([Pauli.X, Pauli.Y, Pauli.Z])
#[pyfunction]
#[pyo3(signature = (data, dtype=None))]
pub fn array(data: &Bound<'_, PyAny>, dtype: Option<&Bound<'_, PyAny>>) -> PyResult<Array> {
    Array::from_python_value(data, dtype)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::ArrayD;
    use num_complex::Complex64;

    // -----------------------------------------------------------------------
    // broadcast_shape
    // -----------------------------------------------------------------------

    #[test]
    fn broadcast_same_shape() {
        let result = Array::broadcast_shape(&[3, 4], &[3, 4]).unwrap();
        assert_eq!(result, vec![3, 4]);
    }

    #[test]
    fn broadcast_scalar_left() {
        // (1,) + (3,4) -> (3,4)
        let result = Array::broadcast_shape(&[1], &[3, 4]).unwrap();
        assert_eq!(result, vec![3, 4]);
    }

    #[test]
    fn broadcast_scalar_right() {
        let result = Array::broadcast_shape(&[3, 4], &[1]).unwrap();
        assert_eq!(result, vec![3, 4]);
    }

    #[test]
    fn broadcast_column_row() {
        // (3,1) + (1,4) -> (3,4)
        let result = Array::broadcast_shape(&[3, 1], &[1, 4]).unwrap();
        assert_eq!(result, vec![3, 4]);
    }

    #[test]
    fn broadcast_1d_to_2d() {
        // (4,) + (3,4) -> (3,4)
        let result = Array::broadcast_shape(&[4], &[3, 4]).unwrap();
        assert_eq!(result, vec![3, 4]);
    }

    #[test]
    fn broadcast_3d() {
        // (2,3,1) + (1,3,4) -> (2,3,4)
        let result = Array::broadcast_shape(&[2, 3, 1], &[1, 3, 4]).unwrap();
        assert_eq!(result, vec![2, 3, 4]);
    }

    #[test]
    fn broadcast_5d() {
        // (2,3,1,4,5) + (1,6,1,5) -> (2,3,6,4,5)
        let result = Array::broadcast_shape(&[2, 3, 1, 4, 5], &[1, 6, 1, 5]).unwrap();
        assert_eq!(result, vec![2, 3, 6, 4, 5]);
    }

    #[test]
    fn broadcast_incompatible() {
        let result = Array::broadcast_shape(&[3, 4], &[2, 4]);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("cannot broadcast"));
    }

    #[test]
    fn broadcast_empty_shapes() {
        // () + (3,) -> (3,)
        let result = Array::broadcast_shape(&[], &[3]).unwrap();
        assert_eq!(result, vec![3]);
    }

    #[test]
    fn broadcast_both_empty() {
        let result = Array::broadcast_shape(&[], &[]).unwrap();
        assert_eq!(result, Vec::<usize>::new());
    }

    // -----------------------------------------------------------------------
    // ArrayData construction and dtype()
    // -----------------------------------------------------------------------

    #[test]
    fn array_data_dtype_f64() {
        let data = ArrayData::F64(ArrayD::zeros(IxDyn(&[2, 3])));
        assert_eq!(data.dtype(), DType::F64);
    }

    #[test]
    fn array_data_dtype_complex128() {
        let data = ArrayData::Complex128(ArrayD::zeros(IxDyn(&[2])));
        assert_eq!(data.dtype(), DType::Complex128);
    }

    #[test]
    fn array_data_dtype_complex64() {
        let data = ArrayData::Complex64(ArrayD::zeros(IxDyn(&[2])));
        assert_eq!(data.dtype(), DType::Complex64);
    }

    #[test]
    fn array_data_dtype_i64() {
        let data = ArrayData::I64(ArrayD::zeros(IxDyn(&[5])));
        assert_eq!(data.dtype(), DType::I64);
    }

    #[test]
    fn array_data_dtype_bool() {
        let data = ArrayData::Bool(ArrayD::from_elem(IxDyn(&[3]), false));
        assert_eq!(data.dtype(), DType::Bool);
    }

    // -----------------------------------------------------------------------
    // Kron helpers (pure Rust, no Python needed)
    // -----------------------------------------------------------------------

    #[test]
    fn kron_f64_identity() {
        // kron(I2, I2) = I4
        let i2 = ArrayD::from_shape_vec(IxDyn(&[2, 2]), vec![1.0_f64, 0.0, 0.0, 1.0]).unwrap();

        let a2 = i2.clone().into_dimensionality::<Ix2>().unwrap();
        let b2 = i2.into_dimensionality::<Ix2>().unwrap();

        let (ar, ac) = (a2.nrows(), a2.ncols());
        let (br, bc) = (b2.nrows(), b2.ncols());
        let mut result = ndarray::Array2::<f64>::zeros((ar * br, ac * bc));
        for i in 0..ar {
            for j in 0..ac {
                let a_val = a2[[i, j]];
                for k in 0..br {
                    for l in 0..bc {
                        result[[i * br + k, j * bc + l]] = a_val * b2[[k, l]];
                    }
                }
            }
        }

        // I4 diagonal should be 1
        for i in 0..4 {
            assert!((result[[i, i]] - 1.0).abs() < 1e-15);
            for j in 0..4 {
                if i != j {
                    assert!(result[[i, j]].abs() < 1e-15);
                }
            }
        }
    }

    #[test]
    fn kron_complex_known_value() {
        // kron([[a]], [[b]]) = [[a*b]] for 1x1 matrices
        let a = Complex64::new(1.0, 2.0);
        let b = Complex64::new(3.0, 4.0);
        let expected = a * b;

        let a_arr = ndarray::Array2::from_shape_vec((1, 1), vec![a]).unwrap();
        let b_arr = ndarray::Array2::from_shape_vec((1, 1), vec![b]).unwrap();

        let mut result = ndarray::Array2::<Complex64>::zeros((1, 1));
        result[[0, 0]] = a_arr[[0, 0]] * b_arr[[0, 0]];

        assert!((result[[0, 0]] - expected).norm() < 1e-15);
    }

    #[test]
    fn kron_not_commutative() {
        // kron(A, B) != kron(B, A) in general
        let a = ndarray::Array2::from_shape_vec((2, 2), vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
        let b = ndarray::Array2::from_shape_vec((2, 2), vec![0.0_f64, 5.0, 6.0, 7.0]).unwrap();

        let kron_ab = kron_2d_f64(&a, &b);
        let kron_ba = kron_2d_f64(&b, &a);

        assert_ne!(kron_ab, kron_ba);
    }

    // Helper for the Rust-only kron test
    fn kron_2d_f64(a: &ndarray::Array2<f64>, b: &ndarray::Array2<f64>) -> ndarray::Array2<f64> {
        let (ar, ac) = (a.nrows(), a.ncols());
        let (br, bc) = (b.nrows(), b.ncols());
        let mut result = ndarray::Array2::<f64>::zeros((ar * br, ac * bc));
        for i in 0..ar {
            for j in 0..ac {
                let a_val = a[[i, j]];
                for k in 0..br {
                    for l in 0..bc {
                        result[[i * br + k, j * bc + l]] = a_val * b[[k, l]];
                    }
                }
            }
        }
        result
    }

    // -----------------------------------------------------------------------
    // Complex arithmetic correctness (pure Rust)
    // -----------------------------------------------------------------------

    #[test]
    fn complex_mul_not_componentwise() {
        // (1+1j) * (2+0j) should be (2+2j), NOT (2+0j)
        let a = Complex64::new(1.0, 1.0);
        let b = Complex64::new(2.0, 0.0);
        let result = a * b;
        assert!((result.re - 2.0).abs() < 1e-15);
        assert!((result.im - 2.0).abs() < 1e-15);
    }

    #[test]
    fn complex_div_not_componentwise() {
        // (1+2j) / (2+0j) should be (0.5+1j), NOT (0.5+inf)
        let a = Complex64::new(1.0, 2.0);
        let b = Complex64::new(2.0, 0.0);
        let result = a / b;
        assert!((result.re - 0.5).abs() < 1e-15);
        assert!((result.im - 1.0).abs() < 1e-15);
    }

    #[test]
    fn complex_powc_known() {
        // i^2 = -1
        let i = Complex64::new(0.0, 1.0);
        let two = Complex64::new(2.0, 0.0);
        let result = i.powc(two);
        assert!((result.re - (-1.0)).abs() < 1e-10);
        assert!(result.im.abs() < 1e-10);
    }

    #[test]
    fn complex_neg() {
        let a = Complex64::new(3.0, -4.0);
        let result = -a;
        assert!((result.re - (-3.0)).abs() < 1e-15);
        assert!((result.im - 4.0).abs() < 1e-15);
    }
}
