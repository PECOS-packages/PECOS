# Copyright 2025 The PECOS Developers
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
# the License. You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""Type stubs for pecos_rslib.

This module provides type information for the pecos_rslib Rust extension.
"""

from __future__ import annotations

import os
from typing import (
    Any,
    Callable,
    ClassVar,
    Generic,
    Iterable,
    Iterator,
    Literal,
    Mapping,
    Protocol,
    Sequence,
    SupportsIndex,
    TypeVar,
    overload,
)

# =============================================================================
# Type Variables
# =============================================================================
_T = TypeVar("_T")
_DType = TypeVar("_DType", bound="DType")
_ScalarT = TypeVar("_ScalarT", bound="Scalar")

# =============================================================================
# Scalar Types (NumPy-like)
# =============================================================================
class Scalar:
    """Base class for scalar numeric types."""

    def __init__(self, value: int | float | complex) -> None: ...
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...
    def __int__(self) -> int: ...
    def __float__(self) -> float: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: Scalar | int | float) -> bool: ...
    def __le__(self, other: Scalar | int | float) -> bool: ...
    def __gt__(self, other: Scalar | int | float) -> bool: ...
    def __ge__(self, other: Scalar | int | float) -> bool: ...
    def __add__(self, other: Scalar | int | float) -> Scalar: ...
    def __radd__(self, other: Scalar | int | float) -> Scalar: ...
    def __sub__(self, other: Scalar | int | float) -> Scalar: ...
    def __rsub__(self, other: Scalar | int | float) -> Scalar: ...
    def __mul__(self, other: Scalar | int | float) -> Scalar: ...
    def __rmul__(self, other: Scalar | int | float) -> Scalar: ...
    def __truediv__(self, other: Scalar | int | float) -> Scalar: ...
    def __rtruediv__(self, other: Scalar | int | float) -> Scalar: ...
    def __floordiv__(self, other: Scalar | int | float) -> Scalar: ...
    def __rfloordiv__(self, other: Scalar | int | float) -> Scalar: ...
    def __mod__(self, other: Scalar | int | float) -> Scalar: ...
    def __rmod__(self, other: Scalar | int | float) -> Scalar: ...
    def __neg__(self) -> Scalar: ...
    def __pos__(self) -> Scalar: ...
    def __abs__(self) -> Scalar: ...
    # Bitwise operations (for integer scalar types)
    def __and__(self, other: Scalar | int) -> Scalar: ...
    def __rand__(self, other: Scalar | int) -> Scalar: ...
    def __or__(self, other: Scalar | int) -> Scalar: ...
    def __ror__(self, other: Scalar | int) -> Scalar: ...
    def __xor__(self, other: Scalar | int) -> Scalar: ...
    def __rxor__(self, other: Scalar | int) -> Scalar: ...
    def __lshift__(self, other: Scalar | int) -> Scalar: ...
    def __rlshift__(self, other: Scalar | int) -> Scalar: ...
    def __rshift__(self, other: Scalar | int) -> Scalar: ...
    def __rrshift__(self, other: Scalar | int) -> Scalar: ...
    def __invert__(self) -> Scalar: ...

class ScalarI8(Scalar):
    """8-bit signed integer scalar."""

    ...

class ScalarI16(Scalar):
    """16-bit signed integer scalar."""

    ...

class ScalarI32(Scalar):
    """32-bit signed integer scalar."""

    ...

class ScalarI64(Scalar):
    """64-bit signed integer scalar."""

    ...

class ScalarU8(Scalar):
    """8-bit unsigned integer scalar."""

    ...

class ScalarU16(Scalar):
    """16-bit unsigned integer scalar."""

    ...

class ScalarU32(Scalar):
    """32-bit unsigned integer scalar."""

    ...

class ScalarU64(Scalar):
    """64-bit unsigned integer scalar."""

    ...

class ScalarF32(Scalar):
    """32-bit floating point scalar."""

    ...

class ScalarF64(Scalar):
    """64-bit floating point scalar."""

    ...

class ScalarAngle64(Scalar):
    """Fixed-point angle scalar with 64-bit precision."""

    @staticmethod
    def from_radians(radians: float) -> ScalarAngle64: ...
    @staticmethod
    def from_turns(turns: float) -> ScalarAngle64: ...

def lower_clifford_rotation(symbol: str, angles: Sequence[float | ScalarAngle64]) -> list[tuple[str, tuple[int, ...]]]:
    """Lower a rotation for projective stabilizer/tableau consumers.

    Results are equivalent only up to global phase and are not suitable for
    phase-carrying simulation or matrix-exact rewriting. For example, direct
    ``RX(pi)`` applies ``-i*X`` while this function returns ``X``, so the
    lowered result is ``+i`` times the direct result.
    """
    ...

class ScalarComplex64(Scalar):
    """64-bit complex number (32-bit real + 32-bit imag)."""

    @property
    def real(self) -> float: ...
    @property
    def imag(self) -> float: ...
    def __complex__(self) -> complex: ...

class ScalarComplex128(Scalar):
    """128-bit complex number (64-bit real + 64-bit imag)."""

    @property
    def real(self) -> float: ...
    @property
    def imag(self) -> float: ...
    def __complex__(self) -> complex: ...

class integer:
    """Abstract category for signed and unsigned integer dtypes."""

    ...

# Scalar type shortcuts
i8: type[ScalarI8]
i16: type[ScalarI16]
i32: type[ScalarI32]
i64: type[ScalarI64]
u8: type[ScalarU8]
u16: type[ScalarU16]
u32: type[ScalarU32]
u64: type[ScalarU64]
f32: type[ScalarF32]
f64: type[ScalarF64]
angle64: type[ScalarAngle64]
complex64: DType
complex128: type[ScalarComplex128]

# Note: Type aliases (Integer, Float, Complex, Numeric, Inexact, etc.) are defined
# in quantum-pecos (pecos.typing module) as they are Python TypeAlias constructs.

# =============================================================================
# BitInt Type
# =============================================================================
class BitInt:
    """Fixed-width signed integer type.

    Always signed. Internally wraps BitUInt(N+1) where the extra bit is the sign bit.
    BitInt(1, 1) returns 1 (not -1). BitInt(1, -1) returns -1.

    Examples:
        >>> b = BitInt(8, 42)   # 8-bit signed integer with value 42
        >>> b = BitInt("1010")  # 4-bit signed from binary string (value 10, sign bit 0)
        >>> b = BitInt(1, -1)   # 1-bit signed with value -1
    """

    @property
    def size(self) -> int:
        """Number of user-visible bits (not including internal sign bit)."""
        ...

    @property
    def signed(self) -> bool:
        """Always True."""
        ...

    @overload
    def __init__(self, binary_str: str, value: None = None) -> None: ...
    @overload
    def __init__(self, size: int, value: BitInt | BitUInt | int | str = 0) -> None: ...
    def __init__(self, size: str | int, value: BitInt | BitUInt | int | str | None = None) -> None: ...
    @staticmethod
    def from_binary(s: str) -> BitInt: ...
    @staticmethod
    def zeros(size: int) -> BitInt: ...
    @staticmethod
    def ones(size: int) -> BitInt: ...
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...
    def __int__(self) -> int: ...
    def __index__(self) -> int: ...
    def __len__(self) -> int: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __bool__(self) -> bool: ...
    def to_binary_str(self, reverse_bits: bool = False, separator: str | None = None) -> str: ...
    def __getitem__(self, index: int) -> int: ...
    def __setitem__(self, index: int, value: int) -> None: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: BitInt | BitUInt | int | str) -> bool: ...
    def __le__(self, other: BitInt | BitUInt | int | str) -> bool: ...
    def __gt__(self, other: BitInt | BitUInt | int | str) -> bool: ...
    def __ge__(self, other: BitInt | BitUInt | int | str) -> bool: ...
    def __and__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def __rand__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def __or__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def __ror__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def __xor__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def __rxor__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def __invert__(self) -> BitInt: ...
    def __lshift__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def __rshift__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def __add__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def __radd__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def __sub__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def __rsub__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def __mul__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def __rmul__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def __floordiv__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def __mod__(self, other: BitInt | BitUInt | int | str) -> BitInt: ...
    def set(self, other: BitInt | BitUInt | int | str) -> None: ...
    def set_clip(self, other: BitInt | BitUInt | int | str) -> None: ...
    def clamp(self, size: int) -> None: ...
    def get_bit(self, index: int) -> bool: ...
    def set_bit(self, index: int, value: bool) -> None: ...
    def count_ones(self) -> int: ...
    def count_zeros(self) -> int: ...
    def is_zero(self) -> bool: ...
    def num_bits(self) -> int: ...

class BitUInt:
    """Fixed-width unsigned integer type.

    Always unsigned. int() always returns a non-negative value.

    Examples:
        >>> u = BitUInt(8, 42)   # 8-bit unsigned with value 42
        >>> u = BitUInt("1010")  # 4-bit unsigned from binary string
        >>> u = BitUInt(1, 1)    # 1-bit: int() returns 1, not -1
    """

    @property
    def size(self) -> int:
        """Number of bits."""
        ...

    @property
    def signed(self) -> bool:
        """Always False."""
        ...

    @overload
    def __init__(self, binary_str: str, value: None = None) -> None: ...
    @overload
    def __init__(self, size: int, value: BitUInt | BitInt | int | str = 0) -> None: ...
    def __init__(self, size: str | int, value: BitUInt | BitInt | int | str | None = None) -> None: ...
    @staticmethod
    def from_binary(s: str) -> BitUInt: ...
    @staticmethod
    def zeros(size: int) -> BitUInt: ...
    @staticmethod
    def ones(size: int) -> BitUInt: ...
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...
    def __int__(self) -> int: ...
    def __index__(self) -> int: ...
    def __len__(self) -> int: ...
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __bool__(self) -> bool: ...
    def to_binary_str(self, reverse_bits: bool = False, separator: str | None = None) -> str: ...
    def __getitem__(self, index: int) -> int: ...
    def __setitem__(self, index: int, value: int) -> None: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: BitUInt | BitInt | int | str) -> bool: ...
    def __le__(self, other: BitUInt | BitInt | int | str) -> bool: ...
    def __gt__(self, other: BitUInt | BitInt | int | str) -> bool: ...
    def __ge__(self, other: BitUInt | BitInt | int | str) -> bool: ...
    def __and__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def __rand__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def __or__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def __ror__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def __xor__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def __rxor__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def __invert__(self) -> BitUInt: ...
    def __lshift__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def __rshift__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def __add__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def __radd__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def __sub__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def __rsub__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def __mul__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def __rmul__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def __floordiv__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def __mod__(self, other: BitUInt | BitInt | int | str) -> BitUInt: ...
    def set(self, other: BitUInt | BitInt | int | str) -> None: ...
    def set_clip(self, other: BitUInt | BitInt | int | str) -> None: ...
    def clamp(self, size: int) -> None: ...
    def get_bit(self, index: int) -> bool: ...
    def set_bit(self, index: int, value: bool) -> None: ...
    def count_ones(self) -> int: ...
    def count_zeros(self) -> int: ...
    def is_zero(self) -> bool: ...
    def num_bits(self) -> int: ...

# =============================================================================
# DType System
# =============================================================================
class DType:
    """Data type descriptor."""

    @property
    def name(self) -> str: ...
    @property
    def type(self) -> type[Scalar]: ...
    def __repr__(self) -> str: ...

class DTypes:
    """Container for dtype instances."""

    @property
    def i8(self) -> DType: ...
    @property
    def i16(self) -> DType: ...
    @property
    def i32(self) -> DType: ...
    @property
    def i64(self) -> DType: ...
    @property
    def u8(self) -> DType: ...
    @property
    def u16(self) -> DType: ...
    @property
    def u32(self) -> DType: ...
    @property
    def u64(self) -> DType: ...
    @property
    def f32(self) -> DType: ...
    @property
    def f64(self) -> DType: ...
    @property
    def complex64(self) -> DType: ...
    @property
    def complex128(self) -> DType: ...
    @property
    def bool(self) -> DType: ...

dtypes: DTypes
bool_: DType

# =============================================================================
# Array Type
# =============================================================================
class _HasDTypeName(Protocol):
    name: str

DTypeLike = DType | str | type | _HasDTypeName

class Array(Generic[_ScalarT]):
    """N-dimensional array with NumPy-like interface."""

    def __class_getitem__(cls, item: type[Scalar]) -> type[Array[Scalar]]: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def ndim(self) -> int: ...
    @property
    def dtype(self) -> DType: ...
    @property
    def size(self) -> int: ...
    @property
    def T(self) -> Array[_ScalarT]: ...
    def __init__(
        self,
        data: Sequence[int | float | complex] | Sequence[Sequence[int | float | complex]],
        dtype: DTypeLike | None = None,
    ) -> None: ...
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[Scalar | Array[_ScalarT]]: ...

    # Indexing
    @overload
    def __getitem__(self, key: int) -> Scalar | Array[_ScalarT]: ...
    @overload
    def __getitem__(self, key: slice) -> Array[_ScalarT]: ...
    @overload
    def __getitem__(self, key: tuple[int | slice, ...]) -> Scalar | Array[_ScalarT]: ...
    def __setitem__(
        self,
        key: int | slice | tuple[int | slice, ...],
        value: Scalar | int | float | complex | Array[Scalar],
    ) -> None: ...

    # Arithmetic
    def __add__(self, other: Array[Scalar] | Scalar | int | float | complex) -> Array[_ScalarT]: ...
    def __radd__(self, other: Array[Scalar] | Scalar | int | float | complex) -> Array[_ScalarT]: ...
    def __sub__(self, other: Array[Scalar] | Scalar | int | float | complex) -> Array[_ScalarT]: ...
    def __rsub__(self, other: Array[Scalar] | Scalar | int | float | complex) -> Array[_ScalarT]: ...
    def __mul__(
        self, other: Array[Scalar] | Scalar | int | float | complex
    ) -> Array[_ScalarT]: ...  # matmul if Array, scaling if scalar
    def __rmul__(
        self, other: Array[Scalar] | Scalar | int | float | complex
    ) -> Array[_ScalarT]: ...  # matmul if Array, scaling if scalar
    def __truediv__(self, other: Array[Scalar] | Scalar | int | float | complex) -> Array[ScalarF64]: ...
    def __rtruediv__(self, other: Array[Scalar] | Scalar | int | float | complex) -> Array[ScalarF64]: ...
    def __floordiv__(self, other: Array[Scalar] | Scalar | int | float) -> Array[_ScalarT]: ...
    def __rfloordiv__(self, other: Array[Scalar] | Scalar | int | float) -> Array[_ScalarT]: ...
    def __mod__(self, other: Array[Scalar] | Scalar | int | float) -> Array[_ScalarT]: ...
    def __rmod__(self, other: Array[Scalar] | Scalar | int | float) -> Array[_ScalarT]: ...
    def __pow__(self, other: Array[Scalar] | Scalar | int | float) -> Array[ScalarF64]: ...
    def __rpow__(self, other: Array[Scalar] | Scalar | int | float) -> Array[ScalarF64]: ...
    def __neg__(self) -> Array[_ScalarT]: ...
    def __pos__(self) -> Array[_ScalarT]: ...
    def __abs__(self) -> Array[_ScalarT]: ...
    def __and__(self, other: Array[Scalar]) -> Array[_ScalarT]: ...  # Kronecker product
    def __rand__(self, other: Array[Scalar]) -> Array[_ScalarT]: ...  # Kronecker product (reverse)

    # Comparison
    def __eq__(self, other: object) -> Array[ScalarU8]: ...  # type: ignore[override]
    def __ne__(self, other: object) -> Array[ScalarU8]: ...  # type: ignore[override]
    def __lt__(self, other: Array[Scalar] | Scalar | int | float) -> Array[ScalarU8]: ...
    def __le__(self, other: Array[Scalar] | Scalar | int | float) -> Array[ScalarU8]: ...
    def __gt__(self, other: Array[Scalar] | Scalar | int | float) -> Array[ScalarU8]: ...
    def __ge__(self, other: Array[Scalar] | Scalar | int | float) -> Array[ScalarU8]: ...

    # Linear algebra
    def dot(self, other: Array[Scalar]) -> Array[_ScalarT]: ...
    def elemwise_mul(self, other: Array[Scalar] | Scalar | int | float | complex) -> Array[_ScalarT]: ...
    def conj(self) -> Array[_ScalarT]: ...

    # Methods
    @overload
    def reshape(self, shape: tuple[int, ...]) -> Array[_ScalarT]: ...
    @overload
    def reshape(self, *shape: int) -> Array[_ScalarT]: ...
    def flatten(self) -> Array[_ScalarT]: ...
    def ravel(self) -> Array[_ScalarT]: ...
    def fill(self, value: object) -> None: ...
    def transpose(self, *axes: int) -> Array[_ScalarT]: ...
    def sum(self, axis: int | None = None) -> Scalar | Array[_ScalarT]: ...
    def mean(self, axis: int | None = None) -> ScalarF64 | Array[ScalarF64]: ...
    def std(self, axis: int | None = None, ddof: int = 0) -> ScalarF64 | Array[ScalarF64]: ...
    def max(self, axis: int | None = None) -> Scalar | Array[_ScalarT]: ...
    def min(self, axis: int | None = None) -> Scalar | Array[_ScalarT]: ...
    def argmax(self, axis: int | None = None) -> ScalarI64 | Array[ScalarI64]: ...
    def argmin(self, axis: int | None = None) -> ScalarI64 | Array[ScalarI64]: ...
    def copy(self) -> Array[_ScalarT]: ...
    def astype(self, dtype: DTypeLike) -> Array[Scalar]: ...
    def tolist(
        self,
    ) -> list[int | float | complex] | list[list[int | float | complex]]: ...

# Array factory function
def array(
    data: Sequence[int | float | complex] | Sequence[Sequence[int | float | complex]],
    dtype: DTypeLike | None = None,
) -> Array[Scalar]: ...
def asarray(
    data: Sequence[int | float | complex] | Sequence[Sequence[int | float | complex]] | Array[Scalar],
    dtype: DTypeLike | None = None,
) -> Array[Scalar]: ...

# =============================================================================
# Array Creation Functions
# =============================================================================
def zeros(shape: int | tuple[int, ...], dtype: DTypeLike | None = None) -> Array[Scalar]: ...
def ones(shape: int | tuple[int, ...], dtype: DTypeLike | None = None) -> Array[Scalar]: ...
def zeros_like(a: Array[_ScalarT]) -> Array[_ScalarT]: ...
def linspace(start: float, stop: float, num: int = 50) -> Array[ScalarF64]: ...
def arange(
    start: float,
    stop: float | None = None,
    step: float = 1.0,
    dtype: DTypeLike | None = None,
) -> Array[Scalar]: ...
def diag(v: Array[Scalar], k: int = 0) -> Array[Scalar]: ...
def delete(arr: Array[Scalar], indices: int | Sequence[int], axis: int | None = None) -> Array[Scalar]: ...
def kron(a: Array[Scalar], b: Array[Scalar]) -> Array[Scalar]: ...
def nonzero(a: Array[Scalar]) -> tuple[Array[ScalarI64], ...]: ...

# =============================================================================
# Mathematical Functions
# =============================================================================
def mean(a: Array[Scalar], axis: int | None = None) -> ScalarF64 | Array[ScalarF64]: ...
def std(a: Array[Scalar], axis: int | None = None, ddof: int = 0) -> ScalarF64 | Array[ScalarF64]: ...
def sum(a: Array[Scalar], axis: int | None = None) -> Scalar | Array[Scalar]: ...  # noqa: A001
def max(a: Array[Scalar], axis: int | None = None) -> Scalar | Array[Scalar]: ...  # noqa: A001
def min(a: Array[Scalar], axis: int | None = None) -> Scalar | Array[Scalar]: ...  # noqa: A001
def power(x: Array[Scalar] | Scalar | float, y: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def sqrt(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def exp(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def ln(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def log(x: Array[Scalar] | Scalar | float, base: float | None = None) -> Array[ScalarF64] | ScalarF64: ...
def abs(x: Array[Scalar] | Scalar | float) -> Array[Scalar] | Scalar: ...  # noqa: A001
def floor(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def ceil(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def round(x: Array[Scalar] | Scalar | float, decimals: int = 0) -> Array[ScalarF64] | ScalarF64: ...  # noqa: A001

# Trigonometric functions
def cos(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def sin(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def tan(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def acos(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def asin(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def atan(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def atan2(y: Array[Scalar] | Scalar | float, x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...

# Hyperbolic functions
def sinh(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def cosh(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def tanh(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def asinh(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def acosh(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...
def atanh(x: Array[Scalar] | Scalar | float) -> Array[ScalarF64] | ScalarF64: ...

# Comparison functions
def isnan(x: Array[Scalar] | Scalar | float) -> Array[ScalarU8] | bool: ...
def isclose(
    a: Array[Scalar] | Scalar | float,
    b: Array[Scalar] | Scalar | float,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> Array[ScalarU8] | bool: ...
def allclose(
    a: Array[Scalar] | Scalar | float,
    b: Array[Scalar] | Scalar | float,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> bool: ...
def array_equal(a: Array[Scalar], b: Array[Scalar]) -> bool: ...
def issubdtype(arg1: DTypeLike, arg2: DTypeLike) -> bool: ...
def all(a: Array[Scalar], axis: int | None = None) -> bool | Array[ScalarU8]: ...  # noqa: A001
def any(a: Array[Scalar], axis: int | None = None) -> bool | Array[ScalarU8]: ...  # noqa: A001
def where(
    condition: Array[Scalar],
    x: Array[Scalar] | Scalar | float,
    y: Array[Scalar] | Scalar | float,
) -> Array[Scalar]: ...

# Constants
inf: float
nan: float

# =============================================================================
# Linear Algebra Module
# =============================================================================
class linalg:
    """Linear algebra functions module."""

    @staticmethod
    def norm(x: Array[Scalar] | Sequence[int | float | complex], ord: float | None = None) -> float: ...
    @staticmethod
    def expm(a: Array[Scalar]) -> Array[Scalar]: ...
    @staticmethod
    def matrix_power(a: Array[Scalar], n: int) -> Array[Scalar]: ...

# =============================================================================
# Optimization Functions
# =============================================================================
def brentq(
    f: Callable[[float], float],
    a: float,
    b: float,
    xtol: float = 2e-12,
    rtol: float = 8.881784197001252e-16,
    maxiter: int = 100,
) -> float: ...
def newton(
    func: Callable[[float], float],
    x0: float,
    fprime: Callable[[float], float] | None = None,
    tol: float = 1.48e-8,
    maxiter: int = 50,
) -> float: ...
def curve_fit(
    f: Callable[..., float | Array[Scalar]],
    xdata: Array[Scalar],
    ydata: Array[Scalar],
    p0: Sequence[float] | None = None,
    sigma: Array[Scalar] | None = None,
    absolute_sigma: bool = False,
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
) -> tuple[Array[ScalarF64], Array[ScalarF64]]: ...
def polyfit(x: Array[Scalar], y: Array[Scalar], deg: int) -> Array[ScalarF64]: ...

class Poly1d:
    """Polynomial class for evaluation and manipulation."""

    def __init__(self, coeffs: Sequence[float] | Array[Scalar]) -> None: ...
    def __call__(self, x: float | Array[Scalar]) -> float | Array[ScalarF64]: ...
    @property
    def coeffs(self) -> Array[ScalarF64]: ...
    @property
    def order(self) -> int: ...
    def __repr__(self) -> str: ...

# =============================================================================
# Random Module
# =============================================================================
class random:
    """Random number generation module."""

    @staticmethod
    def seed(seed: int | None = None) -> None: ...
    @staticmethod
    def random(
        size: int | tuple[int, ...] | None = None,
    ) -> float | Array[ScalarF64]: ...
    @staticmethod
    def uniform(
        low: float = 0.0, high: float = 1.0, size: int | tuple[int, ...] | None = None
    ) -> float | Array[ScalarF64]: ...
    @staticmethod
    def normal(
        loc: float = 0.0, scale: float = 1.0, size: int | tuple[int, ...] | None = None
    ) -> float | Array[ScalarF64]: ...
    @staticmethod
    def randint(
        low: int, high: int | None = None, size: int | tuple[int, ...] | None = None
    ) -> int | Array[ScalarI64]: ...
    @staticmethod
    def choice(
        a: SupportsIndex | Sequence[_T] | Array[Scalar],
        size: SupportsIndex | None = None,
        replace: bool = True,
    ) -> int | float | complex | _T | Array[Scalar] | list[int | float | complex | _T | Array[Scalar]]: ...
    @staticmethod
    def permutation(x: int | Sequence[_T] | Array[Scalar]) -> Array[Scalar]: ...
    @staticmethod
    def shuffle(x: list[_T] | Array[Scalar]) -> None: ...

# =============================================================================
# Statistics Module
# =============================================================================
class stats:
    """Statistical functions module."""

    class norm:
        """Normal distribution."""

        @staticmethod
        def pdf(x: float | Array[Scalar], loc: float = 0.0, scale: float = 1.0) -> float | Array[ScalarF64]: ...
        @staticmethod
        def cdf(x: float | Array[Scalar], loc: float = 0.0, scale: float = 1.0) -> float | Array[ScalarF64]: ...
        @staticmethod
        def ppf(q: float | Array[Scalar], loc: float = 0.0, scale: float = 1.0) -> float | Array[ScalarF64]: ...
        @staticmethod
        def rvs(
            loc: float = 0.0,
            scale: float = 1.0,
            size: int | tuple[int, ...] | None = None,
        ) -> float | Array[ScalarF64]: ...

# =============================================================================
# Num Module (namespace for numerical functions)
# =============================================================================
class num:
    """Numerical computing module."""

    # Re-export all functions
    mean = mean
    std = std
    sum = sum
    max = max
    min = min
    power = power
    sqrt = sqrt
    exp = exp
    ln = ln
    log = log
    abs = abs
    floor = floor
    ceil = ceil
    round = round
    cos = cos
    sin = sin
    tan = tan
    acos = acos
    asin = asin
    atan = atan
    atan2 = atan2
    sinh = sinh
    cosh = cosh
    tanh = tanh
    asinh = asinh
    acosh = acosh
    atanh = atanh
    isnan = isnan
    isclose = isclose
    allclose = allclose
    array_equal = array_equal
    all = all
    any = any
    where_array = where
    brentq = brentq
    newton = newton
    curve_fit = curve_fit
    polyfit = polyfit
    Poly1d = Poly1d
    diag = diag
    linspace = linspace
    arange = arange
    zeros = zeros
    ones = ones
    delete = delete
    inf = inf
    nan = nan
    random = random
    stats = stats

    class math:
        """Math submodule."""

        power = power
        sqrt = sqrt
        exp = exp
        abs = abs
        cos = cos
        sin = sin
        tan = tan
        acos = acos
        asin = asin
        atan = atan
        atan2 = atan2
        sinh = sinh
        cosh = cosh
        tanh = tanh
        asinh = asinh
        acosh = acosh
        atanh = atanh

    class compare:
        """Comparison submodule."""

        isnan = isnan
        isclose = isclose
        allclose = allclose
        array_equal = array_equal

# =============================================================================
# Quantum Simulators
# =============================================================================
class TableauWrapper:
    """Wrapper for accessing stabilizer/destabilizer tableaus from simulators."""

    def __init__(self, sim: object, *, is_stab: bool) -> None: ...
    def print_tableau(self, *, verbose: bool = False) -> list[str]: ...
    def get_gens_data(self) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[int]]]: ...
    @property
    def col_x(self) -> list[list[int]]: ...
    @property
    def col_z(self) -> list[list[int]]: ...
    @property
    def row_x(self) -> list[list[int]]: ...
    @property
    def row_z(self) -> list[list[int]]: ...

class GateBindingsDict:
    """Special dict that delegates gate lookups to run_gate()."""

    def __getitem__(self, key: str) -> object: ...
    def __setitem__(self, key: str, value: object) -> None: ...
    def __contains__(self, key: str) -> bool: ...
    def get(self, key: str, default: object | None = None) -> object: ...
    def __len__(self) -> int: ...
    def keys(self) -> list[str]: ...

def _gate_bindings_symbols() -> list[tuple[str, bool, str, int]]: ...

class SparseSim:
    """Sparse stabilizer simulator."""

    def __init__(self, num_qubits: int, seed: int | None = None) -> None: ...
    def set_seed(self, seed: int) -> None: ...
    def reset(self) -> SparseSim: ...
    @property
    def num_qubits(self) -> int: ...
    @property
    def stabs(self) -> TableauWrapper: ...
    @property
    def destabs(self) -> TableauWrapper: ...
    @property
    def gens(self) -> tuple[TableauWrapper, TableauWrapper]: ...
    @property
    def bindings(self) -> GateBindingsDict: ...
    def __repr__(self) -> str: ...

class Stab:
    """Generic stabilizer simulator (recommended)."""

    def __init__(self, num_qubits: int, seed: int | None = None) -> None: ...
    def set_seed(self, seed: int) -> None: ...
    def reset(self) -> Stab: ...
    @property
    def num_qubits(self) -> int: ...
    def stab_tableau(self) -> str: ...
    def destab_tableau(self) -> str: ...
    @property
    def stabs(self) -> TableauWrapper: ...
    @property
    def destabs(self) -> TableauWrapper: ...
    @property
    def gens(self) -> tuple[TableauWrapper, TableauWrapper]: ...
    @property
    def bindings(self) -> GateBindingsDict: ...

class StateVec:
    """Rust state vector simulator."""

    def __init__(self, num_qubits: int) -> None: ...
    def reset(self) -> StateVec: ...
    @property
    def gate_capacity(self) -> int | None: ...
    @property
    def num_qubits(self) -> int: ...
    @property
    def vector(self) -> Array: ...
    @property
    def probabilities(self) -> Array: ...
    def probability(self, basis_state: int) -> float: ...
    def vector_big_endian(self) -> Array: ...

class KrausSample:
    """Selected state-vector Kraus trajectory branch."""

    @property
    def operator_index(self) -> int: ...
    @property
    def probability(self) -> float: ...

class MeasurementSample:
    """Selected projective-measurement outcome."""

    @property
    def outcome(self) -> int: ...
    @property
    def probability(self) -> float: ...

class InstrumentSample:
    """Selected state-vector generalized-measurement trajectory."""

    @property
    def outcome(self) -> int: ...
    @property
    def operator_index(self) -> int: ...
    @property
    def outcome_probability(self) -> float: ...
    @property
    def branch_probability(self) -> float: ...

class DensityMatrixDiagnostics:
    """Numerical physicality diagnostics for a density operator."""

    @property
    def trace(self) -> float: ...
    @property
    def trace_imaginary_error(self) -> float: ...
    @property
    def hermiticity_error(self) -> float: ...
    @property
    def minimum_eigenvalue(self) -> float: ...
    def is_physical(self, tolerance: float) -> bool: ...

class QuditError(Exception):
    """Base class for every error raised by the qudit reference simulators.

    The ``kind`` attribute is a stable machine-readable tag for the underlying
    condition, such as ``"LeakagePopulation"`` or ``"NotTracePreserving"``.
    """

    kind: str

class QuditValueError(QuditError, ValueError): ...
class QuditIndexError(QuditError, IndexError): ...
class QuditMemoryError(QuditError, MemoryError): ...

class QuditStateVec:
    """Rust state-vector simulator with a uniform local dimension."""

    def __init__(self, num_sites: int, local_dimension: int, seed: int | None = None) -> None: ...
    @classmethod
    def from_state(
        cls,
        num_sites: int,
        local_dimension: int,
        state: Sequence[complex],
        seed: int | None = None,
    ) -> QuditStateVec: ...
    @staticmethod
    def required_memory_bytes(num_sites: int, local_dimension: int) -> int: ...
    @property
    def num_sites(self) -> int: ...
    @property
    def local_dimension(self) -> int: ...
    @property
    def dimension(self) -> int: ...
    @property
    def state(self) -> list[complex]: ...
    def probability(self, basis_state: int) -> float: ...
    def outcome_probabilities(self, target: int) -> list[float]: ...
    def joint_outcome_probabilities(self, targets: Sequence[int]) -> list[float]: ...
    def apply_operator(self, targets: Sequence[int], operator: Sequence[complex]) -> None: ...
    def apply_embedded_qubit_unitary(self, target: int, qubit_unitary: Sequence[complex]) -> None: ...
    def apply_kraus(self, targets: Sequence[int], operators: Sequence[Sequence[complex]]) -> KrausSample: ...
    def instrument_probabilities(
        self, targets: Sequence[int], outcomes: Sequence[Sequence[Sequence[complex]]]
    ) -> list[float]: ...
    def measure_instrument(
        self, targets: Sequence[int], outcomes: Sequence[Sequence[Sequence[complex]]]
    ) -> InstrumentSample: ...
    def measure(self, target: int) -> int: ...
    def measure_joint(self, targets: Sequence[int]) -> MeasurementSample: ...
    def measure_partition(self, targets: Sequence[int], groups: Sequence[Sequence[int]]) -> MeasurementSample: ...
    def measure_computational(self, target: int) -> bool: ...
    def reset_site(self, target: int) -> None: ...
    def prepare_basis(self, target: int, basis_state: int) -> None: ...
    def reduced_density_matrix(self, targets: Sequence[int]) -> list[complex]: ...

class QutritStateVec(QuditStateVec):
    """QuditStateVec with local dimension fixed to three."""

    def __init__(self, num_sites: int, seed: int | None = None) -> None: ...
    @classmethod
    def from_state(cls, num_sites: int, state: Sequence[complex], seed: int | None = None) -> QutritStateVec: ...
    @staticmethod
    def required_memory_bytes(num_sites: int) -> int: ...

class QuditDensityMatrix:
    """Rust exact density-matrix simulator with a uniform local dimension."""

    def __init__(self, num_sites: int, local_dimension: int, seed: int | None = None) -> None: ...
    @classmethod
    def from_density_matrix(
        cls,
        num_sites: int,
        local_dimension: int,
        density_matrix: Sequence[complex],
        seed: int | None = None,
    ) -> QuditDensityMatrix: ...
    @staticmethod
    def required_memory_bytes(num_sites: int, local_dimension: int) -> int: ...
    @property
    def num_sites(self) -> int: ...
    @property
    def local_dimension(self) -> int: ...
    @property
    def dimension(self) -> int: ...
    @property
    def density_matrix(self) -> list[complex]: ...
    def probability(self, basis_state: int) -> float: ...
    def trace(self) -> complex: ...
    def purity(self) -> float: ...
    def diagnostics(self) -> DensityMatrixDiagnostics: ...
    def validate_physicality(self, tolerance: float) -> None: ...
    def outcome_probabilities(self, target: int) -> list[float]: ...
    def joint_outcome_probabilities(self, targets: Sequence[int]) -> list[float]: ...
    def apply_operator(self, targets: Sequence[int], operator: Sequence[complex]) -> None: ...
    def apply_embedded_qubit_unitary(self, target: int, qubit_unitary: Sequence[complex]) -> None: ...
    def apply_kraus(self, targets: Sequence[int], operators: Sequence[Sequence[complex]]) -> None: ...
    def instrument_probabilities(
        self, targets: Sequence[int], outcomes: Sequence[Sequence[Sequence[complex]]]
    ) -> list[float]: ...
    def measure_instrument(
        self, targets: Sequence[int], outcomes: Sequence[Sequence[Sequence[complex]]]
    ) -> MeasurementSample: ...
    def measure(self, target: int) -> int: ...
    def measure_joint(self, targets: Sequence[int]) -> MeasurementSample: ...
    def measure_partition(self, targets: Sequence[int], groups: Sequence[Sequence[int]]) -> MeasurementSample: ...
    def measure_computational(self, target: int) -> bool: ...
    def reset_site(self, target: int) -> None: ...
    def prepare_basis(self, target: int, basis_state: int) -> None: ...
    def reduced_density_matrix(self, targets: Sequence[int]) -> list[complex]: ...

class QutritDensityMatrix(QuditDensityMatrix):
    """QuditDensityMatrix with local dimension fixed to three."""

    def __init__(self, num_sites: int, seed: int | None = None) -> None: ...
    @classmethod
    def from_density_matrix(
        cls, num_sites: int, density_matrix: Sequence[complex], seed: int | None = None
    ) -> QutritDensityMatrix: ...
    @staticmethod
    def required_memory_bytes(num_sites: int) -> int: ...

def basis_swap(local_dimension: int, first: int, second: int) -> list[complex]: ...
def embedded_qubit_unitary(local_dimension: int, qubit_unitary: Sequence[complex]) -> list[complex]: ...
def qutrit_leakage_channel(probability: float) -> list[list[complex]]: ...
def qutrit_seepage_channel(probability: float, zero_fraction: float) -> list[list[complex]]: ...

class SparseStab:
    """Rust sparse stabilizer simulator."""

    def __init__(self, num_qubits: int, *, seed: int | None = None) -> None: ...
    @property
    def gate_capacity(self) -> int | None: ...
    @property
    def num_qubits(self) -> int: ...
    @property
    def stabs(self) -> TableauWrapper: ...
    def reset(self) -> SparseStab: ...
    def run_gate_internal(
        self, symbol: str, location: tuple[int, ...], params: dict[str, Any] | None = None
    ) -> int | None: ...
    def signed_stabilizers(self) -> list[tuple[list[int], list[int], Literal[0, 1, 2, 3]]]:
        """Snapshot (xs, zs, p) rows representing i**p X(xs) Z(zs) in stabilizer order."""
        ...

class Stabilizer:
    """Rust stabilizer simulator."""

    def __init__(self, num_qubits: int, *, seed: int | None = None) -> None: ...
    @property
    def gate_capacity(self) -> int | None: ...
    @property
    def num_qubits(self) -> int: ...

class StabVec:
    """Rust Clifford+RZ simulator (stabilizer sum / StabVec).

    pruning_threshold must be finite and satisfy 0.0 <= threshold < 1.0.
    Invalid values raise ValueError.
    """

    def __init__(
        self,
        num_qubits: int,
        seed: int | None = None,
        pruning_threshold: float | None = None,
    ) -> None: ...
    @property
    def gate_capacity(self) -> int | None: ...
    @property
    def num_qubits(self) -> int: ...
    @property
    def num_terms(self) -> int: ...

class CoinToss:
    """Coin toss simulator for random measurement outcomes."""

    def __init__(self, num_qubits: int, prob: float = 0.5, seed: int | None = None) -> None: ...
    @property
    def gate_capacity(self) -> int | None: ...
    @property
    def num_qubits(self) -> int: ...

# =============================================================================
# Engine Types
# =============================================================================
class SparseStabEngine:
    """Sparse stabilizer engine."""

    ...

class StateVecEngine:
    """State vector engine."""

    ...

# =============================================================================
# Program Types
# =============================================================================
class QasmProgram:
    """OpenQASM program representation."""

    ...

class QisProgram:
    """QIS program representation."""

    ...

class PhirJsonProgram:
    """PHIR JSON program representation."""

    ...

class WasmProgram:
    """WebAssembly program representation."""

    ...

class WatProgram:
    """WebAssembly Text format program representation."""

    ...

# =============================================================================
# Engine Builders
# =============================================================================
class QasmEngineBuilder:
    """Builder for QASM engines."""

    ...

class QisEngineBuilder:
    """Builder for QIS engines."""

    def runtime_decoder(
        self, factory: object, *, capture_batches: bool = False, capture_control_flow: bool = False
    ) -> QisEngineBuilder:
        """Configure a zero-argument factory returning a fresh shot-local decoder session."""
        ...

    def scoped_execution(self, enabled: bool = True) -> QisEngineBuilder: ...
    def scheduled_batches(self, enabled: bool = True) -> QisEngineBuilder: ...
    def scheduled_event_batches(self, enabled: bool = True) -> QisEngineBuilder: ...
    def selene_runtime(
        self,
        runtime_name: str | None = None,
        *,
        custom_event_policy: str = "reject_unhandled",
        native_gates: list[str] | None = None,
        batch_adapter_factory: Callable[[], object] | None = None,
        clock_model: str = "continuous",
    ) -> QisEngineBuilder: ...
    def selene_runtime_plugin(
        self,
        library_file: str,
        init_args: list[str] | None = None,
        library_search_dirs: list[str] | None = None,
        *,
        custom_event_policy: str = "reject_unhandled",
        native_gates: list[str] | None = None,
        batch_adapter_factory: Callable[[], object] | None = None,
        clock_model: str = "continuous",
    ) -> QisEngineBuilder: ...

class PhirJsonEngineBuilder:
    """Builder for PHIR JSON engines."""

    ...

class SimBuilder:
    """General simulation builder."""

    def python_worker_context(self, enabled: bool = True) -> SimBuilder:
        """Opt into Python context persistence across a QIS worker's callbacks/shots."""
        ...

class StateVectorEngineBuilder:
    """Builder for state vector engines."""

    ...

class SparseStabEngineBuilder:
    """Builder for sparse stabilizer engines."""

    ...

class StabilizerEngineBuilder:
    """Builder for stabilizer engines."""

    ...

class StabVecEngineBuilder:
    """Builder for StabVec (Clifford+RZ) engines."""

    ...

class DensityMatrixEngineBuilder:
    """Builder for density matrix engines."""

    ...

class CoinTossEngineBuilder:
    """Builder for coin toss engines."""

    ...

class QisInterfaceBuilder:
    """Builder for QIS interfaces."""

    ...

# =============================================================================
# Noise Model Builders
# =============================================================================
class PauliLeakageDict:
    """Validated normalized distribution of Pauli and ``L`` events."""

    def __init__(self, events: dict[str, float]) -> None: ...
    @property
    def arity(self) -> int: ...
    @property
    def events(self) -> dict[str, float]: ...
    def to_dict(self) -> dict[str, float]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, event: str) -> float: ...
    def __contains__(self, event: str) -> bool: ...
    def get(self, event: str) -> float | None: ...
    def keys(self) -> list[str]: ...
    def items(self) -> list[tuple[str, float]]: ...
    def values(self) -> list[float]: ...
    def tensor(self, other: PauliLeakageDict) -> PauliLeakageDict: ...
    def __mul__(self, other: PauliLeakageDict) -> PauliLeakageDict: ...

class PauliLeakageChannel:
    """Stochastic single-qubit Pauli-plus-leakage channel."""

    def __init__(
        self,
        probability: float,
        events: dict[str, float] | PauliLeakageDict,
    ) -> None: ...
    @property
    def probability(self) -> float: ...
    @property
    def events(self) -> dict[str, float]: ...
    @property
    def event_dict(self) -> PauliLeakageDict: ...
    def __mul__(self, other: PauliLeakageChannel) -> P2PauliLeakageStep: ...

class TwoQubitPauliLeakageChannel:
    """Stochastic joint two-qubit Pauli-plus-leakage channel."""

    def __init__(
        self,
        probability: float,
        events: dict[str, float] | PauliLeakageDict,
    ) -> None: ...
    @property
    def probability(self) -> float: ...
    @property
    def events(self) -> dict[str, float]: ...
    @property
    def event_dict(self) -> PauliLeakageDict: ...

class P2PauliLeakageStep:
    """Independent-leg or joint Pauli-plus-leakage step at a two-qubit hook."""

    @staticmethod
    def independent(
        first: PauliLeakageChannel,
        second: PauliLeakageChannel,
    ) -> P2PauliLeakageStep: ...
    @staticmethod
    def tensor_product(
        first: PauliLeakageChannel,
        second: PauliLeakageChannel,
    ) -> P2PauliLeakageStep: ...
    @staticmethod
    def same_on_each(channel: PauliLeakageChannel) -> P2PauliLeakageStep: ...
    @staticmethod
    def joint(channel: TwoQubitPauliLeakageChannel) -> P2PauliLeakageStep: ...

class TransitionDict:
    """Validated conditional-transition mapping over ``{0, 1, L}^arity``.

    ``a * b`` is the tensor/Kronecker product. In a two-qubit mapping, ``*`` in
    the same source and destination position is an unmeasured identity wire.
    Products of two one-qubit dictionaries expose wildcard rows, preserving identity
    wires when reconstructed from ``transitions`` or ``to_dict()``. Higher-arity
    products expose expanded rows.
    Concrete one- and two-qubit maps require every computational completion of
    each supplied leakage pattern; missing source rows raise ValueError.
    """

    def __init__(self, transitions: dict[str, float] | dict[str, dict[str, float]]) -> None: ...
    @property
    def arity(self) -> int: ...
    @property
    def transitions(self) -> dict[str, dict[str, float]]: ...
    def to_dict(self) -> dict[str, dict[str, float]]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, source: str) -> dict[str, float]: ...
    def __contains__(self, source: str) -> bool: ...
    def get(self, source: str) -> dict[str, float] | None: ...
    def keys(self) -> list[str]: ...
    def items(self) -> list[tuple[str, dict[str, float]]]: ...
    def values(self) -> list[dict[str, float]]: ...
    def tensor(self, other: TransitionDict) -> TransitionDict: ...
    def __mul__(self, other: TransitionDict) -> TransitionDict: ...

class StateTransitionChannel:
    """Conditional population channel on ``0``, ``1``, and ``L``.

    Each supplied source row sums to one. Computational rows must be supplied
    together: firing performs MZ even for explicit identity rows.
    """

    def __init__(
        self,
        probability: float,
        transitions: dict[str, float] | dict[str, dict[str, float]] | TransitionDict,
    ) -> None: ...
    @staticmethod
    def leak_recovery(probability: float, p_zero: float = 0.5) -> StateTransitionChannel: ...
    @property
    def probability(self) -> float: ...
    @property
    def transitions(self) -> dict[str, dict[str, float]]: ...
    @property
    def transition_dict(self) -> TransitionDict: ...
    def __mul__(self, other: StateTransitionChannel) -> P2TransitionStep: ...

class TwoQubitStateTransitionChannel:
    """Joint conditional population channel on two effective qutrits.

    A matching ``*`` in one source/destination position leaves that qubit
    untouched and unresolved. Rules for ``*x`` and ``x*`` may coexist.
    Concrete rows require both 0L/1L, both L0/L1, or all 00/01/10/11 when any
    row in that group is supplied; LL stands alone. Missing rows raise ValueError
    naming each incomplete leakage pattern (C denotes 0 or 1) and its missing sources.
    A selected channel measures a non-leaked leg only when it depends on that
    leg's computational state and a row matches the pair's leakage pattern.
    Unmatched patterns and wildcard/tensor identity legs remain unmeasured.
    """

    def __init__(
        self,
        probability: float,
        transitions: dict[str, float] | dict[str, dict[str, float]] | TransitionDict,
    ) -> None: ...
    @property
    def probability(self) -> float: ...
    @property
    def transitions(self) -> dict[str, dict[str, float]]: ...
    @property
    def transition_dict(self) -> TransitionDict: ...

class P2TransitionStep:
    """Independent-leg or joint transition step at a two-qubit gate hook."""

    @staticmethod
    def independent(
        first: StateTransitionChannel,
        second: StateTransitionChannel,
    ) -> P2TransitionStep: ...
    @staticmethod
    def tensor_product(
        first: StateTransitionChannel,
        second: StateTransitionChannel,
    ) -> P2TransitionStep: ...
    @staticmethod
    def same_on_each(channel: StateTransitionChannel) -> P2TransitionStep: ...
    @staticmethod
    def joint(channel: TwoQubitStateTransitionChannel) -> P2TransitionStep: ...

class GeneralNoiseModelBuilder:
    """Builder for general noise models.

    Hook probabilities use the global and corresponding p1/p2 scale factors.
    Scaled hook probabilities outside [0, 1] raise ValueError; each independent
    leg is checked separately.
    """

    def with_config_json(self, json: str) -> GeneralNoiseModelBuilder:
        """Apply model JSON; schema and recorded setter errors raise ValueError."""
        ...

    def with_p1_pauli_leakage_channels_before_gate(
        self, channels: list[PauliLeakageChannel]
    ) -> GeneralNoiseModelBuilder: ...
    def add_p1_pauli_leakage_channel_before_gate(self, channel: PauliLeakageChannel) -> GeneralNoiseModelBuilder: ...
    def with_p1_pauli_leakage_channels_after_gate(
        self, channels: list[PauliLeakageChannel]
    ) -> GeneralNoiseModelBuilder: ...
    def add_p1_pauli_leakage_channel_after_gate(self, channel: PauliLeakageChannel) -> GeneralNoiseModelBuilder: ...
    def with_p1_transition_channels_before_gate(
        self, channels: list[StateTransitionChannel]
    ) -> GeneralNoiseModelBuilder: ...
    def add_p1_transition_channel_before_gate(self, channel: StateTransitionChannel) -> GeneralNoiseModelBuilder: ...
    def with_p1_transition_channels_after_gate(
        self, channels: list[StateTransitionChannel]
    ) -> GeneralNoiseModelBuilder: ...
    def add_p1_transition_channel_after_gate(self, channel: StateTransitionChannel) -> GeneralNoiseModelBuilder: ...
    def with_p2_pauli_leakage_steps_before_gate(self, steps: list[P2PauliLeakageStep]) -> GeneralNoiseModelBuilder: ...
    def add_p2_pauli_leakage_step_before_gate(self, step: P2PauliLeakageStep) -> GeneralNoiseModelBuilder: ...
    def add_p2_pauli_leakage_channel_before_gate(self, channel: PauliLeakageChannel) -> GeneralNoiseModelBuilder: ...
    def with_p2_pauli_leakage_steps_after_gate(self, steps: list[P2PauliLeakageStep]) -> GeneralNoiseModelBuilder: ...
    def add_p2_pauli_leakage_step_after_gate(self, step: P2PauliLeakageStep) -> GeneralNoiseModelBuilder: ...
    def add_p2_pauli_leakage_channel_after_gate(self, channel: PauliLeakageChannel) -> GeneralNoiseModelBuilder: ...
    def with_p2_transition_steps_before_gate(self, steps: list[P2TransitionStep]) -> GeneralNoiseModelBuilder: ...
    def add_p2_transition_step_before_gate(self, step: P2TransitionStep) -> GeneralNoiseModelBuilder: ...
    def add_p2_transition_channel_before_gate(
        self, channel: StateTransitionChannel | TwoQubitStateTransitionChannel
    ) -> GeneralNoiseModelBuilder: ...
    def with_p2_transition_steps_after_gate(self, steps: list[P2TransitionStep]) -> GeneralNoiseModelBuilder: ...
    def add_p2_transition_step_after_gate(self, step: P2TransitionStep) -> GeneralNoiseModelBuilder: ...
    def add_p2_transition_channel_after_gate(
        self, channel: StateTransitionChannel | TwoQubitStateTransitionChannel
    ) -> GeneralNoiseModelBuilder: ...

class DepolarizingNoiseModelBuilder:
    """Builder for depolarizing noise models."""

    ...

class BiasedDepolarizingNoiseModelBuilder:
    """Builder for biased depolarizing noise models."""

    ...

# =============================================================================
# PHIR Types
# =============================================================================
class PhirJsonEngine:
    """PHIR JSON execution engine."""

    ...

class PhirJsonSimulation:
    """PHIR JSON simulation instance."""

    ...

# =============================================================================
# Result Types
# =============================================================================
class ByteMessage:
    """Binary message type for efficient data transfer."""

    ...

class ByteMessageBuilder:
    """Builder for ByteMessage objects."""

    ...

class ShotMap:
    """Results with separate, shot-aligned exit diagnostics."""

    @property
    def program_exits(self) -> list[dict[str, int | str] | None]:
        """Each item is None or {"code": int, "message": str}."""
        ...

class ShotVec:
    """Results with separate, shot-aligned exit diagnostics."""

    @property
    def program_exits(self) -> list[dict[str, int | str] | None]:
        """Each item is None or {"code": int, "message": str}."""
        ...

# =============================================================================
# Quantum Types
# =============================================================================
class Pauli:
    """Single Pauli operator (I, X, Y, Z)."""

    ...

class PauliString:
    """String of Pauli operators."""

    def __init__(
        self,
        paulis: list[tuple[Pauli, SupportsIndex]] | list[Pauli] | None = None,
        phase: int = 0,
    ) -> None: ...
    @staticmethod
    def from_str(s: str) -> PauliString: ...
    @staticmethod
    def from_dense_str(s: str) -> PauliString: ...
    @staticmethod
    def from_sparse_str(s: str) -> PauliString: ...
    @staticmethod
    def X(qubit: SupportsIndex) -> PauliString: ...
    @staticmethod
    def Y(qubit: SupportsIndex) -> PauliString: ...
    @staticmethod
    def Z(qubit: SupportsIndex) -> PauliString: ...
    @staticmethod
    def I() -> PauliString: ...  # noqa: E743
    def to_dense_str(self, num_qubits: int | None = None) -> str:
        """Format with phase prefix; raise ValueError if non-identity support exceeds the width."""
        ...

    def to_sparse_str(self) -> str: ...
    def get_phase(self) -> int: ...
    def get_paulis(self) -> list[tuple[Pauli, int]]: ...
    def to_matrix(self, num_qubits: int | None = None) -> list[list[tuple[float, float]]]: ...
    def commutes_with(self, other: PauliString) -> bool: ...
    def qubitwise_commutes_with(self, other: PauliString) -> bool: ...
    def anticommutes_with(self, other: PauliString) -> bool: ...
    def weight(self) -> int: ...
    def qubits(self) -> list[int]: ...
    def __and__(self, other: PauliString) -> PauliString: ...
    def __mul__(self, other: PauliString) -> PauliString: ...
    def __neg__(self) -> PauliString: ...
    def __eq__(self, other: object) -> bool: ...

def X(qubit: SupportsIndex) -> PauliString: ...
def Xs(qubits: Sequence[SupportsIndex]) -> PauliString: ...
def Y(qubit: SupportsIndex) -> PauliString: ...
def Ys(qubits: Sequence[SupportsIndex]) -> PauliString: ...
def Z(qubit: SupportsIndex) -> PauliString: ...
def Zs(qubits: Sequence[SupportsIndex]) -> PauliString: ...

class PauliStabilizerGroup:
    """A group of commuting real-phase Paulis that does not generate -I."""

    def __init__(self, generators: list[PauliString]) -> None: ...
    @staticmethod
    def from_str(s: str) -> PauliStabilizerGroup: ...
    def rank(self) -> int: ...
    def num_qubits(self) -> int: ...
    def num_generators(self) -> int: ...
    def is_independent(self) -> bool: ...
    def contains(self, pauli: PauliString) -> bool: ...
    def contains_with_phase(self, pauli: PauliString) -> bool: ...
    def stabilizers(self) -> list[PauliString]: ...
    def elements(self) -> list[PauliString]: ...
    def element(self, mask: SupportsIndex) -> PauliString:
        """Select original generators using an unsigned 64-bit integer mask.

        Generators at indices >= 64 cannot be selected, even in larger groups.
        Bool/non-integers raise TypeError; out-of-range masks raise ValueError.
        """
        ...

    def add_generator(self, generator: PauliString) -> None: ...
    def remove_generator(self, index: SupportsIndex) -> PauliString: ...
    def merge(self, other: PauliStabilizerGroup) -> None: ...
    def to_dense_str(self) -> str:
        """Format one Pauli per line with phase prefix, padded to num_qubits."""
        ...

    def __str__(self) -> str: ...
    def to_sparse_str(self) -> str: ...
    def __len__(self) -> int: ...

class StabilizerCode:
    """A stabilizer group with an explicit physical-qubit count."""

    def __init__(self, group: PauliStabilizerGroup, num_qubits: int | None = None) -> None: ...
    @staticmethod
    def repetition(n: int) -> StabilizerCode: ...
    @staticmethod
    def steane() -> StabilizerCode: ...
    @staticmethod
    def five_qubit() -> StabilizerCode: ...
    @staticmethod
    def shor() -> StabilizerCode: ...
    @staticmethod
    def four_two_two() -> StabilizerCode: ...
    @staticmethod
    def toric(l: int) -> StabilizerCode: ...
    def num_qubits(self) -> int: ...
    def num_logical_qubits(self) -> int: ...
    def code_parameters(self) -> str: ...
    def distance(self) -> int | None: ...
    def syndrome(self, error: PauliString) -> list[bool]: ...
    def logical_operators(self) -> list[PauliString]: ...
    def group(self) -> PauliStabilizerGroup: ...

class DistanceResult:
    """A code distance and one minimum-weight logical operator."""

    @property
    def distance(self) -> int: ...
    @property
    def min_weight_operator(self) -> PauliString: ...
    def __repr__(self) -> str: ...

class LogicalOperatorInfo:
    """A minimum-weight logical operator and its logical equivalence."""

    @property
    def operator(self) -> PauliString: ...
    @property
    def weight(self) -> int: ...
    @property
    def equivalent_logicals(self) -> list[tuple[str, int]]: ...
    def equivalence_string(self) -> str: ...
    def __repr__(self) -> str: ...

class ParityCheckMatrix:
    """A role-neutral binary parity-check matrix."""

    def __init__(self, rows: Sequence[Sequence[int]]) -> None: ...
    @classmethod
    def from_dense(cls, rows: Sequence[Sequence[int]]) -> ParityCheckMatrix: ...
    @classmethod
    def zeros(cls, num_checks: int, num_qubits: int) -> ParityCheckMatrix: ...
    def num_checks(self) -> int: ...
    def num_qubits(self) -> int: ...
    def rank(self) -> int: ...
    def rows(self) -> list[list[int]]: ...
    def to_x_stabilizers(self) -> list[PauliString]: ...
    def to_z_stabilizers(self) -> list[PauliString]: ...
    def __repr__(self) -> str: ...

class SymplecticMatrix:
    """A binary symplectic matrix whose rows represent Pauli operators."""

    def __init__(self, rows: Sequence[Sequence[int]]) -> None: ...
    @classmethod
    def from_dense(cls, rows: Sequence[Sequence[int]]) -> SymplecticMatrix: ...
    @classmethod
    def zeros(cls, num_rows: int, num_qubits: int) -> SymplecticMatrix: ...
    def num_rows(self) -> int: ...
    def num_qubits(self) -> int: ...
    def rank(self) -> int: ...
    def rows(self) -> list[list[int]]: ...
    def x_block(self) -> list[list[int]]: ...
    def z_block(self) -> list[list[int]]: ...
    def to_positive_paulis(self) -> list[PauliString]: ...
    def __repr__(self) -> str: ...

class StabilizerCodeSpecBuilder:
    """Mutable Python wrapper around the consuming Rust specification builder."""

    def check(self, op: PauliString) -> None: ...
    def checks_from_css(self, x_stabilizers: ParityCheckMatrix, z_stabilizers: ParityCheckMatrix) -> None: ...
    def checks_from_symplectic(self, matrix: SymplecticMatrix) -> None: ...
    def logical_z(self, op: PauliString) -> None: ...
    def logical_x(self, op: PauliString) -> None: ...
    def build(self) -> StabilizerCodeSpec: ...
    def build_verified(self) -> StabilizerCodeSpec: ...
    def build_with_discovered_logicals(self) -> StabilizerCodeSpec: ...

class StabilizerCodeSpec:
    """A complete stabilizer-code specification with paired logical operators."""

    def __init__(
        self,
        num_qubits: int,
        stabilizers: list[PauliString],
        logical_zs: list[PauliString],
        logical_xs: list[PauliString],
    ) -> None: ...
    @staticmethod
    def builder(num_qubits: int) -> StabilizerCodeSpecBuilder: ...
    @classmethod
    def from_stabilizer_code(cls, code: StabilizerCode) -> StabilizerCodeSpec: ...
    @property
    def num_qubits(self) -> int: ...
    @property
    def num_logical_qubits(self) -> int: ...
    @property
    def stabilizers(self) -> list[PauliString]: ...
    @property
    def destabilizers(self) -> list[PauliString]: ...
    @property
    def logical_zs(self) -> list[PauliString]: ...
    @property
    def logical_xs(self) -> list[PauliString]: ...
    def verify(self) -> None: ...
    def distance(
        self, max_weight: int | None = None, css: bool = False, verbose: bool = False
    ) -> DistanceResult | None: ...
    def min_weight_logicals(
        self, max_weight: int | None = None, css: bool = False, verbose: bool = False
    ) -> list[LogicalOperatorInfo]: ...
    def shortest_logicals(
        self,
        delta: int = 0,
        max_weight: int | None = None,
        css: bool = False,
        verbose: bool = False,
    ) -> list[LogicalOperatorInfo]: ...
    def __str__(self) -> str: ...
    def __repr__(self) -> str: ...

class PauliSequence:
    """Ordered sequence of Pauli operators with symplectic analysis."""

    def to_dense_str(self) -> str:
        """Format one Pauli per line with phase prefix, padded to num_qubits."""
        ...

    def __str__(self) -> str: ...
    def group_commuting(self) -> list[PauliSequence]: ...

class CliffordRep:
    """Clifford gate in the Heisenberg picture."""

    # Core
    @staticmethod
    def identity(num_qubits: int) -> CliffordRep: ...

    # Pauli gates
    @staticmethod
    def x(q: int) -> CliffordRep: ...
    @staticmethod
    def y(q: int) -> CliffordRep: ...
    @staticmethod
    def z(q: int) -> CliffordRep: ...

    # Hadamard variants
    @staticmethod
    def h(q: int) -> CliffordRep: ...
    @staticmethod
    def h2(q: int) -> CliffordRep: ...
    @staticmethod
    def h3(q: int) -> CliffordRep: ...
    @staticmethod
    def h4(q: int) -> CliffordRep: ...
    @staticmethod
    def h5(q: int) -> CliffordRep: ...
    @staticmethod
    def h6(q: int) -> CliffordRep: ...

    # Sqrt gates and daggers
    @staticmethod
    def sx(q: int) -> CliffordRep: ...
    @staticmethod
    def sxdg(q: int) -> CliffordRep: ...
    @staticmethod
    def sy(q: int) -> CliffordRep: ...
    @staticmethod
    def sydg(q: int) -> CliffordRep: ...
    @staticmethod
    def sz(q: int) -> CliffordRep: ...
    @staticmethod
    def szdg(q: int) -> CliffordRep: ...

    # Face gates
    @staticmethod
    def f(q: int) -> CliffordRep: ...
    @staticmethod
    def fdg(q: int) -> CliffordRep: ...
    @staticmethod
    def f2(q: int) -> CliffordRep: ...
    @staticmethod
    def f2dg(q: int) -> CliffordRep: ...
    @staticmethod
    def f3(q: int) -> CliffordRep: ...
    @staticmethod
    def f3dg(q: int) -> CliffordRep: ...
    @staticmethod
    def f4(q: int) -> CliffordRep: ...
    @staticmethod
    def f4dg(q: int) -> CliffordRep: ...

    # Two-qubit gates
    @staticmethod
    def cx(c: int, t: int) -> CliffordRep: ...
    @staticmethod
    def cy(c: int, t: int) -> CliffordRep: ...
    @staticmethod
    def cz(a: int, b: int) -> CliffordRep: ...
    @staticmethod
    def swap(a: int, b: int) -> CliffordRep: ...
    @staticmethod
    def sxx(a: int, b: int) -> CliffordRep: ...
    @staticmethod
    def sxxdg(a: int, b: int) -> CliffordRep: ...
    @staticmethod
    def syy(a: int, b: int) -> CliffordRep: ...
    @staticmethod
    def syydg(a: int, b: int) -> CliffordRep: ...
    @staticmethod
    def szz(a: int, b: int) -> CliffordRep: ...
    @staticmethod
    def szzdg(a: int, b: int) -> CliffordRep: ...
    @staticmethod
    def iswap(a: int, b: int) -> CliffordRep: ...
    @staticmethod
    def g(a: int, b: int) -> CliffordRep: ...

    # Enumeration and random sampling
    @staticmethod
    def single_qubit_cliffords(qubit: int) -> list[CliffordRep]: ...
    @staticmethod
    def random_single_qubit(qubit: int) -> CliffordRep: ...
    @staticmethod
    def random(num_qubits: int, depth: int | None = None) -> CliffordRep: ...
    @staticmethod
    def from_pauli_string(pauli: PauliString) -> CliffordRep: ...

    # Operations
    def compose(self, other: CliffordRep) -> CliffordRep: ...
    def inverse(self) -> CliffordRep: ...
    def extended_to(self, n: int) -> CliffordRep: ...
    def apply(self, pauli: PauliString) -> PauliString: ...
    def apply_to_group(self, group: PauliStabilizerGroup) -> PauliStabilizerGroup: ...
    def is_valid(self) -> bool: ...
    def num_qubits(self) -> int: ...
    def x_image(self, qubit: int) -> PauliString: ...
    def z_image(self, qubit: int) -> PauliString: ...
    def __mul__(self, other: CliffordRep) -> CliffordRep: ...
    def __str__(self) -> str: ...
    def __repr__(self) -> str: ...

class PauliProp:
    """Width-independent Pauli tracker (Rust implementation)."""

    def __init__(self, *, track_sign: bool = False) -> None: ...
    @property
    def gate_capacity(self) -> int | None: ...
    @property
    def track_sign(self) -> bool: ...
    def dense_string(self, num_qubits: int | None = None) -> str:
        """Format without phase; None uses natural width, insufficient width raises ValueError."""
        ...

    def to_dense_string(self, num_qubits: int | None = None) -> str:
        """Format with tracked phase; None uses natural width, insufficient width raises ValueError."""
        ...

    def sparse_string(self) -> str: ...

ComplexMatrix = Sequence[Sequence[complex]]
RealMatrix = Sequence[Sequence[float]]
PauliProbabilityMap = Mapping[str | PauliString, float] | Sequence[tuple[str | PauliString, float]]

class PauliChannel:
    """Sparse Pauli error channel represented by probabilities."""

    @staticmethod
    def one_qubit(px: float, py: float, pz: float) -> PauliChannel: ...
    @staticmethod
    def from_probabilities(
        num_qubits: int,
        probabilities: PauliProbabilityMap,
    ) -> PauliChannel: ...
    def num_qubits(self) -> int: ...
    def probabilities(self) -> dict[str, float]: ...
    def total_error_rate(self) -> float: ...
    def to_ptm(self) -> Ptm: ...

class Ptm:
    """Dense Pauli transfer matrix."""

    def __init__(self, num_qubits: int, matrix: RealMatrix) -> None: ...
    @staticmethod
    def identity(num_qubits: int) -> Ptm: ...
    def num_qubits(self) -> int: ...
    def matrix(self) -> list[list[float]]: ...
    def entry(self, output: int, input: int) -> float: ...
    def to_choi(self) -> ChoiMatrix: ...
    def to_kraus(self) -> KrausOps: ...
    def to_superop(self) -> SuperOp: ...
    def to_chi(self) -> ChiMatrix: ...

class KrausOps:
    """Kraus-operator channel representation."""

    def __init__(self, num_qubits: int, operators: Sequence[ComplexMatrix]) -> None: ...
    def num_qubits(self) -> int: ...
    def operators(self) -> list[list[list[complex]]]: ...
    def is_trace_preserving(self) -> bool: ...
    def to_ptm(self) -> Ptm: ...
    def to_choi(self) -> ChoiMatrix: ...
    def to_superop(self) -> SuperOp: ...
    def to_chi(self) -> ChiMatrix: ...
    def to_stinespring(self) -> Stinespring: ...

class ChoiMatrix:
    """Choi-matrix channel representation."""

    def __init__(self, num_qubits: int, matrix: ComplexMatrix) -> None: ...
    def num_qubits(self) -> int: ...
    def matrix(self) -> list[list[complex]]: ...
    def apply_to_operator(self, operator: ComplexMatrix) -> list[list[complex]]: ...
    def partial_trace_output(self) -> list[list[complex]]: ...
    def partial_trace_input(self) -> list[list[complex]]: ...
    def is_completely_positive(self) -> bool: ...
    def is_trace_preserving(self) -> bool: ...
    def is_cptp(self) -> bool: ...
    def is_unital(self) -> bool: ...
    def to_ptm(self) -> Ptm: ...
    def to_kraus(self) -> KrausOps: ...
    def to_superop(self) -> SuperOp: ...
    def to_chi(self) -> ChiMatrix: ...

class SuperOp:
    """Column-stacked superoperator channel representation."""

    def __init__(self, num_qubits: int, matrix: ComplexMatrix) -> None: ...
    def num_qubits(self) -> int: ...
    def matrix(self) -> list[list[complex]]: ...
    def to_choi(self) -> ChoiMatrix: ...
    def to_ptm(self) -> Ptm: ...
    def to_kraus(self) -> KrausOps: ...
    def compose(self, other: SuperOp) -> SuperOp: ...
    def tensor(self, other: SuperOp) -> SuperOp: ...

class ChiMatrix:
    """Pauli-basis process matrix."""

    def __init__(self, num_qubits: int, matrix: ComplexMatrix) -> None: ...
    def num_qubits(self) -> int: ...
    def matrix(self) -> list[list[complex]]: ...
    def to_choi(self) -> ChoiMatrix: ...
    def to_ptm(self) -> Ptm: ...

class Stinespring:
    """Stinespring isometry channel representation."""

    def __init__(self, num_qubits: int, isometry: ComplexMatrix) -> None: ...
    def num_qubits(self) -> int: ...
    def environment_dim(self) -> int: ...
    def isometry(self) -> list[list[complex]]: ...
    def to_kraus(self) -> KrausOps: ...
    def to_choi(self) -> ChoiMatrix: ...
    def to_superop(self) -> SuperOp: ...

def state_fidelity(left: Sequence[complex], right: Sequence[complex]) -> float: ...
def state_fidelity_with_density_matrix(rho: ComplexMatrix, psi: Sequence[complex]) -> float: ...
def purity(rho: ComplexMatrix) -> float: ...
def entropy(rho: ComplexMatrix) -> float: ...
def shannon_entropy(probabilities: Sequence[float], base: float) -> float: ...
def negativity(rho: ComplexMatrix, dims: Sequence[int], subsystem: int) -> float: ...
def logarithmic_negativity(rho: ComplexMatrix, dims: Sequence[int], subsystem: int) -> float: ...
def schmidt_decomposition(
    state: Sequence[complex],
    dims: Sequence[int],
    left_subsystems: Sequence[int],
) -> list[tuple[float, list[complex], list[complex]]]: ...
def partial_trace_subsystems(
    rho: ComplexMatrix,
    dims: Sequence[int],
    traced_subsystems: Sequence[int],
) -> list[list[complex]]: ...
def partial_trace_qubits(
    rho: ComplexMatrix,
    num_qubits: int,
    traced_qubits: Sequence[int],
) -> list[list[complex]]: ...
def hellinger_distance(left: Sequence[float], right: Sequence[float]) -> float: ...
def hellinger_fidelity(left: Sequence[float], right: Sequence[float]) -> float: ...
def process_fidelity(left: Ptm, right: Ptm) -> float: ...
def average_gate_fidelity(left: Ptm, right: Ptm) -> float: ...
def gate_error(left: Ptm, right: Ptm) -> float: ...
def pauli_channel_diamond_norm(left: PauliChannel, right: PauliChannel) -> float: ...
def pauli_channel_diamond_distance(left: PauliChannel, right: PauliChannel) -> float: ...
def random_density_matrix(num_qubits: int, seed: int) -> list[list[complex]]: ...
def random_quantum_channel(num_qubits: int, num_kraus: int, seed: int) -> KrausOps: ...

# =============================================================================
# Clifford Gate Constructors
# =============================================================================

# Hadamard variants
def H(q: int) -> CliffordRep: ...
def H2(q: int) -> CliffordRep: ...
def H3(q: int) -> CliffordRep: ...
def H4(q: int) -> CliffordRep: ...
def H5(q: int) -> CliffordRep: ...
def H6(q: int) -> CliffordRep: ...

# Sqrt gates and daggers
def SX(q: int) -> CliffordRep: ...
def SXdg(q: int) -> CliffordRep: ...
def SY(q: int) -> CliffordRep: ...
def SYdg(q: int) -> CliffordRep: ...
def SZ(q: int) -> CliffordRep: ...
def SZdg(q: int) -> CliffordRep: ...

# Face gates
def F(q: int) -> CliffordRep: ...
def Fdg(q: int) -> CliffordRep: ...
def F2(q: int) -> CliffordRep: ...
def F2dg(q: int) -> CliffordRep: ...
def F3(q: int) -> CliffordRep: ...
def F3dg(q: int) -> CliffordRep: ...
def F4(q: int) -> CliffordRep: ...
def F4dg(q: int) -> CliffordRep: ...

# Two-qubit gates
def CX(c: int, t: int) -> CliffordRep: ...
def CY(c: int, t: int) -> CliffordRep: ...
def CZ(a: int, b: int) -> CliffordRep: ...
def SWAP(a: int, b: int) -> CliffordRep: ...
def SXX(a: int, b: int) -> CliffordRep: ...
def SXXdg(a: int, b: int) -> CliffordRep: ...
def SYY(a: int, b: int) -> CliffordRep: ...
def SYYdg(a: int, b: int) -> CliffordRep: ...
def SZZ(a: int, b: int) -> CliffordRep: ...
def SZZdg(a: int, b: int) -> CliffordRep: ...
def ISWAP(a: int, b: int) -> CliffordRep: ...
def G(a: int, b: int) -> CliffordRep: ...

# =============================================================================
# Graph Module
# =============================================================================
class Graph:
    """Graph data structure for MWPM and other algorithms."""

    ...

class graph:
    """Graph algorithms module."""

    Graph = Graph
    # Additional graph functions would go here

# =============================================================================
# LLVM/IR Modules
# =============================================================================
class ir:
    """LLVM IR generation module."""

    ...

class binding:
    """LLVM binding generation module."""

    ...

class llvm:
    """LLVM namespace module."""

    ...

# =============================================================================
# Tick Circuit
# =============================================================================

PHYSICAL_DURATION_META_KEY: str

def is_supported_noop_or_metadata_gate(gate_type: GateType) -> bool:
    """Return whether the gate is transparent to Pauli propagation."""
    ...

class GateType:
    """Gate type marker."""

    H: GateType
    X: GateType
    Y: GateType
    Z: GateType
    S: GateType
    Sdg: GateType
    SX: GateType
    SXdg: GateType
    SY: GateType
    SYdg: GateType
    T: GateType
    Tdg: GateType
    I: GateType
    CX: GateType
    CY: GateType
    CZ: GateType
    RX: GateType
    RY: GateType
    RZ: GateType
    RXX: GateType
    RYY: GateType
    RZZ: GateType
    RXYXY2Q: GateType
    RXY1Q: GateType
    U: GateType
    F: GateType
    Fdg: GateType
    SXX: GateType
    SXXdg: GateType
    SYY: GateType
    SYYdg: GateType
    SZZ: GateType
    SZZdg: GateType
    SWAP: GateType
    CH: GateType
    CCX: GateType
    MeasureX: GateType
    Measure: GateType
    MeasureZ: GateType
    MeasureFree: GateType
    PrepX: GateType
    Prep: GateType
    QAlloc: GateType
    QFree: GateType
    TrackedPauliMeta: GateType
    MeasCrosstalkGlobalPayload: GateType
    MeasCrosstalkLocalPayload: GateType
    Custom: GateType

    @property
    def name(self) -> str: ...
    def is_detection(self) -> bool: ...

class Gate:
    """Quantum gate or stored TickCircuit gate batch."""

    def __init__(
        self,
        gate_type: GateType,
        params: Sequence[float] | None = None,
        qubits: Sequence[int] | None = None,
    ) -> None: ...
    @property
    def gate_type(self) -> GateType: ...
    @property
    def qubits(self) -> list[int]: ...
    @property
    def params(self) -> list[float]: ...
    @property
    def angles(self) -> list[float]: ...
    @property
    def meas_ids(self) -> list[int]: ...
    def is_single_qubit(self) -> bool: ...
    def is_two_qubit(self) -> bool: ...
    def is_channel(self) -> bool: ...
    def channel_mixed_pauli_terms(self) -> list[Any]: ...
    @staticmethod
    def h(qubits: Sequence[int]) -> Gate: ...
    @staticmethod
    def x(qubits: Sequence[int]) -> Gate: ...
    @staticmethod
    def y(qubits: Sequence[int]) -> Gate: ...
    @staticmethod
    def z(qubits: Sequence[int]) -> Gate: ...
    @staticmethod
    def cx(pairs: Sequence[tuple[int, int]]) -> Gate: ...
    @staticmethod
    def cy(pairs: Sequence[tuple[int, int]]) -> Gate: ...
    @staticmethod
    def cz(pairs: Sequence[tuple[int, int]]) -> Gate: ...
    @staticmethod
    def rxyxy2q(theta: Any, phi: Any, pairs: Sequence[tuple[int, int]]) -> Gate: ...
    @staticmethod
    def mx(qubits: Sequence[int]) -> Gate: ...
    @staticmethod
    def mz(qubits: Sequence[int]) -> Gate: ...
    @staticmethod
    def px(qubits: Sequence[int]) -> Gate: ...
    @staticmethod
    def pz(qubits: Sequence[int]) -> Gate: ...

def resolve_result_tags_for_guppy(
    detectors_json: str,
    observables_json: str,
    tag_to_ords: dict[str, list[int | None]],
    static_meas_count: int,
    source_meas_ids: list[int],
    runtime_meas_ids: list[int],
) -> tuple[str, str]:
    """Resolve result tags using Python-computed static measurement provenance.

    Occurrences contain measurement ordinals or None for unsupported values.
    Raises ValueError for measurement-count mismatches, unknown tags, or invalid metadata.
    Returns detector and observable JSON with tags replaced by record offsets.
    """

class DagCircuit:
    """Directed acyclic graph circuit representation."""

    def render(
        self,
        format: str = "svg",
        *,
        color: bool = True,
        angle_unit: str = "radians",
        start: int | None = None,
        stop: int | None = None,
        title: str | None = None,
        show_measurement_ids: bool = False,
    ) -> str:
        """Render as ascii, unicode, svg, tikz, or dot; angles use radians or turns."""
        ...

    def inspect(
        self,
        *,
        color: bool = True,
        angle_unit: str = "radians",
        start: int | None = None,
        stop: int | None = None,
        show_measurement_ids: bool = False,
        include_html: bool = False,
    ) -> dict[str, Any]:
        """Owned SVG and stored-batch records; include_html adds standalone HTML."""
        ...

    def to_ascii(self) -> str: ...
    def to_unicode(self) -> str: ...
    def to_svg(self) -> str: ...
    def to_tikz(self) -> str: ...
    def to_dot(self) -> str: ...
    def _repr_svg_(self) -> str: ...
    def __init__(self) -> None: ...
    def gate_count(self) -> int: ...
    def gate(self, node: int) -> Gate | None: ...
    def nodes(self) -> list[int]: ...
    def to_tick_circuit(self) -> TickCircuit: ...
    def sx(self, qubits: Sequence[int]) -> DagCircuit: ...
    def sxdg(self, qubits: Sequence[int]) -> DagCircuit: ...
    def t(self, qubits: Sequence[int]) -> DagCircuit: ...
    def tdg(self, qubits: Sequence[int]) -> DagCircuit: ...
    def detector(self, measurements: Any, label: str | None = None) -> int:
        """Return the zero-based definition id: the number of preceding detector annotations."""
        ...

    def observable(self, measurements: Any, label: str | None = None) -> int:
        """Return the zero-based definition id: the number of preceding observable annotations."""
        ...

    def measured_pauli(self, meas_id: int) -> tuple[str, int]:
        """Return (basis, qubit) for a measurement id; raise ValueError if unresolved."""
        ...

    def measured_paulis(self, meas_ids: Sequence[int]) -> list[tuple[str, int]]:
        """Resolve IDs in order with one scan; raise ValueError for an unresolved ID."""
        ...

    def annotations(self) -> list[dict[str, Any]]:
        """Return stored data only: tracked entries have pauli; readouts have measurement_ids."""
        ...

class Tick:
    """A single time slice of a tick-based quantum circuit."""

    def __len__(self) -> int: ...
    def gate_count(self) -> int:
        """Number of individual gate applications in this tick."""
        ...

    def gate_batch_count(self) -> int:
        """Number of stored compatible gate batches in this tick."""
        ...

    def is_empty(self) -> bool: ...
    def gate_batches(self) -> list[Gate]: ...
    def get_gate_attr(self, gate_idx: int, key: str) -> Any | None: ...
    def set_gate_attr(self, gate_idx: int, key: str, value: Any) -> None: ...
    def set_gate_attrs(self, gate_idx: int, attrs: Mapping[str, Any]) -> None: ...
    def get_attr(self, key: str) -> Any | None: ...
    def meta(self, key: str, value: Any) -> None: ...
    def metas(self, attrs: Mapping[str, Any]) -> None: ...
    def active_qubits(self) -> list[int]: ...
    def uses_qubit(self, qubit: int) -> bool: ...
    def find_conflicts(self, qubits: Sequence[int]) -> list[Any]: ...
    def add_gate(self, gate: Gate) -> int: ...
    def try_add_gate(self, gate: Gate) -> int: ...
    def discard(self, qubits: Sequence[int]) -> int: ...
    def remove_gate(self, idx: int) -> Gate | None: ...

class TickHandle:
    """Handle for adding gates to a tick."""

    def x_error(self, probability: float, qubit: int) -> TickHandle: ...
    def depolarize1(self, probability: float, qubit: int) -> TickHandle: ...
    def depolarize2(self, probability: float, pair: tuple[int, int]) -> TickHandle: ...
    def index(self) -> int: ...
    def gate_on_qubit(self, qubit: int) -> int | None: ...
    def get_gate(self, index: int) -> Gate | None: ...
    def get_gate_attr(self, index: int, key: str) -> Any: ...
    def gate_batches(self) -> list[Gate]: ...
    def meta(self, key: str, value: Any) -> TickHandle: ...
    def metas(self, attrs: Mapping[str, Any]) -> TickHandle: ...
    def h(self, qubits: Sequence[int]) -> TickHandle: ...
    def x(self, qubits: Sequence[int]) -> TickHandle: ...
    def y(self, qubits: Sequence[int]) -> TickHandle: ...
    def z(self, qubits: Sequence[int]) -> TickHandle: ...
    def i(self, qubits: Sequence[int]) -> TickHandle: ...
    def sx(self, qubits: Sequence[int]) -> TickHandle: ...
    def sxdg(self, qubits: Sequence[int]) -> TickHandle: ...
    def sy(self, qubits: Sequence[int]) -> TickHandle: ...
    def sydg(self, qubits: Sequence[int]) -> TickHandle: ...
    def sz(self, qubits: Sequence[int]) -> TickHandle: ...
    def szdg(self, qubits: Sequence[int]) -> TickHandle: ...
    def t(self, qubits: Sequence[int]) -> TickHandle: ...
    def tdg(self, qubits: Sequence[int]) -> TickHandle: ...
    def rx(self, theta: Any, qubits: Sequence[int]) -> TickHandle: ...
    def ry(self, theta: Any, qubits: Sequence[int]) -> TickHandle: ...
    def rz(self, theta: Any, qubits: Sequence[int]) -> TickHandle: ...
    def rxy1q(self, theta: Any, phi: Any, qubits: Sequence[int]) -> TickHandle: ...
    def u(self, theta: Any, phi: Any, lam: Any, qubits: Sequence[int]) -> TickHandle: ...
    def cx(self, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def cy(self, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def cz(self, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def szz(self, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def szzdg(self, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def f(self, qubits: Sequence[int]) -> TickHandle: ...
    def fdg(self, qubits: Sequence[int]) -> TickHandle: ...
    def sxx(self, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def sxxdg(self, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def syy(self, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def syydg(self, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def swap(self, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def ch(self, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def crz(self, theta: float, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def ccx(self, triples: Sequence[tuple[int, int, int]]) -> TickHandle: ...
    def rxx(self, theta: Any, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def ryy(self, theta: Any, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def rzz(self, theta: Any, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def rxyxy2q(self, theta: Any, phi: Any, pairs: Sequence[tuple[int, int]]) -> TickHandle: ...
    def add_gate(
        self,
        name: str,
        qubits: Sequence[int],
        angles: Sequence[float] | None = None,
    ) -> TickHandle: ...
    def custom(self, qubits: Sequence[int]) -> TickHandle: ...
    def custom_gate(
        self,
        name: str,
        qubits: Sequence[int],
        angles: Sequence[float] | None = None,
    ) -> TickHandle: ...
    def px(self, qubits: Sequence[int]) -> TickPrepHandle: ...
    def pz(self, qubits: Sequence[int]) -> TickPrepHandle: ...
    def mx(self, qubits: Sequence[int]) -> list[tuple[int, int, int]]: ...
    def mz(self, qubits: Sequence[int]) -> list[tuple[int, int, int]]: ...
    def mz_with_ids(
        self,
        qubits: Sequence[int],
        meas_ids: Sequence[int],
    ) -> list[tuple[int, int, int]]: ...
    def detect_leaked_with_ids(
        self,
        qubits: Sequence[int],
        meas_ids: Sequence[int],
    ) -> TickHandle: ...
    def detect_lost_with_ids(
        self,
        qubits: Sequence[int],
        meas_ids: Sequence[int],
    ) -> TickHandle: ...
    def detect_leaked_lost_with_ids(
        self,
        qubits: Sequence[int],
        meas_ids: Sequence[int],
    ) -> TickHandle: ...
    def measure_leaked_with_ids(
        self,
        qubits: Sequence[int],
        meas_ids: Sequence[int],
    ) -> TickHandle: ...
    def measure_lost_with_ids(
        self,
        qubits: Sequence[int],
        meas_ids: Sequence[int],
    ) -> TickHandle: ...
    def measure_leaked_lost_with_ids(
        self,
        qubits: Sequence[int],
        meas_ids: Sequence[int],
    ) -> TickHandle: ...
    def mz_free(self, qubits: Sequence[int]) -> list[tuple[int, int, int]]: ...
    def qalloc(self, qubits: Sequence[int]) -> TickHandle: ...
    def qfree(self, qubits: Sequence[int]) -> TickHandle: ...
    def idle(self, duration: Any, qubits: Sequence[int]) -> TickHandle: ...

class TickPrepHandle:
    """Handle returned by preparation gates for attaching metadata."""

    def meta(self, key: str, value: Any) -> None: ...
    def metas(self, attrs: Mapping[str, Any]) -> None: ...

class TickMeasureHandle:
    """Handle returned by measurement gates for attaching metadata."""

    def meta(self, key: str, value: Any) -> None: ...
    def metas(self, attrs: Mapping[str, Any]) -> None: ...

class TickCircuit:
    """Tick-based quantum circuit representation."""

    def render(
        self,
        format: str = "svg",
        *,
        color: bool = True,
        angle_unit: str = "radians",
        start: int | None = None,
        stop: int | None = None,
        title: str | None = None,
        show_measurement_ids: bool = False,
    ) -> str:
        """Render as ascii, unicode, svg, tikz, or dot; angles use radians or turns."""
        ...

    def inspect(
        self,
        *,
        color: bool = True,
        angle_unit: str = "radians",
        start: int | None = None,
        stop: int | None = None,
        show_measurement_ids: bool = False,
        include_html: bool = False,
    ) -> dict[str, Any]:
        """Owned SVG and stored-batch records; include_html adds standalone HTML."""
        ...

    def to_ascii(self) -> str: ...
    def to_unicode(self) -> str: ...
    def to_svg(self) -> str: ...
    def to_tikz(self) -> str: ...
    def to_dot(self) -> str: ...
    def _repr_svg_(self) -> str: ...
    def __init__(self) -> None: ...
    @staticmethod
    def gate_locations(name: str, qubits: Sequence[int]) -> list[list[int]]: ...
    def tick(self) -> TickHandle:
        """Add a new tick and return a handle for adding gates."""
        ...

    def num_ticks(self) -> int: ...
    def gate_count(self) -> int:
        """Total number of individual gate applications."""
        ...

    def gate_batch_count(self) -> int:
        """Total number of stored compatible gate batches."""
        ...

    def num_measurements(self) -> int: ...
    def measurement_emission(self) -> list[tuple[int, int | None]]:
        """Return qubits and optional ids in measurement emission order."""
        ...

    def circuit_definitions(self) -> dict[str, Any]:
        """Return measurement-readout definitions resolved to absolute emission positions.

        Detector dictionaries always include the effective ``fault_sector`` (an opaque
        non-empty string, or ``None`` when unknown). With ``measurement_classes``, labels
        are derived from parity-reduced support and explicit labels must agree; the
        result also includes the validated classes in emission order. Without classes,
        explicit labels pass through unchanged.
        Observable dictionaries include ``reference`` (integer 0 or 1) when
        metadata supplies a noiseless value, or ``None`` when absent.
        """
        ...

    def next_tick_index(self) -> int: ...
    def get_tick(self, idx: int) -> Tick | None: ...
    def tick_at(self, idx: int) -> TickHandle: ...
    def insert_tick(self, idx: int) -> TickHandle: ...
    def gate_batches(self) -> list[tuple[int, Gate]]: ...
    def all_qubits(self) -> list[int]: ...
    def gate_counts_by_type(self) -> dict[str, int]: ...
    def set_meta(self, key: str, value: Any) -> None: ...
    def metas(self, attrs: Mapping[str, Any]) -> None: ...
    def get_meta(self, key: str) -> Any | None: ...
    def add_detector(
        self,
        records: Sequence[int],
        coords: Sequence[float] | None = None,
        label: str | None = None,
        detector_id: int | None = None,
        fault_sector: str | None = None,
    ) -> int: ...
    def add_observable(
        self,
        records: Sequence[int],
        observable_id: int | None = None,
        label: str | None = None,
        reference: int | None = None,
    ) -> int: ...
    def measured_pauli(self, meas_id: int) -> tuple[str, int]:
        """Return (basis, qubit) for a measurement id; raise ValueError if unresolved."""
        ...

    def measured_paulis(self, meas_ids: Sequence[int]) -> list[tuple[str, int]]:
        """Resolve IDs in order with one scan; raise ValueError for an unresolved ID. Removed IDs report "does not name a measurement"."""
        ...

    def annotations(self) -> list[dict[str, Any]]:
        """Return stored data only: tracked entries have pauli; readouts have measurement_ids."""
        ...

    def detector(self, measurements: Any, label: str | None = None) -> int:
        """Return the zero-based definition id: the number of preceding detector annotations."""
        ...

    def observable(self, measurements: Any, label: str | None = None) -> int:
        """Return the zero-based definition id: the number of preceding observable annotations."""
        ...

    def tracked_pauli(self, pauli: PauliString, label: str | None = None) -> int:
        """Return the zero-based tracked-Pauli id: the number of preceding tracked-Pauli annotations."""
        ...

    def clear(self) -> None: ...
    def reset(self) -> None: ...
    def reserve_ticks(self, n: int) -> None: ...
    def discard(self, qubits: Sequence[int], tick_idx: int) -> int | None: ...
    def set_tick_meta(self, tick_idx: int, key: str, value: Any) -> None: ...
    def get_tick_meta(self, tick_idx: int, key: str) -> Any | None: ...
    def set_gate_meta(self, tick_idx: int, gate_idx: int, key: str, value: Any) -> None: ...
    def get_gate_meta(self, tick_idx: int, gate_idx: int, key: str) -> Any | None: ...
    def lower_clifford_rotations(self, *, preserve_gate_arity: bool = False) -> None: ...
    def strip_identities(self) -> None: ...
    def strip_idles(self) -> None: ...
    def cancel_inverses(self) -> None: ...
    def merge_adjacent_rotations(self) -> None: ...
    def peephole_optimize(self) -> None: ...
    def absorb_basis_gates(self) -> None: ...
    def simplify_single_qubit_clifford_chains(self) -> None: ...
    def assign_missing_meas_ids(self) -> None: ...
    def insert_idle_after_two_qubit_gates(self, duration: float = 1.0) -> None: ...
    def fill_idle_gates(self) -> None: ...
    def with_noise(
        self,
        p1: float = 0.0,
        p2: float = 0.0,
        p_meas: float = 0.0,
        p_prep: float = 0.0,
    ) -> TickCircuit: ...
    def compact_ticks(self) -> None: ...
    def import_gate_signatures(self, sigs: Mapping[str, tuple[int, int]]) -> None: ...
    def gate_signatures(self) -> dict[str, tuple[int, int]]: ...
    def import_registry(self, registry: Any) -> None: ...
    def to_dag_circuit(self) -> DagCircuit: ...

# =============================================================================
# Namespace Modules
# =============================================================================
class quantum:
    """Quantum simulation namespace."""

    state_vector: Callable[..., StateVectorEngineBuilder]
    sparse_stab: Callable[..., SparseStabEngineBuilder]
    stabilizer: Callable[..., StabilizerEngineBuilder]
    stab_vec: Callable[..., StabVecEngineBuilder]
    density_matrix: Callable[..., DensityMatrixEngineBuilder]
    coin_toss: Callable[..., CoinTossEngineBuilder]
    StateVectorEngineBuilder: type[StateVectorEngineBuilder]
    SparseStabEngineBuilder: type[SparseStabEngineBuilder]
    StabilizerEngineBuilder: type[StabilizerEngineBuilder]
    StabVecEngineBuilder: type[StabVecEngineBuilder]
    DensityMatrixEngineBuilder: type[DensityMatrixEngineBuilder]
    CoinTossEngineBuilder: type[CoinTossEngineBuilder]

class quantum_info:
    """Quantum-information channel and measure namespace."""

    PauliChannel: type[PauliChannel]
    Ptm: type[Ptm]
    KrausOps: type[KrausOps]
    ChoiMatrix: type[ChoiMatrix]
    SuperOp: type[SuperOp]
    ChiMatrix: type[ChiMatrix]
    Stinespring: type[Stinespring]
    state_fidelity: Callable[[Sequence[complex], Sequence[complex]], float]
    state_fidelity_with_density_matrix: Callable[[ComplexMatrix, Sequence[complex]], float]
    purity: Callable[[ComplexMatrix], float]
    entropy: Callable[[ComplexMatrix], float]
    shannon_entropy: Callable[[Sequence[float], float], float]
    negativity: Callable[[ComplexMatrix, Sequence[int], int], float]
    logarithmic_negativity: Callable[[ComplexMatrix, Sequence[int], int], float]
    schmidt_decomposition: Callable[
        [Sequence[complex], Sequence[int], Sequence[int]],
        list[tuple[float, list[complex], list[complex]]],
    ]
    partial_trace_subsystems: Callable[
        [ComplexMatrix, Sequence[int], Sequence[int]],
        list[list[complex]],
    ]
    partial_trace_qubits: Callable[
        [ComplexMatrix, int, Sequence[int]],
        list[list[complex]],
    ]
    hellinger_distance: Callable[[Sequence[float], Sequence[float]], float]
    hellinger_fidelity: Callable[[Sequence[float], Sequence[float]], float]
    process_fidelity: Callable[[Ptm, Ptm], float]
    average_gate_fidelity: Callable[[Ptm, Ptm], float]
    gate_error: Callable[[Ptm, Ptm], float]
    pauli_channel_diamond_norm: Callable[[PauliChannel, PauliChannel], float]
    pauli_channel_diamond_distance: Callable[[PauliChannel, PauliChannel], float]
    random_density_matrix: Callable[[int, int], list[list[complex]]]
    random_quantum_channel: Callable[[int, int, int], KrausOps]

class noise:
    """Noise model namespace."""

    general_noise: Callable[..., GeneralNoiseModelBuilder]
    depolarizing_noise: Callable[..., DepolarizingNoiseModelBuilder]
    biased_depolarizing_noise: Callable[..., BiasedDepolarizingNoiseModelBuilder]
    GeneralNoiseModelBuilder: type[GeneralNoiseModelBuilder]
    DepolarizingNoiseModelBuilder: type[DepolarizingNoiseModelBuilder]
    BiasedDepolarizingNoiseModelBuilder: type[BiasedDepolarizingNoiseModelBuilder]

# =============================================================================
# Factory Functions
# =============================================================================
def sim(**kwargs: object) -> object:
    """Create a simulation engine with the specified configuration."""
    ...

def qasm_engine(**kwargs: object) -> QasmEngineBuilder:
    """Create a QASM engine builder."""
    ...

def qis_engine(**kwargs: object) -> QisEngineBuilder:
    """Create a QIS engine builder."""
    ...

def selene_engine(**kwargs: object) -> QisEngineBuilder:
    """Create a QIS engine builder configured with the Selene runtime."""
    ...

def phir_json_engine(**kwargs: object) -> PhirJsonEngineBuilder:
    """Create a PHIR JSON engine builder."""
    ...

def state_vector(**kwargs: object) -> StateVectorEngineBuilder:
    """Create a state vector engine builder."""
    ...

def sparse_stab(**kwargs: object) -> SparseStabEngineBuilder:
    """Create a sparse stabilizer engine builder."""
    ...

def stabilizer(**kwargs: object) -> StabilizerEngineBuilder:
    """Create a stabilizer engine builder."""
    ...

def stab_vec(**kwargs: object) -> StabVecEngineBuilder:
    """Create a StabVec (Clifford+RZ) engine builder."""
    ...

def density_matrix(**kwargs: object) -> DensityMatrixEngineBuilder:
    """Create a density matrix engine builder."""
    ...

def coin_toss(**kwargs: object) -> CoinTossEngineBuilder:
    """Create a coin toss engine builder."""
    ...

def general_noise(**kwargs: object) -> GeneralNoiseModelBuilder:
    """Create a general noise model builder."""
    ...

def depolarizing_noise(p: float) -> DepolarizingNoiseModelBuilder:
    """Create a depolarizing noise model builder."""
    ...

def biased_depolarizing_noise(px: float, py: float, pz: float) -> BiasedDepolarizingNoiseModelBuilder:
    """Create a biased depolarizing noise model builder."""
    ...

def qis_helios_interface(**kwargs: object) -> QisInterfaceBuilder:
    """Create a QIS Helios interface builder."""
    ...

def qis_selene_helios_interface(**kwargs: object) -> QisInterfaceBuilder:
    """Create a QIS Selene-Helios interface builder."""
    ...

# =============================================================================
# WASM
# =============================================================================
class WasmError(Exception): ...

class WasmForeignObject:
    """WebAssembly foreign object for hybrid quantum/classical computation.

    Provides WebAssembly execution capabilities using the Rust Wasmtime runtime.
    WASM modules can be loaded from files (.wasm or .wat) or directly from bytes.

    For clearer code, prefer using the explicit classmethods:
    - `WasmForeignObject.from_file()` - Load from a file path
    - `WasmForeignObject.from_bytes()` - Load from binary bytes in memory

    Example:
        >>> wasm = WasmForeignObject.from_file("math.wasm")
        >>> wasm.init()
        >>> result = wasm.exec("add", [5, 3])
        >>> print(result)  # 8
    """

    def __init__(
        self,
        file: str | os.PathLike[str] | bytes,
        timeout: float | None = None,
        memory_size: int | None = None,
    ) -> None:
        """Create a WebAssembly foreign object.

        Args:
            file: Path to WASM file (str or pathlib.Path) or WASM bytes (bytes)
            timeout: Optional timeout in seconds (default: 1.0 second)
            memory_size: Optional maximum memory size in bytes per linear memory
                        (default: None = unlimited)

        Raises:
            FileNotFoundError: If file path doesn't exist
            RuntimeError: If WASM compilation fails
        """
        ...

    @staticmethod
    def from_file(
        path: str | os.PathLike[str],
        timeout: float | None = None,
        memory_size: int | None = None,
    ) -> WasmForeignObject:
        """Create a WebAssembly foreign object from a file.

        Loads a WebAssembly module from a .wasm (binary) or .wat (text) file.

        Args:
            path: Path to the WASM file (str or pathlib.Path)
            timeout: Optional timeout in seconds for function execution (default: 1.0)
            memory_size: Optional maximum memory size in bytes per linear memory
                        (default: None = unlimited)

        Returns:
            New WebAssembly foreign object instance

        Raises:
            FileNotFoundError: If the file doesn't exist
            RuntimeError: If WASM compilation fails

        Example:
            >>> wasm = WasmForeignObject.from_file("math.wasm")
            >>> wasm = WasmForeignObject.from_file("math.wasm", timeout=5.0)
        """
        ...

    @staticmethod
    def from_bytes(
        data: bytes,
        timeout: float | None = None,
        memory_size: int | None = None,
    ) -> WasmForeignObject:
        """Create a WebAssembly foreign object from bytes.

        Loads a WebAssembly module directly from binary bytes in memory.
        Useful for downloaded, embedded, or programmatically generated WASM.

        Args:
            data: WASM binary as bytes
            timeout: Optional timeout in seconds for function execution (default: 1.0)
            memory_size: Optional maximum memory size in bytes per linear memory
                        (default: None = unlimited)

        Returns:
            New WebAssembly foreign object instance

        Raises:
            RuntimeError: If WASM compilation fails

        Example:
            >>> with open("math.wasm", "rb") as f:
            ...     wasm_bytes = f.read()
            >>> wasm = WasmForeignObject.from_bytes(wasm_bytes)
        """
        ...

    def init(self) -> None:
        """Initialize the WASM module.

        Must be called before using the object. Creates a new instance
        and calls the 'init' function in the WASM module.

        Raises:
            RuntimeError: If init function is missing or execution fails
        """
        ...

    def shot_reinit(self) -> None:
        """Reset variables before each shot.

        Calls the 'shot_reinit' function in the WASM module if it exists.
        This is a no-op if the function doesn't exist.

        Raises:
            RuntimeError: If shot_reinit function exists but execution fails
        """
        ...

    def new_instance(self) -> None:
        """Create a new WASM instance.

        Resets the object's internal state by creating a fresh instance.

        Raises:
            RuntimeError: If instance creation fails
        """
        ...

    def get_funcs(self) -> list[str]:
        """Get list of exported function names.

        Returns:
            List of function names exported by the WASM module
        """
        ...

    def exec(self, func_name: str, args: list[int]) -> int | tuple[int, ...]:
        """Execute a WASM function.

        Args:
            func_name: Name of the function to execute
            args: List of integer arguments (i64)

        Returns:
            Single integer for functions with one return value,
            or tuple for multiple return values

        Raises:
            RuntimeError: If function not found or execution fails
        """
        ...

    @property
    def wasm_bytes(self) -> bytes:
        """Get the WebAssembly binary bytes."""
        ...

    def teardown(self) -> None:
        """Cleanup resources.

        Stops the epoch increment thread. Called automatically when
        the object is dropped, but can be called explicitly.
        """
        ...

    def to_dict(self) -> dict[str, object]:
        """Serialize to dictionary for pickling.

        Returns:
            Dictionary containing 'fobj_class', 'wasm_bytes', 'timeout', and 'memory_size'
        """
        ...

    @staticmethod
    def from_dict(wasmtime_dict: dict[str, object]) -> WasmForeignObject:
        """Deserialize from dictionary (for pickling).

        Args:
            wasmtime_dict: Dictionary containing 'fobj_class', 'wasm_bytes',
                          and optionally 'timeout' and 'memory_size'

        Returns:
            New instance created from the dictionary
        """
        ...

    def __getstate__(self) -> dict[str, object]:
        """Support for pickle serialization."""
        ...

    def __setstate__(self, state: dict[str, object]) -> None:
        """Support for pickle deserialization."""
        ...

# =============================================================================
# Quantum Error Correction Types
# =============================================================================

class ObservableFlips:
    """Which logical observables flipped, with an explicit observable count.

    Returned by both decoder results and sampled ground truth, so a
    prediction can be compared to the truth directly. ``flips[i]`` is
    bounds-checked against the observable count.
    """

    @property
    def mask(self) -> int: ...
    def indices(self) -> list[int]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> bool: ...
    def __iter__(self) -> Iterator[bool]: ...
    def __eq__(self, other: object) -> bool: ...
    def __repr__(self) -> str: ...
    @staticmethod
    def from_mask(mask: SupportsIndex, num_observables: int) -> ObservableFlips: ...
    @staticmethod
    def from_bits(bits: Iterable[SupportsIndex]) -> ObservableFlips: ...

class qec:
    """Fault-tolerance and detector-error-model submodule."""

    DEM_SLICE_ROUND_ATTRIBUTE: str
    PAULI_I: int
    PAULI_X: int
    PAULI_Y: int
    PAULI_Z: int

    @staticmethod
    def transform_two_patch_pauli(pauli: int, gate: str) -> int: ...

    class FaultLocation:
        @property
        def node(self) -> int: ...
        @property
        def qubits(self) -> list[int]: ...
        @property
        def before(self) -> bool: ...
        @property
        def gate_type(self) -> str: ...
        @property
        def noiseless(self) -> bool: ...

    class DagFaultInfluenceMap:
        @property
        def num_locations(self) -> int: ...
        @property
        def num_detectors(self) -> int: ...
        @property
        def num_dem_outputs(self) -> int: ...
        @property
        def num_observables(self) -> int: ...
        @property
        def num_tracked_paulis(self) -> int: ...
        def get_locations(self) -> list[qec.FaultLocation]:
            """Raises ValueError if a gate has a non-boolean ``noiseless`` attribute."""

        def get_location(self, loc_idx: int) -> qec.FaultLocation | None:
            """Raises ValueError if a gate has a non-boolean ``noiseless`` attribute."""

        def classify_fault(self, loc_idx: int, pauli: int) -> tuple[bool, bool]: ...
        def get_detector_indices(self, loc_idx: int, pauli: int) -> list[int]: ...
        def get_dem_output_indices(self, loc_idx: int, pauli: int) -> list[int]: ...
        def get_internal_dem_output_indices(self, loc_idx: int, pauli: int) -> list[int]: ...
        def get_tracked_pauli_indices(self, loc_idx: int, pauli: int) -> list[int]: ...
        def get_observable_indices(self, loc_idx: int, pauli: int) -> list[int]: ...
        def has_detector_flips(self, loc_idx: int, pauli: int) -> bool: ...
        def has_dem_output_flips(self, loc_idx: int, pauli: int) -> bool: ...
        def has_observable_flips(self, loc_idx: int, pauli: int) -> bool: ...
        def has_tracked_pauli_flips(self, loc_idx: int, pauli: int) -> bool: ...
        def merge_dem_outputs_from(self, other: qec.DagFaultInfluenceMap) -> None: ...
        def memory_stats(self) -> dict[str, Any]: ...
        def export_csr(self) -> dict[str, Any]:
            """Raises ValueError if a gate has a non-boolean ``noiseless`` attribute."""

        def measurements(self) -> list[tuple[int, int, int]]: ...
        def __len__(self) -> int: ...

    class DagFaultAnalyzer:
        def __init__(self, dag: DagCircuit) -> None: ...
        def build_influence_map(self) -> qec.DagFaultInfluenceMap:
            """Build the complete fault influence map.

            Raises:
                ValueError: The circuit contains a gate Pauli propagation cannot represent.
            """

        @property
        def max_node(self) -> int: ...
        @property
        def max_qubit(self) -> int: ...

    class InfluenceBuilder:
        def __init__(self, dag: DagCircuit) -> None: ...
        def with_tracked_x(self, qubits: Sequence[int]) -> qec.InfluenceBuilder: ...
        def with_tracked_z(self, qubits: Sequence[int]) -> qec.InfluenceBuilder: ...
        def with_tracked_pauli(self, entries: Sequence[tuple[int, str]]) -> qec.InfluenceBuilder: ...
        def with_circuit_annotations(self) -> qec.InfluenceBuilder: ...
        def build(self) -> qec.DagFaultInfluenceMap: ...

    class PauliFrameLookup:
        @staticmethod
        def from_circuit(
            dag: DagCircuit,
            detectors: Sequence[Sequence[int]],
            observables: Sequence[Sequence[int]],
        ) -> qec.PauliFrameLookup: ...
        @property
        def num_pauli_sites(self) -> int: ...
        @property
        def num_tracked_paulis(self) -> int: ...
        @property
        def num_detectors(self) -> int: ...
        @property
        def num_observables(self) -> int: ...
        def row(self, tracked_idx: int) -> tuple[list[int], list[int]]: ...
        def mask_firings(self, pauli_masks: Any) -> list[list[bool]]: ...
        def compute_mask_xor(self, pauli_masks: Any) -> tuple[list[list[bool]], list[list[bool]]]: ...

    class CachedDemSlice:
        @property
        def name(self) -> str: ...
        @property
        def temporal_horizon(self) -> tuple[int, int]: ...
        @property
        def num_contributions(self) -> int: ...
        @property
        def dem_outputs(self) -> list[int]: ...
        @property
        def tracked_paulis(self) -> list[int]: ...
        def __repr__(self) -> str: ...

    class DemSliceRoundSchedule:
        @staticmethod
        def from_cached_slices(
            output_model: qec.DetectorErrorModel,
            cached_slices: Sequence[tuple[qec.CachedDemSlice, int]],
            expected_dem_outputs: Sequence[int],
            expected_tracked_paulis: Sequence[int],
            coordinate_offset: tuple[float, float] | None = ...,
            detector_coordinate_offsets: Mapping[int, tuple[float, float]] | None = ...,
            dem_output_routings: Mapping[int, Mapping[int, Sequence[int]]] | None = ...,
            tracked_pauli_routings: Mapping[int, Mapping[int, Sequence[int]]] | None = ...,
            detector_order_routings: Mapping[int, Mapping[int, int]] | None = ...,
        ) -> qec.DemSliceRoundSchedule: ...
        @property
        def num_instances(self) -> int: ...
        def cached_slice(self, owner_round: int) -> qec.CachedDemSlice: ...
        def rounds(self) -> list[int]: ...
        def required_buffer_rounds(self, start_round: int, commit_rounds: int) -> int: ...
        def compose(
            self,
            start_round: int,
            commit_rounds: int,
            buffer_rounds: int | None = ...,
            forward_boundary: str = ...,
        ) -> qec.DetectorErrorModel: ...
        def __repr__(self) -> str: ...

    class DetectorErrorModel:
        @staticmethod
        def from_independent_mechanisms(
            mechanisms: Sequence[tuple[float, Sequence[int], Sequence[int]]],
            *,
            num_detectors: int,
            num_observables: int,
            detector_coordinates: Sequence[Sequence[float] | None] | None = None,
        ) -> qec.DetectorErrorModel: ...
        def independent_mechanisms(self) -> list[tuple[float, list[int], list[int]]]: ...
        @staticmethod
        def from_circuit(
            circuit: DagCircuit | TickCircuit,
            p1: float | None = None,
            p2: float | None = None,
            p_meas: float | None = None,
            p_prep: float | None = None,
            **noise_options: Any,
        ) -> qec.DetectorErrorModel: ...
        @staticmethod
        def from_pecos_metadata_json(json: str) -> qec.DetectorErrorModel: ...
        def build_decoder(self, decoder: decoders.DecoderSpec | str) -> qec.StructuredDemDecoder: ...
        @property
        def num_detectors(self) -> int: ...
        @property
        def num_dem_outputs(self) -> int: ...
        @property
        def num_observables(self) -> int: ...
        @property
        def num_tracked_paulis(self) -> int: ...
        @property
        def num_contributions(self) -> int: ...
        def detector_coordinates(self) -> list[tuple[int, list[float] | None]]: ...
        def detector_fault_sectors(self) -> list[tuple[int, str | None]]: ...
        def round_schedule(
            self,
            influence_map: qec.DagFaultInfluenceMap,
            circuit: DagCircuit,
        ) -> qec.DemSliceRoundSchedule: ...
        def required_buffer_rounds(
            self,
            influence_map: qec.DagFaultInfluenceMap,
            circuit: DagCircuit,
            start_round: int,
            commit_rounds: int,
        ) -> int: ...
        def composed_round_window(
            self,
            influence_map: qec.DagFaultInfluenceMap,
            circuit: DagCircuit,
            start_round: int,
            commit_rounds: int,
            buffer_rounds: int | None = ...,
            forward_boundary: str = ...,
        ) -> qec.DetectorErrorModel: ...
        def to_string(self) -> str: ...
        def to_string_decomposed(self) -> str: ...
        def to_string_decomposed_maximally(self) -> str: ...
        def to_string_decomposed_with_two_detector_direct_policy(self, policy: str) -> str: ...
        def to_string_source_decomposed(self) -> str: ...
        def to_string_source_graphlike_decomposed(self) -> str: ...
        def to_string_terminal_graphlike_decomposed(self) -> str: ...
        def to_string_graphlike_search_decomposed(self) -> str: ...
        def all_contribution_effects(self) -> str: ...
        def contribution_effect_summaries(self) -> list[Any]: ...
        def contribution_render_records(self) -> list[Any]: ...
        def contribution_render_records_with_two_detector_direct_policy(self, policy: str) -> list[Any]: ...
        def contribution_render_summaries(self) -> list[Any]: ...
        def contribution_render_summaries_with_two_detector_direct_policy(self, policy: str) -> list[Any]: ...
        def contribution_source_graphlike_render_records(self) -> list[Any]: ...
        def contributions_for_effect(self, detectors: Sequence[int], dem_outputs: Sequence[int]) -> list[Any]: ...
        def contributions_for_mechanism(self, detectors: Sequence[int]) -> str: ...
        def to_sampler(self) -> qec.DemSampler: ...

    class StructuredDemDecoder:
        """Decoder built from standard DEM text plus the object's fault_sector labels."""

        @property
        def dem(self) -> str: ...
        @property
        def num_detectors(self) -> int | None: ...
        @property
        def projection(self) -> qec.ProjectionReport | None:
            """Shared report, or None if unneeded or projected within members without a shared policy."""

        def decode_syndrome(self, syndrome: list[int]) -> decoders.ObservableFlips: ...

    class DemBuilder:
        def __init__(self, influence_map: qec.DagFaultInfluenceMap) -> None: ...
        def with_noise(
            self,
            p1: float,
            p2: float,
            p_meas: float,
            p_prep: float,
            **noise_options: Any,
        ) -> qec.DemBuilder: ...
        def with_circuit_metadata(self, circuit: TickCircuit) -> qec.DemBuilder:
            """Copy detectors, observables, measurement_classes and num_measurements.

            Absent attributes preserve earlier settings, as do blank detectors,
            observables and num_measurements strings. A blank measurement_classes
            string is kept, and build() rejects it as malformed, as it does malformed
            class JSON. Only attributes are copied, after checking them against the
            circuit. ValueError is raised for non-string attributes, a circuit that does
            not convert to a DAG, a count that is invalid or differs from the circuit's,
            an influence map whose measurement records differ from those of
            circuit.to_dag_circuit(), malformed detectors or observables, repeated ids,
            unresolved references, attributes that disagree with annotations on ids,
            measurements or labels, and annotations whose matching attribute defines
            nothing. The map check compares only each measurement's node, qubit, basis
            and id, so a map from another circuit with the same records passes whatever
            its other gates, as do annotated outputs merged into the map from elsewhere.
            Build the map from this circuit. Use
            DetectorErrorModel.from_circuit for circuits defined by annotation alone. A
            map that already carries annotated observables, from a circuit with no
            observables attribute, needs the separate setters. Those setters do not check
            agreement with observables the map carries, so omit those observables.
            Tracked Pauli annotations are not copied; they reach the DEM only through the
            influence map.
            """

        def with_detectors_json(self, json: str) -> qec.DemBuilder: ...
        def with_measurement_classes_json(self, json: str) -> qec.DemBuilder: ...
        def with_observables_json(self, json: str) -> qec.DemBuilder: ...
        def with_num_measurements(self, num: int) -> qec.DemBuilder: ...
        def with_exact_branch_replay_circuit(self, circuit: DagCircuit) -> qec.DemBuilder: ...
        def build(self) -> qec.DetectorErrorModel: ...
        def build_with_source_tracking(self) -> qec.DetectorErrorModel: ...

    ObservableFlips = ObservableFlips

    class SampleBatch:
        def __init__(
            self,
            detection_events: Sequence[Sequence[int | bool]],
            observable_masks: Sequence[int],
            *,
            num_observables: int | None = ...,
        ) -> None: ...
        @property
        def num_shots(self) -> int: ...
        @property
        def num_observables(self) -> int: ...
        @property
        def seed(self) -> int | None: ...
        @property
        def dem(self) -> str | None: ...
        @property
        def dem_fault_sectors(self) -> list[str | None] | None: ...
        @property
        def metadata_json(self) -> str | None: ...
        @property
        def generator(self) -> str | None: ...
        @property
        def format_version(self) -> int | None: ...
        def get_syndrome(self, i: int) -> list[int]: ...
        def get_observable_flips(self, i: int) -> ObservableFlips: ...
        def detector_events(self) -> list[list[bool]]: ...
        def observable_flips(self) -> list[list[bool]]: ...
        def save(
            self,
            path: str | os.PathLike[str],
            *,
            dem: str | qec.DetectorErrorModel,
            metadata_json: str | None = ...,
            clear_metadata: bool = ...,
            allow_dem_mismatch: bool = ...,
        ) -> None:
            """Write v2 (older PECOS rejects it); readers accept v1 and v2.

            Objects supply labels; equal embedded text preserves stored labels;
            other text writes all-null labels. Identity compares only text.
            Saving does not attach a model or mutate the source batch.
            """
            ...

        @staticmethod
        def load(path: str | os.PathLike[str]) -> qec.SampleBatch:
            """Read v1 (unlabelled) or v2; format_version reports the disk version.

            Every save writes v2, which older PECOS installations reject.
            """
            ...

        def decode(
            self,
            dem: str | qec.DetectorErrorModel | None = ...,
            decoder: decoders.DecoderSpec | str = ...,
            *,
            workers: int | None = ...,
            predictions: bool = ...,
            timing: bool = ...,
            allow_dem_mismatch: bool = ...,
        ) -> qec.DecodeResult:
            """Decode all shots with planned native, sequential, or parallel execution.

            ``decoder`` is a typed decoder spec or legacy string. ``dem=None``
            requires a loaded corpus and uses its text plus stored fault-sector labels.
            Labelled embedded models use object semantics and refuse providers;
            all-null labels use text semantics. Explicit text is unlabelled.
            An object decodes its standard text plus its fault_sector labels. Explicit
            ``workers`` requests that exact count; automatic execution respects
            stateful and wall-clock-limited decoder contracts. Predictions are
            wide Python integers, and timing forces per-shot dispatch.
            """
            ...

        def compare_decoders(
            self,
            dem: str | qec.DetectorErrorModel,
            dut_decoder_type: str,
            reference_decoder_type: str,
            alpha: float = ...,
            *,
            allow_dem_mismatch: bool = ...,
        ) -> qec.DecoderComparisonResult: ...

    class ProjectionReport:
        """Immutable projection diagnostics. Pickling is not supported."""

        __hash__: ClassVar[None]

        @property
        def input_hyperedges(self) -> int: ...
        @property
        def projected(self) -> int: ...
        @property
        def zero_probability_omitted(self) -> list[int]: ...
        @property
        def dropped_indices(self) -> list[int]: ...
        @property
        def cross_sector_components(self) -> int: ...
        @property
        def label_conflicts(self) -> int: ...
        @property
        def unlabelled_detectors(self) -> int: ...
        @property
        def distinct_sectors(self) -> int: ...
        def __eq__(self, other: object) -> bool: ...
        def __repr__(self) -> str: ...

    class DecoderComparisonResult:
        @property
        def dut_projection(self) -> qec.ProjectionReport | None:
            """Shared report, or None if unneeded or projected within members without a shared policy."""

        @property
        def reference_projection(self) -> qec.ProjectionReport | None:
            """Shared report, or None if unneeded or projected within members without a shared policy."""

        @property
        def counts(self) -> list[list[int]]: ...
        @property
        def total_shots(self) -> int: ...
        @property
        def alpha(self) -> float: ...
        @property
        def dut_correct_reference_correct(self) -> int: ...
        @property
        def dut_correct_reference_mismatch(self) -> int: ...
        @property
        def dut_correct_reference_error(self) -> int: ...
        @property
        def dut_mismatch_reference_correct(self) -> int: ...
        @property
        def dut_mismatch_reference_mismatch(self) -> int: ...
        @property
        def dut_mismatch_reference_error(self) -> int: ...
        @property
        def dut_error_reference_correct(self) -> int: ...
        @property
        def dut_error_reference_mismatch(self) -> int: ...
        @property
        def dut_error_reference_error(self) -> int: ...
        @property
        def dut_only_failures(self) -> int: ...
        @property
        def dut_only_failure_proportion(self) -> float: ...
        @property
        def dut_only_failure_interval(self) -> tuple[float, float]: ...
        @property
        def both_failed(self) -> int: ...
        @property
        def both_failed_proportion(self) -> float: ...
        @property
        def both_failed_interval(self) -> tuple[float, float]: ...

    class DecodeStats:
        num_shots: int
        num_errors: int
        logical_error_rate: float
        total_seconds: float
        wall_elapsed: float
        summed_decode_elapsed: float
        num_timing_samples: int
        per_shot_mean: float
        per_shot_median: float
        per_shot_p99: float
        per_shot_min: float
        per_shot_max: float
        quantiles: list[float]

    class DecodeResult:
        @property
        def projection(self) -> qec.ProjectionReport | None:
            """Shared report, or None if unneeded or projected within members without a shared policy."""
        num_shots: int
        num_errors: int
        logical_error_rate: float
        execution_path: str
        workers_used: int
        reproducibility_warnings: list[str]
        sampling_seed_used: int | None
        predictions: list[int] | None
        stats: qec.DecodeStats | None
        def interval(self, alpha: float = ...) -> tuple[float, float]: ...

    class DemSampler:
        @staticmethod
        def from_circuit(
            circuit: DagCircuit | TickCircuit,
            p1: float | None = None,
            p2: float | None = None,
            p_meas: float | None = None,
            p_prep: float | None = None,
            **noise_options: Any,
        ) -> qec.DemSampler: ...
        @staticmethod
        def from_dem_string(dem_string: str) -> qec.DemSampler: ...
        @staticmethod
        def raw_uniform(influence_map: qec.DagFaultInfluenceMap, p_error: float) -> qec.DemSampler: ...
        @staticmethod
        def raw(
            influence_map: qec.DagFaultInfluenceMap,
            p1: float,
            p2: float,
            p_meas: float,
            p_prep: float,
        ) -> qec.DemSampler: ...
        @staticmethod
        def with_detectors(
            influence_map: qec.DagFaultInfluenceMap,
            detectors: Sequence[Sequence[int]],
            observables: Sequence[Sequence[int]],
            p1: float,
            p2: float,
            p_meas: float,
            p_prep: float,
            **noise_options: Any,
        ) -> qec.DemSampler: ...
        @staticmethod
        def from_influence_map(
            influence_map: qec.DagFaultInfluenceMap,
            p_error: float,
        ) -> qec.DemSampler: ...
        @staticmethod
        def from_influence_map_circuit_noise(
            influence_map: qec.DagFaultInfluenceMap,
            p1: float,
            p2: float,
            p_meas: float,
            p_prep: float,
        ) -> qec.DemSampler: ...
        def to_detector_error_model(self) -> qec.DetectorErrorModel: ...
        @property
        def num_mechanisms(self) -> int: ...
        @property
        def num_outputs(self) -> int: ...
        @property
        def num_detectors(self) -> int: ...
        @property
        def num_observables(self) -> int: ...
        @property
        def num_dem_outputs(self) -> int: ...
        @property
        def num_tracked_paulis(self) -> int: ...
        def sample(self, seed: int | None = ...) -> tuple[list[bool], list[bool]]: ...
        def sample_batch(self, num_shots: int, seed: int | None = ...) -> qec.SampleBatch: ...
        def sample_batch_with_pauli_masks(
            self,
            num_shots: int,
            lookup: qec.PauliFrameLookup,
            pauli_masks: Any,
            seed: int | None = ...,
        ) -> qec.SampleBatch: ...
        def sample_tracked_paulis(self, seed: int | None = ...) -> list[bool]: ...
        def sample_tracked_pauli_batch(self, num_shots: int, seed: int | None = ...) -> list[list[bool]]: ...
        def sample_statistics(self, num_shots: int, seed: int | None = ...) -> dict[str, Any]: ...
        def decode(
            self,
            dem: str | qec.DetectorErrorModel,
            num_shots: int,
            decoder: decoders.DecoderSpec | str,
            *,
            seed: int | None = ...,
            workers: int | None = ...,
            predictions: bool = ...,
            timing: bool = ...,
        ) -> qec.DecodeResult:
            """Sample and decode under sampling ABI v1.

            A fixed seed produces the same shot stream for all worker counts and
            execution paths. Predictions and counts match too, except when
            ``reproducibility_warnings`` is non-empty -- a wall-clock-limited
            decoder run in parallel can decode differently under CPU contention.
            The resolved replay seed is returned in ``sampling_seed_used``;
            timing is always outside the reproducibility guarantee.
            """
            ...

        def labels(self) -> dict[str, Any]: ...

    class DemSamplerBuilder:
        def __init__(self, influence_map: qec.DagFaultInfluenceMap) -> None: ...
        def with_noise(
            self,
            p1: float,
            p2: float,
            p_meas: float,
            p_prep: float,
            **noise_options: Any,
        ) -> qec.DemSamplerBuilder: ...
        def with_detectors_json(self, json: str) -> qec.DemSamplerBuilder: ...
        def with_observables_json(self, json: str) -> qec.DemSamplerBuilder: ...
        def build(self) -> qec.DemSampler: ...

    class EquivalenceResult:
        equivalent: bool
        max_rate_difference: float
        max_relative_difference: float
        correlation: float
        syndrome_rate_correlation: float
        detector_rate_differences: list[float]
        observable_rate_differences: list[float]
        dem1_mechanism_count: int
        dem2_mechanism_count: int
        only_in_dem1: list[str]
        only_in_dem2: list[str]
        def details(self) -> dict[str, Any]: ...

    class ParsedDem:
        @staticmethod
        def from_string(dem_str: str) -> qec.ParsedDem: ...
        @property
        def num_mechanisms(self) -> int: ...
        @property
        def num_detectors(self) -> int: ...
        @property
        def num_observables(self) -> int: ...
        @property
        def num_dem_outputs(self) -> int: ...
        @property
        def num_tracked_paulis(self) -> int: ...
        def to_string_decomposed(self) -> str: ...
        def aggregate(self) -> dict[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]], float]: ...
        def sample(self, seed: int | None = ...) -> tuple[list[bool], list[bool]]: ...
        def sample_batch(self, num_shots: int, seed: int | None = ...) -> qec.SampleBatch: ...
        def to_dem_sampler(self) -> qec.DemSampler: ...

    class CssUfDecoder:
        def __init__(self, x_dem: str, z_dem: str) -> None: ...
        @property
        def num_qubit_pairs(self) -> int: ...
        def decode_css(self, x_syndrome: Sequence[int], z_syndrome: Sequence[int]) -> tuple[int, int]: ...
        def count_erasures(self, x_syndrome: Sequence[int], z_syndrome: Sequence[int]) -> int: ...
        def decode_count_batch(
            self,
            syndromes: Sequence[Sequence[int]],
            true_obs_masks: Sequence[int],
            x_num_detectors: int,
        ) -> int: ...

    class LogicalSubgraphDecoder:
        def __init__(
            self,
            dem: str,
            stab_coords: Sequence[Mapping[str, Any]],
            inner_decoder: str = ...,
            max_time_radius: int | None = ...,
        ) -> None: ...
        @staticmethod
        def from_membership(
            dem: str,
            membership: Sequence[Sequence[int]],
            inner_decoder: str = ...,
        ) -> qec.LogicalSubgraphDecoder:
            """Build from per-observable lists of full-DEM detector IDs.

            Raises `ValueError` if a detector ID is outside the DEM's detector range
            or appears more than once in the same observable's membership.
            """
            ...

        @staticmethod
        def count_ghost_edges(dem: str, stab_coords: Sequence[Mapping[str, Any]]) -> tuple[int, int]: ...
        @property
        def inner_decoder(self) -> str: ...
        def decode(self, syndrome: Sequence[int]) -> int: ...
        def decode_batch(self, syndromes: Sequence[Sequence[int]]) -> list[int]: ...
        def decode_count(self, batch: qec.SampleBatch) -> int: ...
        def decode_count_parallel(
            self,
            batch: qec.SampleBatch,
            dem: str,
            stab_coords: Sequence[Mapping[str, Any]],
            inner_decoder: str | None = ...,
            num_workers: int | None = ...,
            max_time_radius: int | None = ...,
        ) -> int: ...
        def num_observables(self) -> int: ...
        def observing_regions(self) -> list[Any]: ...
        def subgraph_dems(self) -> list[str]: ...
        def subgraph_detector_maps(self) -> list[list[int]]: ...
        def subgraph_diagnostics(self) -> list[Any]: ...
        def subgraph_sizes(self) -> list[int]: ...

    class WindowedLogicalSubgraphDecoder:
        def __init__(
            self,
            dem: str,
            stab_coords: Sequence[Mapping[str, Any]],
            step: int,
            buffer: int,
        ) -> None: ...
        def decode(self, syndrome: Sequence[int]) -> int: ...
        def decode_count(self, batch: qec.SampleBatch) -> int: ...
        def num_windows(self) -> int: ...

    class LogicalAlgorithmDecoder:
        def __init__(self, descriptor: Mapping[str, Any], inner_decoder: str = ...) -> None: ...
        def feed_dense(self, syndrome: Sequence[int]) -> None: ...
        def feed_sparse(self, detectors: Sequence[tuple[int, int]]) -> None: ...
        def flush(self) -> int: ...
        def decode(self, syndrome: Sequence[int]) -> int: ...
        def decode_count(self, batch: qec.SampleBatch) -> int: ...
        def reset(self) -> None: ...
        def accumulated_obs(self) -> int: ...
        def accumulated_obs_mask(self) -> int: ...
        def rounds_fed(self) -> int: ...
        def num_segments(self) -> int: ...

    class LogicalCircuitDecoder:
        def __init__(
            self,
            descriptor: Mapping[str, Any],
            budget: str = ...,
            inner_decoder: str = ...,
            strict: bool = ...,
        ) -> None: ...
        def decode(self, syndrome: Sequence[int]) -> int: ...
        def decode_count(self, batch: qec.SampleBatch) -> int: ...
        def reset(self) -> None: ...
        def num_segments(self) -> int: ...
        @property
        def can_window(self) -> bool: ...
        @property
        def actual_num_windows(self) -> list[int]: ...
        @property
        def effective_windowing(self) -> str: ...
        def has_decision_points(self) -> bool:
            """Always false in phase 0; decision descriptors are rejected (issue #596). Phase 2 restores its meaning."""

        def num_decision_points(self) -> int:
            """Always 0 in phase 0; decision descriptors are rejected (issue #596). Phase 2 restores its meaning."""

        def total_detectors(self) -> int: ...

    @staticmethod
    def compare_dems_exact(
        dem1: str | qec.ParsedDem, dem2: str | qec.ParsedDem, prob_tolerance: float = ...
    ) -> qec.EquivalenceResult: ...
    @staticmethod
    def compare_dems_statistical(
        dem1: str | qec.ParsedDem,
        dem2: str | qec.ParsedDem,
        num_shots: int = ...,
        seed: int = ...,
        tolerance: float = ...,
    ) -> qec.EquivalenceResult: ...
    @staticmethod
    def verify_dem_equivalence(
        dem1: str | qec.ParsedDem,
        dem2: str | qec.ParsedDem,
        method: str = ...,
        prob_tolerance: float = ...,
        num_shots: int = ...,
        tolerance: float = ...,
        seed: int = ...,
    ) -> qec.EquivalenceResult: ...
    @staticmethod
    def assert_dems_equivalent(
        dem1: str | qec.ParsedDem,
        dem2: str | qec.ParsedDem,
        method: str = ...,
        prob_tolerance: float = ...,
        num_shots: int = ...,
        tolerance: float = ...,
        seed: int = ...,
    ) -> None: ...
    @staticmethod
    def detector_flip_matrix(fired_per_shot: Sequence[Sequence[int]], num_detectors: int) -> list[float]: ...
    @staticmethod
    def detector_flip_matrices_by_round(
        fired_per_shot: Sequence[Sequence[int]],
        num_detectors: int,
        dets_per_round: int,
    ) -> list[Any]: ...
    @staticmethod
    def detector_k_body_rates(
        fired_per_shot: Sequence[Sequence[int]],
        num_detectors: int,
        max_order: int = ...,
    ) -> list[tuple[list[int], float]]: ...
    @staticmethod
    def detector_k_body_rates_by_round(
        fired_per_shot: Sequence[Sequence[int]],
        num_detectors: int,
        dets_per_round: int,
        max_order: int = ...,
    ) -> list[Any]: ...
    @staticmethod
    def compare_flip_matrices_rs(
        sim: Sequence[float], dem: Sequence[float], num_detectors: int, min_rate: float = ...
    ) -> tuple[float, float, int, int]: ...
    @staticmethod
    def compare_k_body_rates_rs(
        sim: Sequence[tuple[Sequence[int], float]],
        dem: Sequence[tuple[Sequence[int], float]],
        min_rate: float = ...,
    ) -> list[tuple[int, float, float, list[int]]]: ...
    @staticmethod
    def fit_dem_to_marginals(
        mechanisms: Sequence[tuple[float, Sequence[int], Sequence[int]]],
        target_marginals: Sequence[float],
        max_iterations: int = ...,
        tolerance: float = ...,
    ) -> tuple[list[tuple[float, list[int], list[int]]], list[float]]: ...
    @staticmethod
    def mechanisms_to_dem_string(mechanisms: Sequence[tuple[float, Sequence[int], Sequence[int]]]) -> str: ...
    @staticmethod
    def decoder_dem_requirement(decoder_type: str) -> str: ...

DemSampler = qec.DemSampler

# =============================================================================
# Decoder Types
# =============================================================================

class decoders:
    """Decoder submodule for quantum error correction."""

    ObservableFlips = ObservableFlips

    class DecoderSpec:
        """Immutable typed decoder construction specification."""

        @staticmethod
        def parse(type_string: str) -> decoders.DecoderSpec: ...
        @property
        def family(self) -> str: ...
        @property
        def history_dependent(self) -> bool: ...
        @property
        def wall_clock_dependent(self) -> bool: ...
        def __repr__(self) -> str: ...
        def __eq__(self, other: object) -> bool: ...

    @staticmethod
    def pymatching(
        *, correlated: bool, error_probability: float | None = ..., irreducible: Literal["refuse", "drop"] = "refuse"
    ) -> decoders.DecoderSpec: ...
    @staticmethod
    def tesseract(
        *,
        preset: str = ...,
        det_beam: int | None = ...,
        beam_climbing: bool | None = ...,
        verbose: bool | None = ...,
        no_revisit_dets: bool | None = ...,
        pqlimit: int | None = ...,
        det_penalty: float | None = ...,
        merge_errors: bool | None = ...,
    ) -> decoders.DecoderSpec: ...
    @staticmethod
    def tesseract_trellis(
        *,
        beam_width: int | None = ...,
        beam_eps: float | None = ...,
        future_detcost_scale: float | None = ...,
        verbose: bool | None = ...,
        merge_errors: bool | None = ...,
        ranking_mode: str | None = ...,
    ) -> decoders.DecoderSpec: ...
    @staticmethod
    def bp_osd(
        *,
        error_rate: float | None = ...,
        max_iter: int = ...,
        bp_schedule: str = ...,
        ms_scaling_factor: float | None = ...,
        osd_order: int = ...,
        random_schedule_seed: int | None = ...,
    ) -> decoders.DecoderSpec: ...
    @staticmethod
    def bp_lsd(
        *,
        error_rate: float | None = ...,
        max_iter: int | None = ...,
        bp_schedule: str | None = ...,
        ms_scaling_factor: float | None = 0.625,
        lsd_order: int | None = ...,
        bits_per_step: int | None = ...,
        random_schedule_seed: int | None = ...,
        bp_method: str | None = ...,
    ) -> decoders.DecoderSpec:
        """Paper defaults; ms_scaling_factor=None selects product-sum.

        Explicit bp_method overrides that selection; minimum_sum with None uses 0.625.
        Product-sum ignores scaling.
        lsd_order: 0 = LSD-0, no reprocessing; > 0 = combination-sweep (OSD-CS) reprocessing of that order.
        bits_per_step=0 grows all candidates.
        """
        ...

    @staticmethod
    def fusion_blossom(
        *, correlated: bool = ..., solver: str = ..., irreducible: Literal["refuse", "drop"] = "refuse"
    ) -> decoders.DecoderSpec: ...
    @staticmethod
    def relay_bp(
        *,
        error_rate: float | None = ...,
        alpha: float | None = ...,
        alpha_iteration_scaling_factor: float = ...,
        gamma0: float | None = 0.35,
        pre_iter: int = ...,
        num_sets: int = ...,
        set_max_iter: int = ...,
        gamma_dist_interval: tuple[float, float] = ...,
        stopping_criterion: str | int = ...,
        seed: int = ...,
    ) -> decoders.DecoderSpec:
        """Native Relay-BP, deterministic per (seed, syndrome).

        gamma0 defaults to 0.35.
        gamma0=None makes leg zero memoryless; relay legs retain memory.
        alpha=0.0 selects dynamic scaling; None means unit scaling.
        alpha_iteration_scaling_factor must be finite and > 0.
        Use pre_iter and set_max_iter for iteration limits.
        """
        ...

    @staticmethod
    def min_sum_bp(
        *, error_rate: float | None = ..., max_iter: int = ..., alpha: float | None = ...
    ) -> decoders.DecoderSpec: ...
    @staticmethod
    def pecos_uf(*, preset: str = ..., irreducible: Literal["refuse", "drop"] = "refuse") -> decoders.DecoderSpec: ...
    @staticmethod
    def belief_matching(
        *, mode: str = ..., irreducible: Literal["refuse", "drop"] = "refuse"
    ) -> decoders.DecoderSpec: ...
    @staticmethod
    def windowed(
        *,
        inner: decoders.DecoderSpec,
        buffer: int,
        step: int,
    ) -> decoders.DecoderSpec:
        """Whole-component streaming decoder; inner, buffer, and step are required.

        Step must be at least 1. The buffer relates to code distance: a buffer of
        at least d is a sufficient worst-case condition for preserving fault distance
        (Bombin et al., https://arxiv.org/abs/2303.04846); smaller buffers are often
        enough in practice. Step is a latency and throughput choice: step=d with
        buffer=d favors throughput; step=1 with a small window favors latency.
        Real-time decoding requires one window to take less than step rounds of
        syndrome extraction (Skoric et al., https://arxiv.org/abs/2209.08552).
        """

    @staticmethod
    def mwpf(
        *,
        solver: str = ...,
        cluster_node_limit: int = ...,
        timeout: float | None = ...,
        only_solve_primal_once: bool = ...,
    ) -> decoders.DecoderSpec: ...
    @staticmethod
    def perturbed(
        *, inner: decoders.DecoderSpec | None = ..., k: int = ..., sigma: float = ..., seed: int = ...
    ) -> decoders.DecoderSpec: ...
    @staticmethod
    def beamsearch(
        *,
        beam_width: int = ...,
        sigma: float = ...,
        seed: int = ...,
        step: int = ...,
        buffer: int = ...,
        commit_weight_max: float = ...,
        phase2: decoders.DecoderSpec | None = ...,
    ) -> decoders.DecoderSpec: ...
    @staticmethod
    def ensemble(*members: decoders.DecoderSpec) -> decoders.DecoderSpec: ...
    @staticmethod
    def k_mwpm(*, k: int = ..., irreducible: Literal["refuse", "drop"] = "refuse") -> decoders.DecoderSpec: ...
    @staticmethod
    def astar(*, irreducible: Literal["refuse", "drop"] = "refuse") -> decoders.DecoderSpec: ...
    @staticmethod
    def astar_full() -> decoders.DecoderSpec: ...
    @staticmethod
    def union_find() -> decoders.DecoderSpec: ...
    @staticmethod
    def belief_find() -> decoders.DecoderSpec: ...
    @staticmethod
    def perturbed_fb_corr(
        *, k: int = ..., sigma: float = ..., seed: int = ..., irreducible: Literal["refuse", "drop"] = "refuse"
    ) -> decoders.DecoderSpec: ...

    class BpResult:
        """Result from belief propagation decoders.

        Attributes:
            decoding: The decoded error vector.
            converged: Whether the decoder converged.
            iterations: Number of iterations performed.
        """

        @property
        def decoding(self) -> list[int]: ...
        @property
        def converged(self) -> bool: ...
        @property
        def iterations(self) -> int: ...
        def __repr__(self) -> str: ...
        def __len__(self) -> int: ...
        def __getitem__(self, idx: int) -> int: ...

    class CheckMatrix:
        """Dense check matrix for MWPM decoders."""

        def __init__(self, data: list[list[int]]) -> None: ...
        @property
        def rows(self) -> int: ...
        @property
        def cols(self) -> int: ...
        def __repr__(self) -> str: ...

    class SparseMatrix:
        """Sparse parity check matrix for LDPC decoders."""

        def __init__(self, matrix: list[list[int]]) -> None: ...
        @staticmethod
        def from_coo(
            rows: int, cols: int, row_indices: list[int], col_indices: list[int]
        ) -> decoders.SparseMatrix: ...
        @property
        def rows(self) -> int: ...
        @property
        def cols(self) -> int: ...
        def __repr__(self) -> str: ...

    class MwpmResult:
        """Result from MWPM decoders."""

        @property
        def observable_flips(self) -> ObservableFlips: ...
        def __repr__(self) -> str: ...

    class PyMatchingDecoder:
        """PyMatching MWPM decoder."""

        def __init__(self, num_nodes: int, num_observables: int = ...) -> None: ...
        @staticmethod
        def from_dem(
            dem: str,
            error_probability: float | None = ...,
        ) -> decoders.PyMatchingDecoder:
            """Build from a detector error model.

            Args:
                dem: Detector error model text; its graph dimensions remain structural.
                error_probability: Replaces every edge probability and its derived matching weight; better
                    calibration can improve accuracy without changing asymptotic runtime or memory.
            """
            ...

        @staticmethod
        def from_dem_with_correlations(
            dem: str,
            enable_correlations: bool = ...,
        ) -> decoders.PyMatchingDecoder: ...
        @staticmethod
        def from_check_matrix(check_matrix: decoders.CheckMatrix) -> decoders.PyMatchingDecoder: ...
        def decode_syndrome(self, syndrome: list[int]) -> decoders.MwpmResult: ...
        def decode_batch(
            self,
            detection_events: list[int],
            num_shots: int,
            *,
            syndrome_length: int | None = ...,
        ) -> list[list[int]]: ...
        def __repr__(self) -> str: ...

    class FusionBlossomDecoder:
        """Fusion Blossom MWPM decoder."""

        def __init__(
            self,
            num_nodes: int,
            num_observables: int = ...,
            solver: str = ...,
            *,
            max_tree_size: int | None = ...,
        ) -> None: ...
        @staticmethod
        def from_check_matrix(
            check_matrix: list[list[int]],
            weights: list[float] | None = ...,
            num_observables: int | None = ...,
            *,
            max_tree_size: int | None = ...,
        ) -> decoders.FusionBlossomDecoder: ...
        @staticmethod
        def from_standard_code(
            code_type: str,
            distance: int,
            error_rate: float,
            max_half_weight: int = ...,
        ) -> decoders.FusionBlossomDecoder: ...
        @staticmethod
        def from_dem(
            dem: str,
            correlated: bool = ...,
            solver_type: str | None = ...,
        ) -> decoders.FusionBlossomDecoder:
            """Build from a detector error model.

            Args:
                dem: Detector error model text; node and observable counts are always derived from it.
                correlated: Keep parallel graphlike mechanisms as separate edges. The lowest-weight
                    member for the shot supplies the observable flips. Ties go to the first in the DEM.
                    Mechanisms touching more than two detectors after combining ``^`` components are skipped.
                solver_type: ``"serial"`` or ``"legacy"``. Both use Serial decoding and support parallel edges.
                    ``None`` preserves the serial default. Parallel requires an unavailable partition configuration.
            """
            ...

        def decode_syndrome(self, syndrome: list[int]) -> decoders.MwpmResult: ...
        def decode_from_defects(
            self,
            defects: list[int],
            erasures: list[int] | None = ...,
        ) -> decoders.MwpmResult:
            """Decode from sparse defect indices.

            Args:
                defects: Detector indices with detection events.
                erasures: Public edge indices, in insertion order, to set to zero weight for this
                    shot. Parallel edges keep their individual indices.
            """
            ...

        def __repr__(self) -> str: ...

    class LdpcV3Result:
        """Available with the ldpc-v3 build feature."""

        @property
        def decoding(self) -> list[int]: ...
        @property
        def converged(self) -> bool: ...
        @property
        def bp_converged(self) -> bool: ...
        @property
        def iterations(self) -> int: ...

    class LdpcV3Decoder:
        """Whole-matrix CPU decoder available with the ldpc-v3 build feature."""

        def __init__(
            self,
            pcm: decoders.SparseMatrix,
            channel_probs: float | list[float],
            *,
            algorithm: Literal["vibe", "bp", "bp_osd", "bp_lsd"] = "vibe",
            max_iterations: int = 30,
            min_sum_normalization: float = 1.0,
            refinement: int = 0,
            ensemble_size: int | None = None,
            seed: int | None = None,
        ) -> None: ...
        @staticmethod
        def from_dem(
            dem: str,
            *,
            error_rate: float | None = None,
            algorithm: Literal["vibe", "bp", "bp_osd", "bp_lsd"] = "vibe",
            max_iterations: int = 30,
            min_sum_normalization: float = 1.0,
            refinement: int = 0,
            ensemble_size: int | None = None,
            seed: int | None = None,
        ) -> decoders.DemAwareDecoder: ...
        def decode_syndrome(self, syndrome: list[int]) -> decoders.LdpcV3Result: ...
        def decode_batch(self, syndromes: list[list[int]]) -> list[list[int]]: ...

    class BpOsdBuilder:
        """Builder for BP+OSD decoder.

        Belief Propagation with Ordered Statistics Decoding post-processing.

        Args:
            pcm: Sparse parity check matrix.
            error_rate: Channel error probability: a single float applied to every column,
                or one probability per column. Raw LDPC priors must be finite and strictly
                in (0, 1); DEM-built decoders handle endpoints exactly.

        Example:
            >>> from pecos_rslib.decoders import BpOsdBuilder, SparseMatrix
            >>> H = SparseMatrix([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]])
            >>> decoder = BpOsdBuilder(H, error_rate=0.01).osd_method("osd_cs").osd_order(7).build()
            >>> result = decoder.decode_syndrome([0, 0, 0])
        """

        def __init__(
            self,
            pcm: decoders.SparseMatrix,
            error_rate: float | Sequence[float],
        ) -> None: ...
        def max_iter(self, val: int) -> decoders.BpOsdBuilder:
            """Set maximum BP iterations (default: 100)."""
            ...

        def bp_method(self, val: str) -> decoders.BpOsdBuilder:
            """Set BP algorithm: "product_sum" or "minimum_sum" (default: "product_sum")."""
            ...

        def schedule(self, val: str) -> decoders.BpOsdBuilder:
            """Set update schedule: "parallel" or "serial" (default: "parallel")."""
            ...

        def osd_method(self, val: str) -> decoders.BpOsdBuilder:
            """Set OSD variant: "off", "osd0", "osd_e", "osd_cs" (default: "osd0")."""
            ...

        def osd_order(self, val: int) -> decoders.BpOsdBuilder:
            """Set OSD order parameter (default: 0)."""
            ...

        def build(self) -> decoders.BpOsdDecoder:
            """Build the BP+OSD decoder."""
            ...

        def __repr__(self) -> str: ...

    class BpOsdDecoder:
        """BP+OSD decoder for LDPC codes.

        Created via ``BpOsdBuilder(...).build()``.
        """

        @staticmethod
        def from_dem(
            dem: str,
            error_rate: float | None = ...,
            max_iter: int | None = ...,
            bp_schedule: str | None = ...,
            ms_scaling_factor: float | None = ...,
            osd_order: int | None = ...,
            random_schedule_seed: int | None = ...,
        ) -> decoders.DemAwareDecoder:
            """Build BP+OSD from a detector error model.

            Args:
                dem: Detector error model text; check-matrix dimensions are derived from it.
                error_rate: Uniform probability per original DEM error line, before merging
                    identical detector and observable sets. A group of k lines receives the
                    k-fold independent XOR of this rate.
                    None keeps each line's DEM probability, merged the same way.
                    Endpoint mechanisms are handled exactly; empty reduced support
                    and fired dead detectors raise ValueError (see DemAwareDecoder).
                max_iter: BP iteration cap; larger values may improve convergence but increase runtime.
                bp_schedule: Update order; serial may converge sooner while parallel favors throughput.
                ms_scaling_factor: Selects minimum-sum BP and sets its correction factor; tuning can improve
                    accuracy at negligible runtime cost. ``None`` preserves product-sum BP.
                osd_order: Combination-sweep order; larger values can improve accuracy at steep runtime cost.
                random_schedule_seed: Makes randomized scheduling reproducible without changing its runtime bound.
            """
            ...

        def decode_syndrome(self, syndrome: list[int]) -> decoders.BpResult: ...
        def __repr__(self) -> str: ...

    class BpLsdBuilder:
        """Builder for BP+LSD decoder.

        Belief Propagation with Localized Statistics Decoding.

        Args:
            pcm: Sparse parity check matrix.
            error_rate: Channel error probability: a single float applied to every column,
                or one probability per column. Raw LDPC priors must be finite and strictly
                in (0, 1); DEM-built decoders handle endpoints exactly.

        Example:
            >>> from pecos_rslib.decoders import BpLsdBuilder, SparseMatrix
            >>> H = SparseMatrix([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]])
            >>> decoder = BpLsdBuilder(H, error_rate=0.01).lsd_order(2).build()
            >>> result = decoder.decode([0, 0, 0])
        """

        def __init__(
            self,
            pcm: decoders.SparseMatrix,
            error_rate: float | Sequence[float],
        ) -> None: ...
        def max_iter(self, val: int) -> decoders.BpLsdBuilder:
            """Set maximum BP iterations (default: 30)."""
            ...

        def bp_method(self, val: str) -> decoders.BpLsdBuilder:
            """Set BP algorithm: "product_sum" or "minimum_sum" (default: "minimum_sum")."""
            ...

        def ms_scaling_factor(self, val: float | None) -> decoders.BpLsdBuilder:
            """Set scaling (default: 0.625); None selects product-sum.

            Explicit bp_method overrides this; minimum_sum with None uses 0.625.
            """
            ...

        def schedule(self, val: str) -> decoders.BpLsdBuilder:
            """Set update schedule: "parallel" or "serial" (default: "parallel")."""
            ...

        def lsd_order(self, val: int) -> decoders.BpLsdBuilder:
            """Set LSD order (default: 0): 0 = LSD-0, no reprocessing; > 0 = combination-sweep (OSD-CS) reprocessing of that order."""
            ...

        def bits_per_step(self, val: int) -> decoders.BpLsdBuilder:
            """Bits grown per step (default: 1); 0 grows all candidates."""
            ...

        def build(self) -> decoders.BpLsdDecoder:
            """Build the BP+LSD decoder."""
            ...

        def __repr__(self) -> str: ...

    class BpLsdDecoder:
        """BP+LSD decoder for LDPC codes.

        Created via ``BpLsdBuilder(...).build()``.
        """

        @staticmethod
        def from_dem(
            dem: str,
            error_rate: float | None = ...,
            max_iter: int | None = ...,
            bp_schedule: str | None = ...,
            ms_scaling_factor: float | None = 0.625,
            random_schedule_seed: int | None = ...,
            *,
            bp_method: str | None = ...,
            bits_per_step: int | None = ...,
            lsd_order: int | None = ...,
        ) -> decoders.DemAwareDecoder:
            """Build BP+LSD from a detector error model.

            Args:
                dem: Detector error model text; check-matrix dimensions are derived from it.
                error_rate: Uniform probability per original DEM error line, before merging
                    identical detector and observable sets. A group of k lines receives the
                    k-fold independent XOR of this rate.
                    None keeps each line's DEM probability, merged the same way.
                    Endpoint mechanisms are handled exactly; empty reduced support
                    and fired dead detectors raise ValueError (see DemAwareDecoder).
                max_iter: BP iteration cap; larger values may improve convergence but increase runtime.
                bp_schedule: Update order; serial may converge sooner while parallel favors throughput.
                bp_method: "minimum_sum" (default) or "product_sum".
                ms_scaling_factor: Default 0.625; None selects product-sum. Explicit bp_method
                    overrides this; minimum_sum with None uses 0.625, product_sum ignores scaling.
                bits_per_step: Bits grown per step (default: 1); 0 grows all candidates.
                lsd_order: 0 = LSD-0, no reprocessing; > 0 = combination-sweep (OSD-CS) reprocessing of that order.
                random_schedule_seed: Makes randomized scheduling reproducible without changing its runtime bound.
            """
            ...

        def decode(self, syndrome: list[int]) -> decoders.BpResult: ...
        def __repr__(self) -> str: ...

    class UnionFindBuilder:
        """Builder for Union-Find decoder.

        Cluster-based decoder using the Union-Find data structure.

        Args:
            pcm: Sparse parity check matrix.

        Example:
            >>> from pecos_rslib.decoders import UnionFindBuilder, SparseMatrix
            >>> H = SparseMatrix([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]])
            >>> decoder = UnionFindBuilder(H).method("peeling").build()
            >>> result = decoder.decode_syndrome([0, 0, 0])
        """

        def __init__(self, pcm: decoders.SparseMatrix) -> None: ...
        def method(self, val: str) -> decoders.UnionFindBuilder:
            """Set decoding method: "inversion" or "peeling" (default: "inversion")."""
            ...

        def build(self) -> decoders.UnionFindDecoder:
            """Build the Union-Find decoder."""
            ...

        def __repr__(self) -> str: ...

    class UnionFindDecoder:
        """Union-Find decoder for LDPC codes.

        Created via ``UnionFindBuilder(...).build()``.
        """

        @staticmethod
        def from_dem(
            dem: str,
            method: str | None = ...,
        ) -> decoders.DemAwareDecoder:
            """Build Union-Find from a detector error model.

            Args:
                dem: Detector error model text; check-matrix dimensions are derived from it.
                method: ``"peeling"`` is faster on compatible LDPC matrices; ``"inversion"`` is more general.
            """
            ...

        def decode_syndrome(
            self,
            syndrome: list[int],
            llrs: list[float] | None = ...,
            bits_per_step: int = ...,
        ) -> decoders.BpResult: ...
        def __repr__(self) -> str: ...

    class TesseractResult:
        """Result from Tesseract decoder."""

        @property
        def observable_flips(self) -> ObservableFlips: ...
        @property
        def cost(self) -> float: ...
        @property
        def low_confidence(self) -> bool: ...
        def __repr__(self) -> str: ...

    class TesseractDecoder:
        """Tesseract decoder."""

        @staticmethod
        def from_dem(
            dem: str,
            preset: str = ...,
            det_beam: int | None = ...,
            beam_climbing: bool | None = ...,
            verbose: bool | None = ...,
            no_revisit_dets: bool | None = ...,
            pqlimit: int | None = ...,
            det_penalty: float | None = ...,
            merge_errors: bool | None = ...,
        ) -> decoders.TesseractDecoder:
            """Build Tesseract from a detector error model and optional preset overrides.

            Args:
                dem: Detector error model text; detector and observable counts are derived from it.
                preset: Baseline accuracy/runtime profile: ``"default"``, ``"fast"``, or ``"accurate"``.
                det_beam: Larger detector beams can improve accuracy at increased runtime and memory cost.
                beam_climbing: Enables a faster search heuristic that can alter the accuracy/runtime balance.
                verbose: Enables diagnostic output without changing accuracy or memory use.
                no_revisit_dets: Avoids revisits for lower runtime, with a possible accuracy cost.
                pqlimit: Priority-queue cap; smaller values bound memory at a possible accuracy cost.
                det_penalty: Larger penalties prune search more aggressively for speed at possible accuracy cost.
                merge_errors: Merge mechanisms with identical detector and observable symptoms (default True).
            """
            ...

        def decode_from_defects(self, detections: list[int]) -> decoders.TesseractResult: ...
        def decode_syndrome(self, syndrome: list[int]) -> decoders.TesseractResult: ...
        def decode_batch(
            self,
            syndromes: list[list[int]],
            num_workers: int | None = ...,
        ) -> list[decoders.TesseractResult]: ...
        def __repr__(self) -> str: ...

    class TesseractTrellisResult:
        """Trellis prediction and beam statistics; probability is NaN when low_confidence."""

        @property
        def observable_flips(self) -> ObservableFlips: ...
        @property
        def observable_probability(self) -> float: ...
        @property
        def low_confidence(self) -> bool: ...
        @property
        def num_states_expanded(self) -> int: ...
        @property
        def num_states_merged(self) -> int: ...
        @property
        def max_beam_size_seen(self) -> int: ...
        @property
        def max_frontier_width_seen(self) -> int: ...
        def __repr__(self) -> str: ...

    class TesseractTrellisDecoder:
        """Tesseract probability-mass trellis decoder."""

        @staticmethod
        def from_dem(
            dem: str,
            beam_width: int | None = ...,
            beam_eps: float | None = ...,
            future_detcost_scale: float | None = ...,
            verbose: bool | None = ...,
            merge_errors: bool | None = ...,
            ranking_mode: str | None = ...,
        ) -> decoders.TesseractTrellisDecoder:
            """Build a trellis decoder from a detector error model.

            Args:
                dem: DEM text with at most one observable and an active-detector frontier of at most 256.
                beam_width: Maximum states retained per layer (default 1024).
                beam_eps: After the beam_width cut, keep the top states holding 1 - beam_eps of the layer mass; in [0, 1), default 0.0 keeps all.
                future_detcost_scale: Future detector-cost scale in ranked modes (default 2.0).
                verbose: Print beam statistics (default False).
                merge_errors: Merge mechanisms with identical symptoms (default True).
                ranking_mode: "mass", "future_detcost", or "future_active_detcost" (default "mass").
            """
            ...

        def decode_from_defects(self, detections: list[int]) -> decoders.TesseractTrellisResult: ...
        def decode_syndrome(self, syndrome: list[int]) -> decoders.TesseractTrellisResult: ...
        def decode_batch(
            self,
            syndromes: list[list[int]],
            num_workers: int | None = ...,
        ) -> list[decoders.TesseractTrellisResult]: ...
        @property
        def num_detectors(self) -> int: ...
        @property
        def num_errors(self) -> int: ...
        @property
        def num_observables(self) -> int: ...
        def __repr__(self) -> str: ...

    class DemAwareResult:
        """Result from a DEM-aware decoder."""

        @property
        def observable_flips(self) -> ObservableFlips: ...
        @property
        def converged(self) -> bool: ...
        @property
        def iterations(self) -> int: ...
        def __repr__(self) -> str: ...

    class DemAwareDecoder:
        """DEM-aware wrapper over a check-matrix decoder.

        Relay-BP, min-sum BP, BP-OSD and BP-LSD reduce probability-0/1
        mechanisms exactly after overrides and merging, keeping original counts
        in num_mechanisms and repr. Empty reduced support raises ValueError.
        decode_syndrome validates length and binary values, applies both biases,
        and raises ValueError naming the lowest fired dead detector and count.
        Declared-but-unused detectors are included. Union-find reduces support
        without merging duplicates.
        """

        @staticmethod
        def from_dem(
            dem: str,
            decoder_type: str = ...,
            error_rate: float | None = ...,
            max_iter: int | None = ...,
            *,
            bp_method: str | None = ...,
            ms_scaling_factor: float | None = 0.625,
            bits_per_step: int | None = ...,
            lsd_order: int | None = ...,
        ) -> decoders.DemAwareDecoder:
            """Build a DEM decoder. None uses 30 iterations for BP+LSD, 100 for BP-OSD/min-sum.

            BP+LSD options: bp_method="minimum_sum", ms_scaling_factor=0.625,
            bits_per_step=1 (0 grows all candidates).
            lsd_order: 0 = LSD-0, no reprocessing; > 0 = combination-sweep (OSD-CS) reprocessing of that order.
            None scaling selects product-sum; explicit bp_method overrides it.
            minimum_sum with None uses 0.625; product_sum ignores scaling.
            These keywords require decoder_type="bp_lsd".

            Relay-BP and union_find reject explicit max_iter. For Relay-BP,
            use pre_iter / set_max_iter through its builder or spec factory.

            error_rate is a uniform probability per original DEM error line; None uses
            DEM probabilities. For relay_bp, min_sum_bp, bp_osd and bp_lsd, it applies before merging
            identical detector and observable sets. A group of k lines receives the
            k-fold independent XOR of the rate. This DemAwareDecoder union_find entry
            point has no prior override and raises ValueError for any explicit error_rate.
            The spec union_find uses DEM priors as edge weights.
            """
            ...

        def decode_syndrome(self, syndrome: list[int]) -> decoders.DemAwareResult: ...
        def __repr__(self) -> str: ...

    class RelayBpBuilder:
        """Builder for Relay BP ensemble decoder.

        Configures and constructs a RelayBpDecoder for qLDPC codes. Uses an
        ensemble of min-sum BP decoders with randomized memory strengths
        (relay strategy) to improve convergence on codes where standard BP fails.

        Args:
            check_matrix: Parity check matrix as list of lists.
            error_priors: Prior error probabilities for each bit.

        Example:
            >>> from pecos_rslib.decoders import RelayBpBuilder
            >>> H = [[1, 1, 0], [0, 1, 1]]
            >>> decoder = RelayBpBuilder(H, [0.003, 0.003, 0.003]).seed(42).build()
            >>> result = decoder.decode([1, 0])
            >>> result.converged
            True
        """

        def __init__(self, check_matrix: list[list[int]], error_priors: list[float]) -> None: ...
        def alpha(self, val: float | None) -> decoders.RelayBpBuilder:
            """Set min-sum scaling factor (None = unit scaling; 0.0 = dynamic scaling)."""
            ...

        def gamma0(self, val: float | None) -> decoders.RelayBpBuilder:
            """Set leg-zero memory strength (default: 0.35).

            None makes leg zero memoryless; relay legs retain their sampled memory.
            """
            ...

        def explicit_gammas(self, rows: list[list[float]] | None) -> decoders.RelayBpBuilder:
            """Set per-bit memory rows: row 0 serves relay leg 1, and rows cycle.

            None restores sampled gammas. Invalid rows raise ValueError on build.
            """
            ...

        def gamma_dist_interval(self, low: float, high: float) -> decoders.RelayBpBuilder:
            """Set sampled gamma bounds; invalid bounds raise ValueError on build."""
            ...

        def pre_iter(self, val: int) -> decoders.RelayBpBuilder:
            """Set number of pre-relay BP iterations (default: 80)."""
            ...

        def num_sets(self, val: int) -> decoders.RelayBpBuilder:
            """Set number of relay sets/legs (default: 300)."""
            ...

        def set_max_iter(self, val: int) -> decoders.RelayBpBuilder:
            """Set max iterations per relay set (default: 60)."""
            ...

        def seed(self, val: int) -> decoders.RelayBpBuilder:
            """Set the run-level random seed for relay strengths (default: 0).

            Results are deterministic per (seed, syndrome), independent of decode
            order, batch splitting and worker count.
            """
            ...

        def stopping(self, val: str) -> decoders.RelayBpBuilder:
            """Set stopping criterion (default: "n_conv_1")."""
            ...

        def build(self) -> decoders.RelayBpDecoder:
            """Build the Relay BP decoder."""
            ...

        def __repr__(self) -> str: ...

    class RelayBpDecoder:
        """Relay BP ensemble decoder for qLDPC codes.

        Created via ``RelayBpBuilder(...).build()``.
        Results are deterministic per (seed, syndrome), independent of decode
        order, batch splitting and worker count.
        """

        @staticmethod
        def from_dem(
            dem: str,
            *,
            error_rate: float | None = ...,
            alpha: float | None = ...,
            seed: int | None = ...,
        ) -> decoders.DemAwareDecoder:
            """Build Relay BP from a detector error model.

            Args:
                dem: Detector error model text; check-matrix dimensions are derived from it.
                error_rate: Uniform probability per original DEM error line, before merging
                    identical detector and observable sets. A group of k lines receives the
                    k-fold independent XOR of this rate.
                    None keeps each line's DEM probability, merged the same way.
                    Endpoint mechanisms are handled exactly; empty reduced support
                    and fired dead detectors raise ValueError (see DemAwareDecoder).
                alpha: Min-sum scaling factor; tuning can improve accuracy at negligible runtime cost.
                seed: Makes relay sampling reproducible without increasing its runtime bound.
            """
            ...

        def decode(self, syndrome: list[int]) -> decoders.BpResult:
            """Decode a syndrome vector.

            Args:
                syndrome: Syndrome vector (length = number of checks).

            Returns:
                BpResult with decoding, convergence status, and iteration count.
            """
            ...

        def decode_batch(self, detection_events: bytes, num_shots: int) -> bytes:
            """Decode sequentially with the GIL released.

            Input is num_shots * check_count row-major 0/1 bytes, e.g.
            numpy_array.astype(numpy.uint8).tobytes(). Output contains
            num_shots * bit_count row-major correction bytes.
            Invalid length or non-binary entries raise ValueError.
            """
            ...

        @property
        def check_count(self) -> int:
            """Number of checks (rows in check matrix)."""
            ...

        @property
        def bit_count(self) -> int:
            """Number of bits (columns in check matrix)."""
            ...

        def __repr__(self) -> str: ...

    class MinSumBpBuilder:
        """Builder for min-sum BP decoder.

        Configures and constructs a MinSumBpDecoder for qLDPC codes. Standard
        min-sum belief propagation -- simpler and faster than RelayBpDecoder
        for codes where plain BP converges.

        Args:
            check_matrix: Parity check matrix as list of lists.
            error_priors: Prior error probabilities for each bit.

        Example:
            >>> from pecos_rslib.decoders import MinSumBpBuilder
            >>> H = [[1, 1, 0], [0, 1, 1]]
            >>> decoder = MinSumBpBuilder(H, [0.003, 0.003, 0.003]).max_iter(100).build()
            >>> result = decoder.decode([1, 0])
            >>> result.converged
            True
        """

        def __init__(self, check_matrix: list[list[int]], error_priors: list[float]) -> None: ...
        def max_iter(self, val: int) -> decoders.MinSumBpBuilder:
            """Set maximum BP iterations (default: 200)."""
            ...

        def alpha(self, val: float | None) -> decoders.MinSumBpBuilder:
            """Set min-sum scaling factor (None = unit scaling; 0.0 = dynamic scaling)."""
            ...

        def gamma0(self, val: float | None) -> decoders.MinSumBpBuilder:
            """Set memory strength (None = plain min-sum without memory)."""
            ...

        def build(self) -> decoders.MinSumBpDecoder:
            """Build the min-sum BP decoder."""
            ...

        def __repr__(self) -> str: ...

    class MinSumBpDecoder:
        """Min-sum BP decoder for qLDPC codes.

        Created via ``MinSumBpBuilder(...).build()``.
        """

        @staticmethod
        def from_dem(
            dem: str,
            *,
            error_rate: float | None = ...,
            max_iter: int | None = ...,
            alpha: float | None = ...,
        ) -> decoders.DemAwareDecoder:
            """Build min-sum BP from a detector error model.

            Args:
                dem: Detector error model text; check-matrix dimensions are derived from it.
                error_rate: Uniform probability per original DEM error line, before merging
                    identical detector and observable sets. A group of k lines receives the
                    k-fold independent XOR of this rate.
                    None keeps each line's DEM probability, merged the same way.
                    Endpoint mechanisms are handled exactly; empty reduced support
                    and fired dead detectors raise ValueError (see DemAwareDecoder).
                max_iter: BP iteration cap; larger values may improve convergence but increase runtime.
                alpha: Min-sum scaling factor; tuning can improve accuracy at negligible runtime cost.
            """
            ...

        def decode(self, syndrome: list[int]) -> decoders.BpResult:
            """Decode a syndrome vector.

            Args:
                syndrome: Syndrome vector (length = number of checks).

            Returns:
                BpResult with decoding, convergence status, and iteration count.
            """
            ...

        def decode_batch(self, detection_events: bytes, num_shots: int) -> bytes:
            """Decode sequentially with the GIL released.

            Input is num_shots * check_count row-major 0/1 bytes, e.g.
            numpy_array.astype(numpy.uint8).tobytes(). Output contains
            num_shots * bit_count row-major correction bytes.
            Invalid length or non-binary entries raise ValueError.
            """
            ...

        @property
        def check_count(self) -> int:
            """Number of checks (rows in check matrix)."""
            ...

        @property
        def bit_count(self) -> int:
            """Number of bits (columns in check matrix)."""
            ...

        def __repr__(self) -> str: ...

# =============================================================================
# Utilities
# =============================================================================
def adjust_tableau_string(tableau: str) -> str:
    """Adjust tableau string format."""
    ...

# =============================================================================
# Version
# =============================================================================
__version__: str

class ScheduledIdleZ:
    """Checked idle-Z profile for mandatory scheduled transport."""

def scheduled_idle_z(
    qubits: int,
    *,
    linear: float = 0.0,
    sine: float = 0.0,
    coherent: float = 0.0,
) -> ScheduledIdleZ: ...

class ScheduledEventBatch:
    """Read-only original native batch supplied to a scheduled adapter."""

    def to_bytes(self) -> bytes:
        """Owned checked v7 message containing this one batch; may raise ValueError."""
        ...

    @property
    def runtime_shot_id(self) -> int: ...
    @property
    def batch_index(self) -> int: ...
    @property
    def start_nanos(self) -> int: ...
    @property
    def duration_nanos(self) -> int: ...
    @property
    def operations(self) -> list[Gate | tuple[int, bytes]]: ...
    @property
    def measurements(self) -> list[tuple[int, int, int]]:
        """(operation position, native ID, program ID); program IDs may repeat."""
        ...

class ScheduledCrosstalk:
    """Ordered spectator exposure returned alongside gates by a batch adapter.

    Creates no physical busy time and no program-visible measurement. IDs must be
    distinct; the profile capacity is checked at admission.
    """

    @staticmethod
    def local(victims: Sequence[int]) -> ScheduledCrosstalk:
        """Explicit potential victims in sampling order; unprepared/leaked are skipped."""
        ...

    @staticmethod
    def global_excluding(exclusions: Sequence[int]) -> ScheduledCrosstalk:
        """Prepared logical qubits except these IDs, in the general model's order."""
        ...

class _ScheduledBatchAdapter(Protocol):
    """Structural callback protocol; not a runtime extension class."""

    def validate(self, batch: ScheduledEventBatch) -> None: ...
    def translate(
        self,
        batch: ScheduledEventBatch,
    ) -> list[Gate] | list[ScheduledCrosstalk] | list[Gate | ScheduledCrosstalk]:
        """Return a list; homogeneous and mixed lists are all accepted."""
        ...

class ScheduledEventIdleZ:
    """Checked v7 profile returned by scheduled_event_idle_z()."""

    ...

def scheduled_event_idle_z(
    qubits: int,
    adapter_factory: Callable[[tuple[int, int, int]], _ScheduledBatchAdapter],
    *,
    linear: float = 0.0,
    sine: float = 0.0,
    coherent: float = 0.0,
) -> ScheduledEventIdleZ: ...

class ScheduledIdleNoise:
    """Checked local idle-noise profile for mandatory scheduled transport."""

def scheduled_idle_noise(
    qubits: int,
    *,
    linear: float = 0.0,
    linear_model: dict[str, float] | None = None,
    sine: float = 0.0,
    sine_model: dict[str, float] | None = None,
    coherent: float = 0.0,
    coherent_model: dict[str, float] | None = None,
) -> ScheduledIdleNoise: ...
def scheduled_measurement_crosstalk(
    profile: ScheduledIdleZ | ScheduledIdleNoise | ScheduledLocalNoise,
    model: dict[str, float],
    *,
    local_probability: float = 0.0,
    global_probability: float = 0.0,
) -> ScheduledIdleNoise:
    """Opt into explicit measurement exposures, retaining idle/local settings.

    model maps 0/1 transitions (for example "0->1" or "1->L") to weights, using
    GeneralNoiseModel validation. No exposures are inserted automatically; wrap
    the result with scheduled_event_idle_noise(profile, adapter_factory).

    Accrued idle noise runs at the next physical operation, after the exposure.
    Non-Z idle channels can change output distributions under this ordering even
    with symmetric transitions. Z/RZ channels need not preserve seeded paths:
    exposure leakage can suppress later idle-noise RNG draws.
    """
    ...

class ScheduledEventIdleNoise:
    """Checked v7 local idle-noise profile with a per-shot batch adapter."""

def scheduled_event_idle_noise(
    profile: ScheduledIdleNoise,
    adapter_factory: Callable[[tuple[int, int, int]], _ScheduledBatchAdapter],
) -> ScheduledEventIdleNoise: ...
def scheduled_native_adapter(
    profile: ScheduledIdleZ | ScheduledIdleNoise | ScheduledLocalNoise,
    library_path: str | os.PathLike[str],
    *,
    config: bytes | None = None,
) -> ScheduledEventIdleNoise:
    """Attach an experimental native normalizer from an explicitly trusted library.

    The library must implement pecos_scheduled_adapter.h and obey its ownership,
    threading and no-unwind contract. Native code is not sandboxed. Config bytes
    are copied; None is equivalent to empty bytes. Only checked scheduled profiles
    are accepted. Use with QIS/HUGR on the engines stack without operation tracing.
    This uses the existing MonteCarlo/noise/quantum path with no per-batch Python
    callbacks. It does not enable the Python worker-context optimization implicitly.
    """
    ...

class ScheduledLocalNoise:
    """Checked gate Pauli/emission/seepage, preparation and readout faults."""

def scheduled_local_noise(
    idle: ScheduledIdleNoise,
    *,
    p1: float = 0.0,
    p2: float = 0.0,
    prep: float = 0.0,
    meas0: float = 0.0,
    meas1: float = 0.0,
    prep_leak_ratio: float = 0.0,
    prep_crosstalk: float = 0.0,
    p2_pauli_model: dict[str, float] | None = None,
    p2_angle_params: tuple[float, float, float, float] | None = None,
    p2_angle_power: float | None = None,
    p1_emission_ratio: float = 0.0,
    p1_emission_model: dict[str, float] | None = None,
    p1_seepage_prob: float = 0.0,
    p2_emission_ratio: float = 0.0,
    p2_emission_model: dict[str, float] | None = None,
    p2_seepage_prob: float = 0.0,
) -> ScheduledLocalNoise:
    """Configure preparation leakage and optional ordered two-qubit Pauli weights.

    prep_crosstalk collapses each other prepared qubit in Z on preparation,
    independently of prep. Internal results are discarded, and spectators retain
    their original whole idle intervals. Defaults to zero.
    prep_leak_ratio is conditional on a preparation fault. p2_pauli_model maps
    nonidentity I/X/Y/Z pairs to finite nonnegative weights summing to one.
    Optional angle coefficients (a, b, c, d) and a positive exponent scale p2
    using signed principal angles; combined event probabilities must stay in [0, 1].
    Emission ratios select gate-replacing faults. Models map X/Y/Z/L (one qubit)
    or ordered I/X/Y/Z/L pairs except II (two qubits) to normalized weights.
    Seepage is conditional on emission for an already leaked operand.
    All ratios/probabilities and distributions are checked even when disabled.
    """
    ...

class ScheduledEventLocalNoise:
    """Checked v7 local faults with a per-shot batch adapter."""

def scheduled_event_local_noise(
    profile: ScheduledLocalNoise,
    adapter_factory: Callable[[tuple[int, int, int]], _ScheduledBatchAdapter],
) -> ScheduledEventLocalNoise: ...
def validate_phir_qop(
    name: str,
    args_json: str,
    angles: Sequence[float] | None,
    registers: Sequence[tuple[str, int]],
) -> None:
    """Validate a quantum operation with the native PHIR rules."""
    ...

def validate_phir_result_counts(args: int, returns: int) -> None:
    """Require equal, nonzero Result argument and destination counts."""
    ...

def validate_phir_classical_inputs(program_json: str) -> None:
    """Validate Result JSON references and boolean declaration sizes."""

def validate_phir_result_reference(reference_json: str, field: str) -> tuple[str, int | None]:
    """Decode a Result reference with shared diagnostics."""

def validate_phir_classical_declaration(name: str, data_type: str, size: int) -> None:
    """Validate classical register type and size using native storage rules."""
