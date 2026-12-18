# Copyright 2026 The PECOS Developers
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under
# the License.

"""Shared dtype resolution and native ingestion contracts."""

import collections.abc
import struct
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import pecos as pc
from pecos_rslib import Array, dtypes, num

APIS = (
    "pc.array",
    "Array",
    "pc.asarray-list",
    "pc.asarray-array",
    "num.array",
    "num.asarray-list",
    "num.asarray-array",
    "zeros",
    "ones",
    "arange",
    "astype",
)


def construct(api: str, dtype: Any) -> Array:
    if api == "astype":
        return pc.array([1]).astype(dtype=dtype)
    if api in ("zeros", "ones", "arange"):
        return getattr(num, api)(1, dtype=dtype)
    if api == "Array":
        return Array([1], dtype=dtype)
    module = pc if api.startswith("pc.") else num
    name = api.split(".")[1].split("-")[0]
    data = pc.array([1]) if api.endswith("-array") else [1]
    return getattr(module, name)(data, dtype=dtype)


SPELLINGS = []
for long_name, short, scalar, builtin in (
    ("uint8", "u8", pc.u8, None),
    ("int8", "i8", pc.i8, None),
    ("int64", "i64", pc.i64, int),
    ("float64", "f64", pc.f64, float),
    ("complex128", "complex128", pc.complex128, complex),
    ("complex64", "complex64", pc.complex64, None),
    ("bool", "bool", pc.bool_, bool),
):
    values = [
        getattr(dtypes, long_name),
        short,
        long_name,
        scalar,
        np.dtype(long_name),
        getattr(np, long_name),
        long_name.upper(),
    ]
    if builtin is not None:
        values.append(builtin)
    SPELLINGS.extend(pytest.param(value, long_name, id=f"{long_name}-{index}") for index, value in enumerate(values))


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize(("spelling", "expected"), SPELLINGS)
def test_dtype_crossing(api: str, spelling: Any, expected: str) -> None:
    assert construct(api, spelling).dtype == getattr(dtypes, expected)


TYPESTRINGS = {
    "i1": "int8",
    "i2": "int16",
    "i4": "int32",
    "u1": "uint8",
    "u2": "uint16",
    "u4": "uint32",
    "f4": "float32",
    "f8": "float64",
    "c8": "complex64",
    "c16": "complex128",
    "b1": "bool",
}


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize(("code", "hint"), TYPESTRINGS.items())
@pytest.mark.parametrize("prefix", ["", "<", ">", "=", "|"])
def test_rejected_typestring(api: str, code: str, hint: str, prefix: str) -> None:
    with pytest.raises(ValueError, match=f"use '{hint}'"):
        construct(api, prefix + code)


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("value", ["not-a-dtype", object, str, pc.angle64, np.dtype("O"), np.float16])
def test_unknown_dtype(api: str, value: Any) -> None:
    with pytest.raises(ValueError, match="unsupported dtype: .*Supported:"):
        construct(api, value)


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("value", [42, object()])
def test_wrong_dtype_kind(api: str, value: Any) -> None:
    with pytest.raises(TypeError, match="unsupported dtype: .*Supported:"):
        construct(api, value)


def run_without_numpy(code: str) -> list[str]:
    code = 'import sys; sys.modules["numpy"] = None\n' + code
    result = subprocess.run(  # noqa: S603 - fixed test program
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


def test_without_numpy() -> None:
    code = """import pecos as pc
from pecos_rslib import num
for a in (pc.asarray([1, 2]), pc.asarray([[1.5]]), num.array([True]), num.array(5)):
    print(a.tolist(), a.dtype.numpy_str())
print(num.sum([1, 2]))
for value in (num.sum([[1, 2], [3, 4]], axis=0),
              num.power([[1, 2], [3, 4]], 2),
              num.power([[1.5, 2.5]], 2),
              num.where_array([[True, False]], [[1, 2]], [[3, 4]])):
    a = pc.asarray(value)
    print(a.tolist(), a.dtype.numpy_str())
"""
    assert run_without_numpy(code) == [
        "[1, 2] int64",
        "[[1.5]] float64",
        "[True] bool",
        "5 int64",
        "3",
        "[4, 6] int64",
        "[[1.0, 4.0], [9.0, 16.0]] float64",
        "[[2.25, 6.25]] float64",
        "[[1.0, 4.0]] float64",
    ]


@pytest.mark.parametrize("constructor", [pc.array, Array, num.array, num.asarray])
@pytest.mark.parametrize(
    "data",
    [
        [],
        [[]],
        [np.float32(1)],
        [np.bool_(True)],
        [np.complex64(1j)],
        [np.array([1, 2]), [3, 4]],
        [pc.array([1, 2]), [3, 4]],
        [1, 2**63],
        [2**70],
    ],
)
def test_native_inference(constructor: Any, data: Any) -> None:
    expected = np.array(data)
    if expected.dtype.kind in "fc":
        expected = expected.astype("complex128" if expected.dtype.kind == "c" else "float64")
    if isinstance(data, list) and all(isinstance(x, int) for x in data) and data == [1, 2**63]:
        expected = np.array(data, dtype="uint64")
    if expected.dtype.kind == "O":
        expected = expected.astype("float64")
    actual = constructor(data)
    assert actual.dtype == expected.dtype
    assert actual.tolist() == expected.tolist()


@pytest.mark.parametrize("constructor", [pc.array, Array, num.array, num.asarray])
@pytest.mark.parametrize("data", [[[1], [2, 3]], [[1], 2], [[], [1]]])
def test_ragged(constructor: Any, data: Any) -> None:
    with pytest.raises(ValueError, match="inhomogeneous shape"):
        constructor(data)


@pytest.mark.parametrize(
    ("spelling", "expected"),
    [
        ("double", dtypes.float64),
        ("float", dtypes.float64),
        ("long", dtypes.int64),
        ("int", dtypes.int64),
        ("complex", dtypes.complex128),
        ("bool_", dtypes.bool),
    ],
)
@pytest.mark.parametrize("api", APIS)
def test_extra_aliases(api: str, spelling: str, expected: Any) -> None:
    assert construct(api, spelling).dtype == expected


def test_comparison_and_subtyping() -> None:
    assert dtypes.u8 != "u8"
    assert dtypes.u8 == pc.u8
    assert dtypes.u8 == np.dtype("uint8")
    assert dtypes.u8 != object()
    assert dtypes.u8 != np.float16
    assert num.issubdtype(pc.u8, num.integer)
    assert num.issubdtype(num.integer, num.integer)
    assert not num.issubdtype(num.integer, pc.u8)
    assert num.issubdtype(np.dtype("uint8"), "u8")
    with pytest.raises(ValueError, match="use 'uint8'"):
        num.issubdtype("u1", num.integer)


@pytest.mark.parametrize("spelling", [None, pc.u8, "u8", np.dtype("uint8"), np.uint8])
def test_asarray_identity(spelling: Any) -> None:
    source = pc.array([1], dtype=dtypes.u8)
    assert num.asarray(source, dtype=spelling) is source
    assert pc.asarray(source, dtype=spelling) is source
    assert num.array(source, dtype=spelling) is not source
    for constructor in (num.asarray, pc.asarray):
        converted = constructor(source, dtype="float64")
        assert converted is not source
        assert converted.dtype == dtypes.float64
        assert converted.tolist() == [1.0]


@pytest.mark.parametrize("value", [1, 1.5, 1j, True, np.int8(1), np.float32(1.5), np.complex64(1j), np.bool_(True)])
def test_scalar_boundary(value: Any) -> None:
    result = num.array(value)
    assert result.shape == ()
    assert result.tolist() == value
    if isinstance(value, (int, float, complex, bool)) and not isinstance(value, np.generic):
        with pytest.raises(TypeError, match="Input must be"):
            pc.array(value)


@pytest.mark.parametrize("api", ["zeros", "ones", "arange"])
@pytest.mark.parametrize("dtype", [dtypes.pauli, dtypes.paulistring])
def test_resolved_but_unsupported(api: str, dtype: Any) -> None:
    name = "pauli" if dtype == dtypes.pauli else "paulistring"
    with pytest.raises(TypeError, match=rf"{api}\(\) does not support dtype {name}\. Supported:") as error:
        construct(api, dtype)
    assert "'pauli'" not in str(error.value).split("Supported:")[1]


@pytest.mark.parametrize("constructor", [pc.array, Array, num.array, num.asarray])
@pytest.mark.parametrize("embedded", [np.array([1, 128]), pc.array([1, 128])])
def test_embedded_arrays_keep_range_checks(constructor: Any, embedded: Any) -> None:
    with pytest.raises(OverflowError, match="value 128 is out of range for int8"):
        constructor([embedded], dtype="i8")


def test_dtype_resolution_order() -> None:
    class Named:
        name = "uint8"

    class BadName:
        name = 8

    class NamedType:
        name = "uint8"

    assert pc.array([1], dtype=Named()).dtype == dtypes.u8
    with pytest.raises(TypeError, match="unsupported dtype:"):
        pc.array([1], dtype=BadName())
    with pytest.raises(ValueError, match="NamedType"):
        pc.array([1], dtype=NamedType)


def test_complex_runtime_aliases() -> None:
    from pecos.typing import Complex, Inexact

    assert pc.complex64 == dtypes.complex64
    assert isinstance(pc.complex128(1j), Complex)
    assert isinstance(pc.f64(1), Inexact)
    assert not isinstance(1, Complex)


@pytest.mark.parametrize("data", [[2**63, 1.5], [2**63, 1j], [1.5, 2**63], [1j, 2**63]])
@pytest.mark.parametrize("constructor", [pc.array, Array, num.array, num.asarray])
def test_unsigned_promotion_keeps_values(constructor: Any, data: Any) -> None:
    expected = np.array(data)
    actual = constructor(data)
    assert actual.dtype == expected.dtype
    assert actual.tolist() == expected.tolist()


@pytest.mark.parametrize("constructor", [pc.array, Array, num.array, num.asarray])
def test_embedded_interface_provider(constructor: Any) -> None:
    class Buffer:
        def __init__(self) -> None:
            self.owner = np.array([1.5, 2.5], dtype=np.float32)
            self.__array_interface__ = self.owner.__array_interface__

    result = constructor([Buffer(), [3, 4]])
    assert result.dtype == dtypes.float64
    assert result.tolist() == [[1.5, 2.5], [3.0, 4.0]]


@pytest.mark.parametrize("data", [[[1, 2], [3, 4]], [[1.5, 2.5], [3.5, 4.5]]])
def test_power_nested_list_return_type(data: Any) -> None:
    result = num.power(data, 2)
    assert type(result).__name__ == "F64ArrayView"
    assert pc.asarray(result).dtype == dtypes.float64
    assert pc.asarray(result).tolist() == np.power(data, 2).tolist()


def test_where_condition_requires_bool() -> None:
    with pytest.raises(TypeError, match="condition must have bool dtype, got int64"):
        num.where_array([[1, 0]], [[1, 2]], [[3, 4]])


@pytest.mark.parametrize(
    "expression",
    [
        "pc.array(value)",
        "Array(value)",
        "num.array(value)",
        "num.asarray(value)",
        "num.sum(value)",
        "num.sum(value, axis=0)",
        "num.power(value, 2)",
        "num.where_array(True, value, 0)",
    ],
)
@pytest.mark.parametrize("kind", ["cycle", "deep"])
def test_nesting_limit_in_subprocess(expression: str, kind: str) -> None:
    code = f"""import resource
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
import pecos as pc
from pecos_rslib import Array, num
value = [] if {kind!r} == "cycle" else 1
if {kind!r} == "cycle":
    value.append(value)
else:
    for _ in range(3000):
        value = [value]
try:
    {expression}
except ValueError as error:
    assert "64" in str(error) and "dimension" in str(error), str(error)
    print("bounded")
else:
    raise AssertionError("expected nesting limit")
"""
    assert run_without_numpy(code) == ["bounded"]


@pytest.mark.parametrize("constructor", [pc.array, Array, num.array, num.asarray])
def test_nesting_limit_boundary(constructor: Any) -> None:
    value: Any = 1
    for _ in range(64):
        value = [value]
    result = constructor(value)
    assert result.shape == (1,) * 64
    with pytest.raises(ValueError, match="64.*dimension|dimension.*64"):
        constructor([value])
    with pytest.raises(ValueError, match="64.*dimension|dimension.*64"):
        constructor([result])


@pytest.mark.parametrize(
    "source",
    [
        lambda: [1j],
        lambda: [[1 + 2j]],
        lambda: np.array([1j], dtype="complex64"),
        lambda: pc.array([1j]),
        lambda: pc.complex128(1j),
        lambda: [pc.complex128(1j)],
    ],
)
@pytest.mark.parametrize("operation", ["power", "where-x", "where-y", "power-exponent"])
def test_float_only_paths_reject_complex(source: Any, operation: str) -> None:
    value = source()
    name = "power" if operation.startswith("power") else "where_array"
    calls = {
        "power": lambda: num.power(value, 2),
        "where-x": lambda: num.where_array(True, value, [3]),
        "where-y": lambda: num.where_array(True, [3], value),
        "power-exponent": lambda: num.power(2, value),
    }
    with pytest.raises(TypeError, match=rf"{name}\(\) does not support complex dtype complex(64|128)"):
        calls[operation]()


@pytest.mark.parametrize("constructor", [pc.array, Array, num.array, num.asarray])
@pytest.mark.parametrize("value", [np.float16(1.5), np.longdouble(1.5)])
def test_unstored_numpy_scalar_widths(constructor: Any, value: Any) -> None:
    result = constructor([value])
    assert result.dtype == dtypes.float64
    assert result.tolist() == [1.5]


@pytest.mark.parametrize("constructor", [pc.array, Array, num.array, num.asarray])
def test_numpy_bytes_element_keeps_sequence_behavior(constructor: Any) -> None:
    result = constructor([np.bytes_(b"a")])
    assert result.dtype == dtypes.int64
    assert result.tolist() == [[97]]


@pytest.mark.parametrize("factory", [pc.array, np.array])
def test_embedded_buffers_do_not_materialize_python_objects(factory: Any) -> None:
    import tracemalloc

    source = factory(list(range(10000)))
    tracemalloc.start()
    try:
        result = pc.array([source])
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result.shape == (1, 10000)
    assert peak < 100000, f"embedded buffer allocated {peak} bytes of Python objects"


def test_interface_shape_does_not_read_buffer() -> None:
    class ShapeOnly:
        @property
        def __array_interface__(self) -> dict[str, Any]:
            # No data: metadata must detect raggedness without accessing a buffer.
            return {"shape": (2,), "typestr": "<i8"}

    with pytest.raises(ValueError, match="inhomogeneous shape"):
        pc.array([ShapeOnly(), [1, 2, 3]])


@pytest.mark.parametrize("constructor", [pc.array, Array, num.array, num.asarray])
@pytest.mark.parametrize("data", [[-1, 2**63], [2**63, -1], [[-1], [2**63]], [[2**63], [-1]]])
def test_mixed_signed_unsigned_infers_float(constructor: Any, data: Any) -> None:
    result = constructor(data)
    assert result.dtype == dtypes.float64
    assert result.tolist() == np.array(data, dtype="float64").tolist()
    for dtype in ("int64", "uint64"):
        with pytest.raises(OverflowError, match="out of range"):
            constructor(data, dtype=dtype)


@pytest.mark.parametrize("data", [[[1, 2], [3, 4]], [np.array([1, 2])], [pc.array([1, 2]), [3, 4]]])
def test_sum_nested_without_axis(data: Any) -> None:
    assert num.sum(data) == np.sum(np.array(data))


@pytest.mark.parametrize("constructor", [num.array, num.asarray, pc.asarray])
@pytest.mark.parametrize(
    "value", [pc.f64(1.5), pc.f32(1.5), pc.i8(7), pc.u64(2**63), pc.complex128(1j), np.float16(1.5), np.longdouble(1.5)]
)
def test_scalar_entry_points_use_element_conversion(constructor: Any, value: Any) -> None:
    expected = pc.array([value])
    result = constructor(value)
    assert result.shape == ()
    assert result.dtype == expected.dtype
    assert result.tolist() == expected.tolist()[0]


@pytest.mark.parametrize("api", APIS)
def test_dtype_name_property_error_propagates(api: str) -> None:
    class Broken:
        @property
        def name(self) -> str:
            raise RuntimeError("broken dtype name")

    with pytest.raises(RuntimeError, match="broken dtype name"):
        construct(api, Broken())


@pytest.mark.parametrize("api", APIS)
def test_dtype_type_nonstring_name_has_resolver_error(api: str) -> None:
    class Meta(type):
        def __getattribute__(cls, name: str) -> Any:
            if name == "__name__":
                return 8
            return super().__getattribute__(name)

    class Bad(metaclass=Meta):
        pass

    with pytest.raises(TypeError, match="unsupported dtype: .*Supported:"):
        construct(api, Bad)


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("prefix", ["", "<", ">", "=", "|"])
@pytest.mark.parametrize("code", ["f2", "f16", "c32"])
def test_unstored_typestring_has_no_hint(api: str, prefix: str, code: str) -> None:
    with pytest.raises(ValueError, match="unsupported dtype: .*Supported:") as error:
        construct(api, prefix + code)
    assert "use '" not in str(error.value)


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("prefix", ["<", ">", "=", "|"])
@pytest.mark.parametrize(("code", "hint"), [("i8", "int64"), ("u8", "uint64")])
def test_prefixed_integer_typestring_hint(api: str, prefix: str, code: str, hint: str) -> None:
    with pytest.raises(ValueError, match=f"use '{hint}'"):
        construct(api, prefix + code)


@pytest.mark.parametrize("factory", [pc.array, np.array])
@pytest.mark.parametrize(
    "source_dtype",
    [
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float32",
        "float64",
        "complex64",
        "complex128",
    ],
)
@pytest.mark.parametrize("target_dtype", [None, "float64", "complex128", "int8"])
def test_native_embedded_buffer_matches_scalar_ingestion(
    factory: Any, source_dtype: str, target_dtype: str | None
) -> None:
    values = [1j, 2j] if source_dtype.startswith("complex") else [1, 2]
    source = factory(values, dtype=source_dtype)
    scalars = source.tolist()
    try:
        expected = pc.array([scalars], dtype=target_dtype)
    except (TypeError, OverflowError) as error:
        with pytest.raises(type(error), match="convert|integer|range|float"):
            pc.array([source], dtype=target_dtype)
    else:
        actual = pc.array([source], dtype=target_dtype)
        assert actual.dtype == expected.dtype
        assert actual.tolist() == expected.tolist()


@pytest.mark.parametrize("factory", [pc.array, np.array])
@pytest.mark.parametrize("reverse", [False, True])
def test_native_embedded_buffers_promote_signed_and_unsigned(factory: Any, reverse: bool) -> None:
    rows = [factory([-1], dtype="int64"), factory([2**63], dtype="uint64")]
    if reverse:
        rows.reverse()
    result = pc.array(rows)
    assert result.dtype == dtypes.float64
    assert result.tolist() == [[float(row[0])] for row in rows]


BUILTIN_INGEST_DTYPES = [None, "f64", "i64", "bool", "u8", "f32", "u64"]


def nested_tuple_oracle(data: Any) -> Any:
    if isinstance(data, (list, tuple)):
        return tuple(nested_tuple_oracle(item) for item in data)
    return data


def assert_ingest_values_identical(actual: Any, expected: Any) -> None:
    assert type(actual) is type(expected)
    if isinstance(expected, list):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected, strict=True):
            assert_ingest_values_identical(actual_item, expected_item)
    elif isinstance(expected, float):
        # Equality alone misses signed zero and rejects NaNs. Compare all bits,
        # including NaN payloads, rather than using approximate float equality.
        assert struct.pack("=d", actual) == struct.pack("=d", expected)
    else:
        assert actual == expected


def assert_list_ingestion_matches_tuples(data: Any, dtype: str | None) -> None:
    try:
        expected = pc.array(nested_tuple_oracle(data), dtype=dtype)
    except (TypeError, ValueError, OverflowError) as error:
        with pytest.raises(type(error)) as actual_error:
            pc.array(data, dtype=dtype)
        expected_error = (type(error), str(error))
        observed_error = (type(actual_error.value), str(actual_error.value))
    else:
        actual = pc.array(data, dtype=dtype)
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert_ingest_values_identical(actual.tolist(), expected.tolist())
        return
    assert observed_error == expected_error


@pytest.mark.parametrize("dtype", BUILTIN_INGEST_DTYPES)
@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize(
    "values",
    [
        pytest.param([1.25, -0.0, 0.0, -2.5], id="floats"),
        pytest.param([float("nan"), float("inf"), -float("inf"), -0.0], id="nonfinite"),
        pytest.param(
            [
                struct.unpack("=d", struct.pack("=Q", 0x7FF8000000000042))[0],
                -0.0,
                1.0,
                2.0,
            ],
            id="nan-payload",
        ),
        pytest.param([-(2**63), -(2**63) + 1, 2**63 - 2, 2**63 - 1], id="i64-bounds"),
        pytest.param([0, 1, 254, 255], id="small-ints"),
        pytest.param([2**63, 2**64 - 1, 2**63 + 1, 2**64 - 2], id="u64-all-rows"),
        pytest.param([0, 2**63 - 1, 2**63, 2**64 - 1], id="u64-promotion"),
        pytest.param([2**63, 2**64 - 1, 0, 2**63 - 1], id="u64-then-small"),
        pytest.param([-1, -2, 2**63, 2**64 - 1], id="signed-unsigned-cross-row"),
        pytest.param([2**63, 2**64 - 1, -1, -2], id="unsigned-signed-cross-row"),
        pytest.param([1, 2, 2**64, 2**70], id="above-u64"),
        pytest.param([1, 2, -(2**63) - 1, -(2**70)], id="below-i64"),
        pytest.param([True, False, False, True], id="bools"),
        pytest.param([1.0, 2.0, 3, 4], id="float-int"),
        pytest.param([1, 2, 3.5, -0.0], id="int-float"),
        pytest.param([1, 2, True, False], id="int-bool"),
        pytest.param([True, False, 1, 2], id="bool-int"),
    ],
)
def test_builtin_list_tuple_oracle(values: list[Any], depth: int, dtype: str | None) -> None:
    data = values
    if depth >= 2:
        data = [values[:2], values[2:]]
    if depth == 3:
        data = [[[item] for item in row] for row in data]
    assert_list_ingestion_matches_tuples(data, dtype)


@pytest.mark.parametrize("dtype", BUILTIN_INGEST_DTYPES)
@pytest.mark.parametrize(
    "data",
    [
        pytest.param([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], id="non-square"),
        pytest.param([[1.0, 2.0], [3.0]], id="ragged"),
        pytest.param([[1.0], [[2.0]]], id="ragged-depth"),
        pytest.param([[[1.0], [2.0]], [[3.0, 4.0], [5.0, 6.0]]], id="ragged-deep"),
        pytest.param([[1.0], []], id="empty-last-row"),
        pytest.param([[], [1.0]], id="empty-first-row"),
        pytest.param([[], []], id="empty-rows"),
        pytest.param([[]], id="single-empty-row"),
        pytest.param([], id="empty"),
        pytest.param([[1.0, 2.0], (3.0, 4.0)], id="tuple-row"),
        pytest.param([[1.0, 2.0], range(3, 5)], id="range-row"),
        pytest.param([[1.0, 2.0], np.array([3.0, 4.0])], id="numpy-row"),
        pytest.param([[1.0, 2.0], pc.array([3.0, 4.0])], id="array-row"),
        pytest.param([[1.0], [np.float64(2.0)]], id="numpy-scalar"),
        pytest.param([[[1.0]], [2.0]], id="deeper-first-row"),
        pytest.param([[1.0], 2.0], id="scalar-row"),
    ],
)
def test_builtin_list_structure_tuple_oracle(data: Any, dtype: str | None) -> None:
    assert_list_ingestion_matches_tuples(data, dtype)


@pytest.mark.parametrize("dtype", BUILTIN_INGEST_DTYPES)
@pytest.mark.parametrize("depth", [64, 65])
@pytest.mark.parametrize("value", [1.5, 2**63, True])
def test_builtin_list_depth_tuple_oracle(value: Any, depth: int, dtype: str | None) -> None:
    for _ in range(depth):
        value = [value]
    assert_list_ingestion_matches_tuples(value, dtype)


@pytest.mark.parametrize("dtype", BUILTIN_INGEST_DTYPES)
def test_builtin_list_decline_has_no_scalar_side_effects(dtype: str | None) -> None:
    class Scalar(int):
        calls = 0

        def __index__(self) -> int:
            self.calls += 1
            return 7

        def __float__(self) -> float:
            self.calls += 1
            return 7.0

    actual_scalar = Scalar(7)
    expected_scalar = Scalar(7)
    actual = pc.array([[1, 2], [3, actual_scalar]], dtype=dtype)
    expected = pc.array(((1, 2), (3, expected_scalar)), dtype=dtype)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert_ingest_values_identical(actual.tolist(), expected.tolist())
    assert actual_scalar.calls == expected_scalar.calls


@pytest.mark.parametrize("dtype", BUILTIN_INGEST_DTYPES)
def test_builtin_list_declines_list_subclass(dtype: str | None) -> None:
    class Row(list):
        def __getitem__(self, index: Any) -> Any:
            raise ValueError("list subclass sequence protocol")

    for data in (Row([1.0]), [[1.0], Row([2.0])]):
        with pytest.raises(ValueError, match="^list subclass sequence protocol$"):
            pc.array(data, dtype=dtype)


@pytest.mark.parametrize("dtype", BUILTIN_INGEST_DTYPES)
def test_builtin_list_decline_has_no_row_protocol_side_effects(dtype: str | None) -> None:
    class CountingRow(collections.abc.Sequence):
        def __init__(self, values: list[Any]) -> None:
            self.values = values
            self.calls = 0

        def __len__(self) -> int:
            self.calls += 1
            return len(self.values)

        def __getitem__(self, index: int) -> Any:
            self.calls += 1
            return self.values[index]

    def ingest(outer: type) -> tuple[Any, int]:
        row = CountingRow([3.0, 4.0])
        try:
            result: Any = pc.array(outer([[1.0, 2.0], row]), dtype=dtype)
            observed: Any = (result.dtype, result.shape, result.tolist())
        except (TypeError, ValueError, OverflowError) as error:
            observed = (type(error), str(error))
        return observed, row.calls

    observed = ingest(list)
    assert observed == ingest(tuple)
    assert observed[1] > 0, "the general path reads the row through its sequence protocol"


@pytest.mark.performance
@pytest.mark.parametrize(
    ("leaf", "dtype"),
    [
        ("float", None),
        ("float", "f64"),
        ("int", None),
        ("int", "i64"),
        ("int", "u64"),
        ("bool", None),
        ("bool", "bool"),
    ],
)
def test_nested_builtin_lists_ingest_at_typed_loop_cost(leaf: str, dtype: str | None) -> None:
    """Rectangular nested builtin lists stay on the single-pass typed fast path.

    The reference is the standard library's typed copy of the same flat list, so
    the bound does not depend on any pecos ingestion path. The typed fast path
    runs well below it; the general per-element path costs several times more.
    """
    import array
    import time

    count = 100000
    flat: list[Any]
    if leaf == "float":
        flat, typecode = [float(i) for i in range(count)], "d"
    elif leaf == "int":
        flat, typecode = list(range(count)), "q"
    else:
        flat, typecode = [bool(i % 2) for i in range(count)], "b"
    nested = [flat[i : i + 1000] for i in range(0, count, 1000)]

    def elapsed(build: Any) -> float:
        samples = []
        for _ in range(5):
            start = time.process_time()
            build()
            samples.append(time.process_time() - start)
        return min(samples)

    assert pc.array(nested, dtype=dtype).size == count
    reference = elapsed(lambda: array.array(typecode, flat))
    assert elapsed(lambda: pc.array(nested, dtype=dtype)) < 1.5 * reference


@pytest.mark.performance
@pytest.mark.parametrize("dtype", [None, "f64"])
def test_nested_builtin_ingestion_cost(dtype: str | None) -> None:
    import time

    flat = [float(i) for i in range(100000)]
    nested = [flat[i : i + 1000] for i in range(0, len(flat), 1000)]

    def elapsed(data: Any, target: str | None) -> float:
        samples = []
        for _ in range(3):
            start = time.process_time()
            result = pc.array(data, dtype=target)
            samples.append(time.process_time() - start)
            assert result.size == len(flat)
        return min(samples)

    baseline = elapsed(flat, None)
    assert elapsed(nested, dtype) < 8 * baseline


def test_scalar_interface_read_once_per_pass() -> None:
    class Scalar(int):
        reads = 0

        @property
        def __array_interface__(self) -> dict[str, Any]:
            self.reads += 1
            return {"shape": (), "typestr": "<i8"}

    value = Scalar(7)
    assert pc.array([value]).tolist() == [7]
    # At most one interface read per ingestion pass (shape, then flatten).
    assert value.reads <= 2


def test_pecos_complex_element_inference() -> None:
    result = pc.array([pc.complex128(1j)])
    assert result.dtype == dtypes.complex128
    assert result.tolist() == [1j]


@pytest.mark.parametrize(("dtype", "values"), [(np.float16, [1.5]), (object, [1, 2]), (object, [pc.Pauli.X])])
def test_embedded_unstored_dtype_uses_elements(dtype: Any, values: Any) -> None:
    embedded = np.array(values, dtype=dtype)
    expected = pc.array([values])
    actual = pc.array([embedded])
    assert actual.dtype == expected.dtype
    assert actual.tolist() == expected.tolist()


def test_embedded_object_invalid_element_error() -> None:
    with pytest.raises(TypeError, match="Cannot extract numeric value from object"):
        pc.array([np.array([object()], dtype=object)])


@pytest.mark.parametrize(
    "source",
    [
        lambda: [[]],
        lambda: [],
        lambda: np.zeros((1, 0)),
        lambda: pc.array([], dtype="f64"),
        lambda: pc.array([], dtype="f32"),
    ],
)
def test_sum_empty_positive_zero(source: Any) -> None:
    import math

    result = num.sum(source())
    assert result == 0
    assert math.copysign(1, result) == 1


@pytest.mark.parametrize("values", [[1, 2**63], [True, False], [1.0, 2.0], [pc.complex128(1j)]])
def test_sum_independent_of_nesting(values: Any) -> None:
    flat = num.sum(values)
    nested = num.sum([values])
    assert flat == nested
    assert type(flat) is type(nested)


def test_embedded_float_integer_error_matches_scalar() -> None:
    with pytest.raises(TypeError) as scalar:
        pc.array([[1.5]], dtype="i64")
    with pytest.raises(TypeError) as embedded:
        pc.array([np.array([1.5])], dtype="i64")
    assert str(embedded.value) == str(scalar.value)


@pytest.mark.parametrize(
    ("value", "exception"), [([object()], TypeError), ([pc.Pauli.X], TypeError), ([[1], [2, 3]], ValueError)]
)
def test_math_conversion_errors_have_function_context(value: Any, exception: type[Exception]) -> None:
    with pytest.raises(exception) as error:
        num.power(value, 2)
    assert str(error.value).startswith("power() cannot convert input: ")
    assert f"{exception.__name__}:" not in str(error.value)


@pytest.mark.parametrize("second_shape", [(4,), (1, 2)])
def test_embedded_interface_shape_change_rejected(second_shape: tuple[int, ...]) -> None:
    class Changing:
        def __init__(self) -> None:
            self.owner = np.arange(4, dtype=float)
            self.reads = 0

        @property
        def __array_interface__(self) -> dict[str, Any]:
            self.reads += 1
            interface = dict(self.owner.__array_interface__)
            interface["shape"] = (2, 2) if self.reads == 1 else second_shape
            return interface

    with pytest.raises(ValueError, match="inhomogeneous shape"):
        pc.array([Changing()])


@pytest.mark.parametrize("dtype", ["f32", "f64"])
def test_sum_empty_axis_positive_zero(dtype: str) -> None:
    import math

    values = pc.array([[]], dtype=dtype)
    result = num.asarray(num.sum(values, axis=1)).tolist()
    assert result == [0.0]
    assert math.copysign(1, result[0]) == 1


@pytest.mark.parametrize("dtype", ["float64", "bool", "int64"])
@pytest.mark.parametrize("value", [1 - 2j, complex(-0.0, -2.0)])
def test_embedded_complex_conversion_error_matches_scalar(dtype: str, value: complex) -> None:
    with pytest.raises(TypeError) as scalar:
        pc.array([[value]], dtype=dtype)
    with pytest.raises(TypeError) as embedded:
        pc.array([np.array([value])], dtype=dtype)
    assert str(embedded.value) == str(scalar.value)
    assert dtype in str(embedded.value)
    assert repr(value) in str(embedded.value)


def test_embedded_pauli_error_names_real_target() -> None:
    with pytest.raises(TypeError, match="float64"):
        pc.array([pc.array([pc.Pauli.X])], dtype="f64")


@pytest.mark.parametrize("exception", [TypeError, ValueError, OverflowError, LookupError, KeyError])
def test_math_context_preserves_shared_exception(exception: type[Exception]) -> None:
    from collections.abc import Sequence

    shared = exception("shared")

    class Broken(Sequence):
        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: Any) -> Any:
            raise shared

    for _ in range(2):
        with pytest.raises(exception) as raised:
            num.power(Broken(), 2)
        if exception in (TypeError, ValueError, OverflowError):
            assert raised.value is not shared
            assert raised.value.__cause__ is shared
            assert raised.value.args == (f"power() cannot convert input: {shared!s}",)
        else:
            assert raised.value is shared
            assert raised.value.__cause__ is None
        assert shared.args == ("shared",)


def test_math_context_preserves_unconstructible_exception() -> None:
    from collections.abc import Sequence

    class PairError(Exception):
        def __init__(self, first: str, second: str) -> None:
            super().__init__(first, second)

    shared = PairError("first", "second")

    class Broken(Sequence):
        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: Any) -> Any:
            raise shared

    with pytest.raises(PairError) as raised:
        num.power(Broken(), 2)
    assert raised.value is shared
    assert shared.args == ("first", "second")


@pytest.mark.parametrize("factory", [list, np.array, pc.array])
def test_embedded_object_array_sequence_items(factory: Any) -> None:
    obj = np.empty(2, dtype=object)
    obj[0], obj[1] = factory([1, 2]), factory([3, 4])
    result = pc.array([obj])
    assert result.shape == (1, 2, 2)
    assert result.tolist() == [[[1, 2], [3, 4]]]


def test_embedded_object_array_ragged_items() -> None:
    obj = np.empty(2, dtype=object)
    obj[0], obj[1] = [1, 2], [3]
    with pytest.raises(ValueError, match="inhomogeneous shape"):
        pc.array([obj])


def test_unsupported_nonsequence_buffer_error() -> None:
    class Buf:
        @property
        def __array_interface__(self) -> dict[str, Any]:
            return {"shape": (2,), "typestr": "<f2"}

    with pytest.raises(TypeError, match="Unsupported dtype: <f2"):
        pc.array([Buf()])


@pytest.mark.parametrize("factory", [list, np.array, pc.array])
@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("values", [[2**62, 2**62], [-(2**63), -1], [2**64 - 1, 1]])
def test_sum_checked_integer_overflow(factory: Any, axis: int | None, values: list[int]) -> None:
    dtype = "uint64" if values[0] > 2**63 else "int64"
    nested = [[value] for value in values] if axis == 0 else [values]
    data = nested if axis is not None else values
    source = factory(data) if factory is list else factory(data, dtype=dtype)
    with pytest.raises(OverflowError, match=rf"sum\(\).*{dtype}"):
        num.sum(source, axis=axis)


@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "bool"])
@pytest.mark.parametrize("factory", [np.array, pc.array])
def test_sum_integer_dtypes_keep_promotion(dtype: str, factory: Any) -> None:
    value = np.iinfo(dtype).max if dtype not in {"int64", "uint64", "bool"} else 1
    source = factory([[value, value]], dtype=dtype)
    assert num.sum(source) == 2 * value
    assert num.asarray(num.sum(source, axis=1)).tolist() == [2 * value]


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("factory", [np.array, pc.array])
@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize("axis", [None, 0, 1])
def test_sum_inexact_zero_sign(dtype: str, factory: Any, count: int, axis: int | None) -> None:
    import math

    value = complex(-0.0, -0.0) if dtype.startswith("complex") else -0.0
    data = [[value] for _ in range(count)] if axis == 0 else [[value] * count]
    if axis == 0 and count == 0:
        source = factory([[]], dtype=dtype).reshape((0, 1))
    else:
        source = factory(data, dtype=dtype)
    result = num.sum(source, axis=axis)
    if axis is not None:
        result = num.asarray(result).tolist()[0]
    expected_sign = -1 if count else 1
    assert math.copysign(1, result.real) == expected_sign
    if dtype.startswith("complex"):
        assert math.copysign(1, result.imag) == expected_sign


@pytest.mark.parametrize("values", [[-0.0], [-0.0, -0.0], []])
def test_sum_python_float_zero_sign(values: list[float]) -> None:
    import math

    assert math.copysign(1, num.sum(values)) == (-1 if values else 1)


@pytest.mark.parametrize("factory", [list, np.array, pc.array])
@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("values", [[2**62, 2**62, -(2**62)], [2**63 - 1, 1, -1], [-(2**63), -1, 1]])
def test_sum_signed_cancellation(factory: Any, axis: int | None, values: list[int]) -> None:
    expected = sum(values)
    data = values if axis is None else ([[value] for value in values] if axis == 0 else [values])
    source = factory(data) if factory is list else factory(data, dtype="int64")
    result = num.sum(source, axis=axis)
    if axis is None:
        assert result == expected
        assert isinstance(result, int)
    else:
        assert num.asarray(result).tolist() == [expected]


@pytest.mark.parametrize("operation", ["power", "where_array"])
@pytest.mark.parametrize(
    "kind",
    ["exit", "interrupt", "stop", "os", "custom", "type_subclass", "value_subclass", "overflow_subclass", "custom_str"],
)
def test_math_context_propagates_other_exceptions_unchanged(operation: str, kind: str) -> None:
    from collections.abc import Sequence

    class CodeError(Exception):
        def __init__(self, code: int) -> None:
            self.code = code
            super().__init__(code)

    class CustomStr(TypeError):
        def __str__(self) -> str:
            return "custom message"

    errors = {
        "exit": SystemExit(2),
        "interrupt": KeyboardInterrupt(),
        "stop": StopIteration(3),
        "os": FileNotFoundError(2, "missing", "input.dat"),
        "custom": CodeError(7),
        "type_subclass": type("TypeSubclass", (TypeError,), {})("original"),
        "value_subclass": type("ValueSubclass", (ValueError,), {})("original"),
        "overflow_subclass": type("OverflowSubclass", (OverflowError,), {})("original"),
        "custom_str": CustomStr("original"),
    }
    shared = errors[kind]
    original_args = shared.args
    original_fields = {name: getattr(shared, name, None) for name in ("code", "value", "errno", "filename")}

    class Broken(Sequence):
        calls = 0

        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: Any) -> Any:
            self.calls += 1
            raise shared

    source = Broken()
    calls = {
        "power": lambda: num.power(source, 2),
        "where_array": lambda: num.where_array(True, source, [0]),
    }
    for _ in range(2):
        with pytest.raises(type(shared)) as raised:
            calls[operation]()
        assert raised.value is shared
        assert shared.args == original_args
        assert shared.__cause__ is None
        assert {name: getattr(shared, name, None) for name in original_fields} == original_fields
    assert source.calls >= 2


@pytest.mark.parametrize("dtype", ["pauli", "paulistring"])
def test_embedded_pauli_target_error_matches_scalar(dtype: str) -> None:
    with pytest.raises(TypeError) as scalar:
        pc.array([[1.5]], dtype=dtype)
    with pytest.raises(TypeError) as embedded:
        pc.array([np.array([1.5])], dtype=dtype)
    assert str(scalar.value) == str(embedded.value)
    assert f"value 1.5 of type float cannot be converted to {dtype}" in str(scalar.value)
