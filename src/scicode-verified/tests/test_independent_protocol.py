"""Ordinary numeric protocol regression tests; host tests do not attest UID separation."""
from pathlib import Path
import sys
import pytest
import numpy as np

TEMPLATE = Path(__file__).resolve().parents[1] / "src/scicode_verified/task-template/tests"
sys.path.insert(0, str(TEMPLATE))
from scv_worker import encode, decode, Unsupported
from scv_independent import Worker, CandidateError

def test_value_codec_roundtrip():
    x = (np.arange(6, dtype=np.float64).reshape(2, 3), np.complex128(2+3j), {"x": (1, False)})
    a, b, c = decode(encode(x))
    np.testing.assert_array_equal(a, x[0])
    assert b == x[1] and c == x[2]
    with pytest.raises(Unsupported):
        encode(object())

def test_ordinary_rpc_reference_and_wrong_value():
    worker = TEMPLATE / "scv_worker.py"
    with Worker("def f(x): return x * 2", worker_path=str(worker), drop_privileges=False) as w:
        np.testing.assert_array_equal(w.proxy("f")(np.array([1,2])), [2,4])
    with Worker("def f(x): return x", worker_path=str(worker), drop_privileges=False) as w:
        assert not np.array_equal(w.proxy("f")(np.array([1,2])), [2,4])
    with Worker("x = 1", worker_path=str(worker), drop_privileges=False) as w:
        with pytest.raises(CandidateError):
            w.proxy("f")(1)

def test_symbol_is_data_not_executable_expression():
    import sympy
    assert decode(encode(sympy.Symbol("x"))) == sympy.Symbol("x")
    with pytest.raises(Unsupported):
        encode(sympy.Symbol("x") + 1)
