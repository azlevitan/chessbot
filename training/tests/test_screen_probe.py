"""The extra raw-logit envelope is confined to diagnostic synthetic sevens."""
from copy import deepcopy

import numpy as np
import pytest

from onnx_parity import compare_outputs
from screen_probe import check_batch


def outputs(n):
    policy = np.zeros((n, 4168), dtype=np.float64)
    policy[:, 0] = 1.
    return [policy, np.zeros((n, 3), dtype=np.float64)]


def test_opposite_rounding_supported_only_for_synthetic_seven():
    for n in (1, 7, 32):
        high = outputs(n)
        a, b = deepcopy(high), deepcopy(high)
        a[0][0, 1], b[0][0, 1] = -.00015, .00015
        with pytest.raises(ValueError, match="raw parity"):
            compare_outputs(a, b)
        with pytest.raises(ValueError):
            check_batch(a, high, b, np.ones_like(a[0], dtype=bool), n)
        if n == 7:
            metrics = check_batch(a, high, b, None, n)
            assert not metrics["torch_vs_onnx"]["gate_pass"]
        else:
            with pytest.raises(ValueError):
                check_batch(a, high, b, None, n)


@pytest.mark.parametrize("issue", ["both_wrong", "probability", "flip", "nan", "shape"])
def test_reject_dangerous_errors(issue):
    high = outputs(7)
    a, b = deepcopy(high), deepcopy(high)
    if issue == "both_wrong":
        a[0][0, 1] = b[0][0, 1] = .00021
    elif issue == "probability":
        b[1][0, 0] = .00009
    elif issue == "flip":
        high[0][:, 0] = a[0][:, 0] = b[0][:, 0] = 0
        b[0][0, 1] = 1e-8
    elif issue == "nan":
        b[1][0, 2] = np.nan
    else:
        b[0] = b[0][:, :17]
    with pytest.raises(ValueError):
        check_batch(a, high, b, None, 7)
