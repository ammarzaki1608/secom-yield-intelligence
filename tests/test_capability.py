import numpy as np
import pytest

from secom.capability import capability, proxy_spec_limits


def test_known_answer():
    values = np.array([10, 12, 11, 15, 14])
    result = capability(values, lsl=6, usl=18)

    assert result["cp"] == pytest.approx(1.13, abs=0.01)
    assert result["cpk"] == pytest.approx(1.05, abs=0.01)
    assert result["pp"] == pytest.approx(0.96, abs=0.01)
    assert result["ppk"] == pytest.approx(0.90, abs=0.01)


def test_uses_nearer_wall_on_lower_side():
    """Mean 12.4 sits close to the lower spec of 12, so the lower side must decide Cpk."""
    values = np.array([10, 12, 11, 15, 14])
    result = capability(values, lsl=12, usl=30)

    assert result["cpk"] == pytest.approx(0.08, abs=0.01)


def test_centred_process_has_cpk_equal_cp():
    values = np.array([10, 14, 10, 14])   # mean is exactly 12
    result = capability(values, lsl=6, usl=18)   # choose limits centred on 12

    assert result["cpk"] == pytest.approx(result["cp"])


def test_raises_if_limits_are_the_wrong_way_round():
    values = np.array([10, 12, 11, 15, 14])

    with pytest.raises(ValueError):
        capability(values, lsl=18, usl=6)


def test_proxy_limits_known_answer():
    reference = np.array([10, 12, 11, 15, 14])
    limits = proxy_spec_limits(reference)          # default k=4

    assert limits["lsl"] == pytest.approx(4.10, abs=0.01)
    assert limits["usl"] == pytest.approx(20.70, abs=0.01)


def test_proxy_limits_use_k():
    reference = np.array([10, 12, 11, 15, 14])
    limits = proxy_spec_limits(reference, k=3)

    assert limits["lsl"] == pytest.approx(6.18, abs=0.01)
    assert limits["usl"] == pytest.approx(18.62, abs=0.01)


def test_pp_on_own_reference_is_k_over_3():
    """Circular check: limits from the reference give Pp = k / 3 on that same reference."""
    reference = np.array([10, 12, 11, 15, 14])
    limits = proxy_spec_limits(reference, k=4)
    result = capability(reference, limits["lsl"], limits["usl"])

    assert result["pp"] == pytest.approx(4/3)