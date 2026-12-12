"""Sanity limits on cell and protocol values (boundary values pass, just beyond fails),
and unit conversion of the values the model passes.

Limits are imported from sim.schema so the tests follow any change there.
"""

import pytest
from pydantic import ValidationError

from sim.schema import (
    MAX_ABS_I_INJ, MAX_ABS_VOLTAGE, MAX_CONDUCTANCE, MAX_SAMPLES, MIN_PULSE_DURATION,
    CurrentClamp, HHCell, UnitError, to_canonical,
)


def iclamp(**overrides):
    return CurrentClamp(kind="iclamp", **overrides)


def test_amplitude_limit():
    iclamp(I_inj_amplitude=MAX_ABS_I_INJ)
    iclamp(I_inj_amplitude=-MAX_ABS_I_INJ)
    with pytest.raises(ValidationError):
        iclamp(I_inj_amplitude=MAX_ABS_I_INJ + 1)


def test_conductance_limit():
    HHCell(gmax_Na=MAX_CONDUCTANCE)
    with pytest.raises(ValidationError):
        HHCell(gmax_Na=MAX_CONDUCTANCE + 1)


@pytest.mark.parametrize("field", ["E_Na", "E_K", "E_L"])
def test_reversal_potential_limit(field):
    HHCell(**{field: MAX_ABS_VOLTAGE})
    HHCell(**{field: -MAX_ABS_VOLTAGE})
    with pytest.raises(ValidationError):
        HHCell(**{field: MAX_ABS_VOLTAGE + 1})


def test_min_pulse_duration():
    iclamp(I_inj_duration=MIN_PULSE_DURATION)
    with pytest.raises(ValidationError):
        iclamp(I_inj_duration=MIN_PULSE_DURATION / 10)


def test_pulse_must_fit():
    iclamp(I_inj_delay=100, I_inj_duration=100, t_n=200)  # ends exactly at t_n
    with pytest.raises(ValidationError, match="pulse ends"):
        iclamp(I_inj_delay=100, I_inj_duration=101, t_n=200)


def test_max_samples():
    iclamp(t_n=MAX_SAMPLES, delta_t=1.0)
    with pytest.raises(ValidationError, match="samples"):
        iclamp(t_n=MAX_SAMPLES + 1, delta_t=1.0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_rejected(bad):
    with pytest.raises(ValidationError):
        HHCell(gmax_K=bad)
    with pytest.raises(ValidationError):
        iclamp(I_inj_amplitude=bad)


def test_unit_error_uses_plain_name():
    with pytest.raises(UnitError) as e:
        to_canonical("I_inj_amplitude", "2 nA")
    assert str(e.value).startswith("pulse amplitude:")
    assert "I_inj" not in str(e.value)


def test_conversion_note():
    # Leading space as the model sometimes sends it: no double space in the note.
    assert to_canonical("I_inj_duration", " 2 s") == (2000.0, "2000 ms (given as 2 s)")
    assert to_canonical("I_inj_duration", "20 ms") == (20.0, None)  # no conversion, no note


@pytest.mark.parametrize("bad", ["1,5 ms", "1,500 ms"])
def test_comma_rejected(bad):
    with pytest.raises(UnitError, match="comma"):
        to_canonical("I_inj_duration", bad)
