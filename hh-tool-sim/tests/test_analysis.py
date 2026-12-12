"""present(): a summary in, factual sentences out. One test per branch, plus one real run per mode."""

import pytest

from sim.analysis import present, sig, summarise
from sim.hh import simulate
from sim.schema import CurrentClamp, HHCell, VoltageClamp

ICLAMP = CurrentClamp(kind="iclamp")


def window(start, end, spikes=0, rate=None, isi=None, peak=-65.0):
    return {"window_ms": [start, end], "spikes": spikes, "mean_rate_hz": rate,
            "mean_isi_ms": isi, "peak_V_mV": peak}


def sentences(before=None, during=None, after=None):
    """present() on a hand-written current clamp summary (silent unless a window is given)."""
    summary = {
        "before_pulse": before or window(0, 100),
        "during_pulse": during or window(100, 200),
        "after_pulse": after or window(200, 450),
        "V_just_before_pulse_mV": -64.996,
        "V_at_end_mV": -64.996,
    }
    return present(summary, ICLAMP)


@pytest.mark.parametrize("w, count", [
    (window(100, 200), "no spikes"),
    (window(100, 200, spikes=1, rate=10.0), "1 spike"),  # no rate from a single spike
    (window(100, 200, spikes=2, rate=20.0, isi=12.345), "2 spikes (20 Hz, mean interval 12.3 ms)"),
])
def test_spike_count(w, count):
    assert f"During the pulse (100 to 200 ms): {count}; maximum voltage -65 mV." in sentences(during=w)


def test_no_time_before_pulse_vs_silent_baseline():
    missing = sentences(before=window(0, 0, peak=None))
    assert "There is no time before the pulse: it starts at 0 ms." in missing
    assert not any(s.startswith("Before the pulse") or "just before" in s for s in missing)

    silent = sentences()
    assert ("Before the pulse (0 to 100 ms, no injected current): no spikes; maximum voltage -65 mV; "
            "voltage just before the pulse -65 mV.") in silent
    assert not any("no time before" in s for s in silent)


def test_no_time_after_pulse_vs_silent_after():
    missing = sentences(after=window(450, 450, peak=None))
    assert "There is no time after the pulse: it lasts until the end of the simulation." in missing
    assert not any(s.startswith("After the pulse") for s in missing)

    silent = sentences()
    assert "After the pulse (200 to 450 ms, no injected current): no spikes; maximum voltage -65 mV." in silent
    assert not any("no time after" in s for s in silent)


def test_no_voltage_before_pulse_when_baseline_has_spikes():
    out = sentences(before=window(0, 100, spikes=5, rate=50.0, isi=19.38, peak=43.32))
    assert ("Before the pulse (0 to 100 ms, no injected current): 5 spikes (50 Hz, mean interval 19.4 ms); "
            "maximum voltage 43.3 mV.") in out
    assert not any("just before" in s for s in out)


def test_window_without_samples_has_no_maximum():
    assert "During the pulse (100 to 200 ms): no spikes." in sentences(during=window(100, 200, peak=None))


def test_sig():
    assert [sig(x) for x in (-0.0, 120.0, 14.685, -1340.09, 2332.96)] == ["0", "120", "14.7", "-1340", "2330"]


def test_vclamp_step_cut_off():
    summary = {"peak_inward_uA_cm2": -1340.0, "peak_outward_uA_cm2": 2330.0,
               "steady_state_I_K": 2330.0, "mean_V_during_step": 9.79}
    cut = present(summary, VoltageClamp(kind="vclamp", vc_duration=100))  # t_n is 50
    assert "Step from 10 to 50 ms: target 10 mV, mean voltage during the step 9.79 mV." in cut
    assert "The step was cut off by the end of the simulation; it was set to end at 110 ms." in cut
    assert not any("cut off" in s for s in present(summary, VoltageClamp(kind="vclamp")))


def test_default_current_clamp_run():
    out = present(summarise(simulate(HHCell(), ICLAMP), ICLAMP), ICLAMP)
    assert out == [
        "A spike is an upward crossing of 0 mV.",
        "Before the pulse (0 to 100 ms, no injected current): no spikes; maximum voltage -65 mV; "
        "voltage just before the pulse -65 mV.",
        "During the pulse (100 to 200 ms): 7 spikes (70 Hz, mean interval 14.7 ms); maximum voltage 40.3 mV.",
        "After the pulse (200 to 450 ms, no injected current): no spikes; maximum voltage -62.1 mV.",
        "Voltage at the end of the simulation: -65 mV.",
    ]


def test_default_voltage_clamp_run():
    protocol = VoltageClamp(kind="vclamp")
    out = present(summarise(simulate(HHCell(), protocol), protocol), protocol)
    assert out == [
        "Negative current is inward, positive is outward.",
        "Step from 10 to 40 ms: target 10 mV, mean voltage during the step 9.79 mV.",
        "Minimum sodium current during the step: -1340 uA/cm^2.",
        "Maximum potassium current during the step: 2330 uA/cm^2; at the end of the step: 2330 uA/cm^2.",
    ]
