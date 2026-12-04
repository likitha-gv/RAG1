"""What we *measure* from a Trace.

Summarisers are chosen by protocol kind via SUMMARISERS, the same way run.py
chooses a simulator by model type. A new protocol adds one entry here.
"""

import numpy as np

from sim.hh import Trace
from sim.schema import CurrentClamp, ReportedOutcome, VoltageClamp


def spike_times(trace: Trace, threshold: float = 0.0) -> np.ndarray:
    """Times (ms) where V crosses `threshold` upward."""
    up = (trace.V[:-1] < threshold) & (trace.V[1:] >= threshold)
    return trace.t[1:][up]


def count_spikes(trace: Trace, threshold: float = 0.0) -> int:
    return len(spike_times(trace, threshold))


def _spikes_in_window(times: np.ndarray, start: float, end: float) -> dict:
    """Spike count and rate for spikes at start <= t < end (ms)."""
    n = int(np.count_nonzero((times >= start) & (times < end)))
    length = end - start
    return {
        "window_ms": [start, end],
        "spikes": n,
        "rate_hz": n / (length / 1000.0) if length > 0 else None,
    }


def summarise_iclamp(trace: Trace, protocol: CurrentClamp) -> dict:
    """Split the run into before / during / after the pulse, so spikes the pulse caused
    can be told apart from spikes that happened without it."""
    start, end = protocol.I_inj_delay, protocol.I_inj_delay + protocol.I_inj_duration
    times = spike_times(trace)
    before = trace.t < start
    return {
        "before_pulse": _spikes_in_window(times, 0.0, start),
        "during_pulse": _spikes_in_window(times, start, end),
        "after_pulse": _spikes_in_window(times, end, protocol.t_n),
        # Only a resting potential if there were no spikes before the pulse; otherwise it
        # is wherever V happened to be in its spike cycle. None if the pulse starts at t = 0.
        "V_just_before_pulse_mV": float(trace.V[before][-1]) if before.any() else None,
        "V_at_end_mV": float(trace.V[-1]),
        "peak_V_mV": float(trace.V.max()),
    }


def summarise_vclamp(trace: Trace, protocol: VoltageClamp) -> dict:
    step = (trace.t >= protocol.vc_delay) & (trace.t <= protocol.vc_delay + protocol.vc_duration)
    return {
        "peak_inward_uA_cm2": float(trace.I_Na[step].min()),
        "peak_outward_uA_cm2": float(trace.I_K[step].max()),
        "steady_state_I_K": float(trace.I_K[step][-1]),
        # Should be near protocol.vc_testVoltage if the clamp held.
        "mean_V_during_step": float(trace.V[step].mean()),
    }


SUMMARISERS = {"iclamp": summarise_iclamp, "vclamp": summarise_vclamp}


def summarise(trace: Trace, protocol) -> dict:
    return SUMMARISERS[protocol.kind](trace, protocol)


def compare(summary: dict, reported_outcomes: list[ReportedOutcome]) -> list[dict]:
    """Simulated vs reported value for each reported outcome."""
    rows = []
    for outcome in reported_outcomes:
        reported = outcome.value.value
        simulated = summary.get(outcome.measure)  # None if this protocol doesn't produce it
        abs_diff = None if simulated is None else abs(simulated - reported)
        rel_diff = None if abs_diff is None or reported == 0 else abs_diff / abs(reported)
        rows.append({
            "measure": outcome.measure,
            "condition": outcome.condition,
            "unit": outcome.value.unit,
            "simulated": simulated,
            "reported": reported,
            "abs_diff": abs_diff,
            "rel_diff": rel_diff,
        })
    return rows
