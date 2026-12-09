"""Key metrics measured from a Trace output.

summarise() picks the current clamp or voltage clamp summary from the protocol kind.

COMPUTED METRICS:
- Metrics are computed PER window (before the pulse, during the pulse, after the pulse/input?)
- Spikes: Spike count
- Mean rate (Hz): Average number of spikes (!not sure what's the right measure, spikes/second or what i have)
- Mean isi: Average time between spikes 
- Peak V (mV): Peak voltage 

"""

import numpy as np

from sim.hh import Trace
from sim.schema import CurrentClamp, ReportedOutcome, VoltageClamp


def spike_times(trace: Trace, threshold: float = 0.0) -> np.ndarray:
    """DEFINITION OF A SPIKE: Times (ms) where V crosses `threshold` upward."""
    up = (trace.V[:-1] < threshold) & (trace.V[1:] >= threshold)
    return trace.t[1:][up]


# TODO (short pulses, low priority): a very brief pulse ends before its spike (1 ms pulse at
# 100 ms -> spike at ~102.3 ms), so the spike is counted in after_pulse. Ideas:
#   1. report mean_rate_hz only for 2+ spikes (one spike / window length depends on t_n, not the cell)
#   2. report the time of the first spike after the pulse starts
#   3. system prompt (ask.py): one spike just after a brief pulse was triggered by it
def _compute_in_window(trace: Trace, times: np.ndarray, window_start: float, window_end: float) -> dict:
    """Spike count, mean rate, mean interspike interval and peak V for window_start <= t < window_end (ms)."""
    in_window = times[(times >= window_start) & (times < window_end)]
    n = len(in_window)
    length = window_end - window_start
    V = trace.V[(trace.t >= window_start) & (trace.t < window_end)]
    return {
        "window_ms": [window_start, window_end],
        "spikes": n,
        "mean_rate_hz": n /(length / 1000.0) if length > 0 else None,
        # Average time between spikes in this window; needs at least 2 spikes.
        "mean_isi_ms": float(np.diff(in_window).mean()) if n >= 2 else None,
        # Empty window: pulse starts at t = 0, or ends at t_n.
        "peak_V_mV": float(V.max()) if V.size else None,
    }


def summarise_iclamp(trace: Trace, protocol: CurrentClamp) -> dict:
    """Split the run into before / during / after the pulse, so spikes the pulse caused
    can be told apart from spikes that happened without it."""
    start, end = protocol.I_inj_delay, protocol.I_inj_delay + protocol.I_inj_duration
    times = spike_times(trace)
    before = trace.t < start
    return {
        "before_pulse": _compute_in_window(trace, times, 0.0, start),
        "during_pulse": _compute_in_window(trace, times, start, end),
        "after_pulse": _compute_in_window(trace, times, end, protocol.t_n),
        # Only a resting potential if there were no spikes before the pulse; otherwise it
        # is wherever V happened to be in its spike cycle. None if the pulse starts at t = 0.
        "V_just_before_pulse_mV": float(trace.V[before][-1]) if before.any() else None,
        "V_at_end_mV": float(trace.V[-1]),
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

def summarise(trace: Trace, protocol) -> dict:
    """Picks which summariser to call, current or voltage clamp?"""
    if protocol.kind == "iclamp":
        return summarise_iclamp(trace, protocol)
    return summarise_vclamp(trace, protocol)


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
