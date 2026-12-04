"""Tunable limits and defaults for typed (LLM) requests.

The limits are PROVISIONAL PROJECT CHOICES, not literature values. They catch
unit mistakes and runaway requests; change them here if a real case needs it.

Model units and HH cell / voltage-clamp defaults live in schema.py, and equation
constants in hh.py, so each number has one source.
"""

# --- Limits (enforced by schema.py validators) ------------------------------

# uA/cm^2. The HH spike threshold is ~2-7 uA/cm^2 and the tutorial uses 10, so
# 1000 is already extreme; larger values are almost certainly a unit mistake.
MAX_ABS_I_INJ = 1000.0

# mV. Applies to reversal potentials (and, in phase B, voltage-clamp targets).
# Physiological values are within about +/-150 mV.
MAX_ABS_VOLTAGE = 200.0

# mS/cm^2. Squid gmax_Na is 120; above 1000 is likely S/m^2 vs mS/cm^2 confusion.
MAX_CONDUCTANCE = 1000.0

# ms. Pulse durations of 0 and 0.001 ms crashed the solver; 0.01 ms ran.
MIN_PULSE_DURATION = 0.01

# Samples (t_n / delta_t). Keeps run time and memory bounded (~2e6 x 9 arrays).
MAX_SAMPLES = 2_000_000


# --- Defaults for typed requests (filled in request.build, not in the schema,
# so incomplete paper JSON files still fail validation) -----------------------

# Current clamp: tutorial values. amplitude uA/cm^2, delay ms, duration ms.
ICLAMP_DEFAULTS = {"I_inj_amplitude": 10.0, "I_inj_delay": 50.0, "I_inj_duration": 100.0}

# ms of simulation after the pulse/step ends, used when t_n is not given:
# t_n = delay + duration + tail. 50 ms shows the return to rest after a current
# pulse; 10 ms with the vclamp defaults (10 + 30 + 10) gives the existing t_n of 50.
T_N_TAIL = {"iclamp": 50.0, "vclamp": 10.0}
