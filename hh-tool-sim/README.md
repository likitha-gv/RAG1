# HH simulator

Simulates a classic Hodgkin-Huxley cell from a paper-extraction JSON file. Needs `numpy`, `scipy`, `pydantic` (v2). Run from `hh-tool-sim/`:

```
python -m sim.run papers/hh1952_iclamp.json     # current clamp
python -m sim.run papers/hh1952_vclamp.json     # voltage clamp
python -m sim.run papers/hh1952_iclamp.json --no-plot   # JSON only, no plot window
python -m pytest tests                          # tests
```

Prints the cell and protocol used, any defaulted parameters, a summary and a comparison with reported outcomes, then opens a plot with the tutorial's five default panels (injected current, gating variables, conductance densities, ionic currents, membrane voltage; close the window to exit). Needs `matplotlib` for the plot and for the tests (the reference file imports it). To compare with the tutorial, run `python reference/HodgkinHuxley.py` (see its `-vclamp` and `-nogui` flags).

## Natural-language requests (stage 2)

```
python -m sim.ask      # interactive chat
```

Needs Ollama running with `qwen3:4b-instruct` pulled, and `langchain-ollama`. Type a request, e.g. "inject 5 uA/cm^2 for 20 ms" or "step the voltage to 0 mV". Commands: `reset` clears the conversation, `quit` exits.

The model has one tool, `run_hh_simulation`, with a `mode` argument: `iclamp` (inject current, record voltage) or `vclamp` (hold voltage, record currents). For each request the model either answers in text (e.g. to ask about a unit) or calls the tool. When it calls the tool, the output shows:

1. the tool call, with the arguments the model passed;
2. the result from Python: values set by the user, defaulted fields, the cell and protocol used, and a summary;
3. the model's short explanation of the result.

Each simulation also saves a trace plot to `outputs/` (git-ignored), named by date, time and mode (e.g. `2026-12-04_143012_iclamp.png`), and opens it in Preview. The plot title lists the values the user set. Opening uses the macOS `open` command; on other systems the plot is still saved, but `open` needs replacing (`xdg-open` on Linux, `os.startfile` on Windows).

- **Parameters:** the cell always uses the HH 1952 squid-axon values. Anything the user doesn't state takes the defaults in `sim/schema.py` (`HHCell`, `CurrentClamp`, `VoltageClamp`). Parameters from specific papers are not supported yet.
- **Units:** the tool takes current in uA/cm^2, times in ms, conductances in mS/cm^2 and voltages in mV. These are per cm^2 of membrane, so a total current (nA) or conductance (nS) can't be converted without the cell's membrane area.
- **Memory:** the conversation is kept for the whole session, so follow-ups work. The context window is set to 8192 tokens (`num_ctx` in `sim/ask.py`; Ollama's default on a 16 GB machine is 4096), which is about 10 simulations. When the conversation outgrows it, Ollama silently drops the oldest messages, including the system prompt, so the model stops following its rules. If that happens, type `reset`.
