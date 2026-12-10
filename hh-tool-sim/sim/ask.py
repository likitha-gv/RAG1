"""Chat loop (stage 3): the LLM can call one tool, run_hh_simulation.

Each cell and protocol value comes from the user, else the named paper (papers/*.json),
else the HH 1952 squid-axon defaults in schema.py.

Usage (from hh-tool-sim/, Ollama running):  python -m sim.ask
"""

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from sim.analysis import summarise
from sim.hh import simulate
from sim.plot import plot
from sim.schema import CurrentClamp, HHCell, VoltageClamp, UNITS, UnitError, to_canonical


LLM_MODEL = "qwen3:4b-instruct"  # non-thinking; see root CLAUDE.md
PAPER_DIR = Path(__file__).resolve().parent.parent / "papers"  # hh-tool-sim/papers/
PAPERS = sorted(p.stem for p in PAPER_DIR.glob("*.json"))  # names the model may pass as `paper`
PLOT_DIR = Path(__file__).resolve().parent.parent / "outputs"  # hh-tool-sim/outputs/
T_N_TAIL = 50.0  # ms simulated after a pulse that would not otherwise fit (project choice)

SYSTEM_PROMPT = f"""You help a researcher run Hodgkin-Huxley simulations.
- When they ask for a simulation, call run_hh_simulation.
- Available papers: {', '.join(PAPERS)}. If the user names one, set the paper argument to that name.
- Pass only values the user stated. Leave everything else out. The tool fills in unstated values itself, so never ask the user for them, and never guess or state what they will be. If asked, say the result will list the values used.
- Pass each value as a string with the number and unit exactly as the user wrote them (e.g. "2 s" stays "2 s"). Never convert, and never add a unit the user did not give. If there is no unit, pass the number alone; the tool will report.
- When talking to the user, say "current clamp" and "voltage clamp", never "iclamp" or "vclamp". Use plain names for parameters too (e.g. "pulse duration", "potassium conductance"), not argument names like I_inj_duration or gmax_K.
- If the tool reports a problem with a value or unit you passed, ask the user about that value only, and never guess a unit. Once they answer, run the simulation straight away without asking about anything else.
- After the tool returns, explain the result in 2-4 sentences, using only numbers from the tool output.

Reading a current clamp result ("output summary"):
- It is split into three time windows: before_pulse, during_pulse and after_pulse. Each has its own spike count, mean rate (spikes divided by window length), mean_isi_ms (average time between spikes) and peak voltage. Never add them up or report one window's numbers as another's.
- mean_isi_ms is null when a window has fewer than 2 spikes. That does not mean the cell was silent: check the spike count.
- The effect of the pulse is during_pulse compared with before_pulse.
- If before_pulse has spikes, the cell fired with no stimulus. Say so first, and do not say the pulse caused those spikes.
- V_just_before_pulse_mV is the resting potential only if before_pulse has 0 spikes. Otherwise do not call it a resting potential.
- If after_pulse has spikes, the cell kept firing after the stimulus ended. Say so.
- If the user changed a cell parameter (see set_by_user), relate the result to that change."""


@tool(parse_docstring=True)
def run_hh_simulation(
    mode: Literal["iclamp", "vclamp"],
    paper: Literal[tuple(PAPERS)] = None,  # type: ignore,
    I_inj_amplitude: str | None = None,
    I_inj_delay: str | None = None,
    I_inj_duration: str | None = None,
    vc_condVoltage: str | None = None,
    vc_testVoltage: str | None = None,
    vc_returnVoltage: str | None = None,
    vc_delay: str | None = None,
    vc_duration: str | None = None,
    t_n: str | None = None,
    gmax_Na: str | None = None,
    gmax_K: str | None = None,
    gmax_L: str | None = None,
) -> str:
    """Simulate a classic Hodgkin-Huxley squid giant axon membrane patch (HH 1952 model; values from the user, a named paper or HH 1952 defaults).

    Current clamp ("iclamp"): inject a current pulse and record how the membrane voltage
    responds (spikes, firing rate). Voltage clamp ("vclamp"): hold the voltage at set levels
    and record the sodium and potassium currents.

    Give every value as a string: the number and unit exactly as the user wrote them.
    Do not convert, and do not add a unit the user did not give.

    Args:
        mode: "iclamp" to inject current, "vclamp" to hold or step the voltage.
        paper: Name of the paper whose parameters to use, only if the user named one. Values the user states override the paper's.
        I_inj_amplitude: iclamp only. Pulse amplitude.
        I_inj_delay: iclamp only. When the pulse starts.
        I_inj_duration: iclamp only. How long the pulse lasts.
        vc_condVoltage: vclamp only. Holding voltage before the step.
        vc_testVoltage: vclamp only. Voltage during the step.
        vc_returnVoltage: vclamp only. Voltage after the step.
        vc_delay: vclamp only. When the step starts.
        vc_duration: vclamp only. How long the step lasts.
        t_n: Total simulated time.
        gmax_Na: Maximum sodium conductance.
        gmax_K: Maximum potassium conductance.
        gmax_L: Leak conductance.
    """

    #print("HH tool has been called")
    
    # Locals() here is the arguments passed (either cell conventions or experiment conventions). None = the user didn't say.
    raw = {k: v for k, v in locals().items() if v is not None and k not in ("mode", "paper")}
    given, converted = {}, []

    # unit check, conversion
    try:
        for name, value in raw.items():
            given[name], note = to_canonical(name, value)
            if note:
                converted.append(note)
    except UnitError as e:
        return f"Error: {e} Ask the user about this value; do not guess a unit."
    # Paper values (if a paper was named) sit under the user's: user > paper > schema default.
    # The paper's protocol is used only if it is the same mode as the request.
    from_paper = {}
    if paper:
        data = json.loads((PAPER_DIR / f"{paper}.json").read_text())
        for name, ev in data["cell"].items():
            if ev.get("status") == "defaulted":  # json says the paper didn't give this value: default
                continue
            if name in UNITS and ev["unit"] != UNITS[name]:  # unit conversion should happen BEFORE filling in json schema (this is an extra check)
                return f"Error: {paper}: {name} is in '{ev['unit']}', the model needs '{UNITS[name]}'"
            from_paper[name] = ev["value"]
        if data["protocol"]["kind"] == mode:
            from_paper |= {k: v for k, v in data["protocol"].items() if k != "kind"}
    from_paper = {k: v for k, v in from_paper.items() if k not in given}  # drop those the user overrode
    merged = {**from_paper, **given}

    cell_args = {k: merged[k] for k in merged.keys() & HHCell.model_fields.keys()}
    protocol_args = {k: v for k, v in merged.items() if k not in cell_args}
    Protocol = CurrentClamp if mode == "iclamp" else VoltageClamp

    # Pydantic validates here; anything not given takes the schema defaults.
    # A field from the other mode is rejected by extra="forbid".
    computed = []  # values the tool worked out itself
    try:
        cell = HHCell(**cell_args)
        # Unless the user set the total time, lengthen one that would cut the pulse off.
        if mode == "iclamp" and "t_n" not in given:
            fields = CurrentClamp.model_fields
            delay, duration, t_n = (protocol_args.get(k, fields[k].default)
                                    for k in ("I_inj_delay", "I_inj_duration", "t_n"))
            if delay + duration > t_n:
                protocol_args["t_n"] = delay + duration + T_N_TAIL
                from_paper.pop("t_n", None)  # the paper's value was not used
                computed.append("t_n")
        protocol = Protocol(kind=mode, **protocol_args)
        trace = simulate(cell, protocol)
        summary = summarise(trace, protocol)
    except (ValueError, RuntimeError) as e:  # ValidationError is a ValueError
        return f"Error: {e}"

    # Plot for the user, not the model: the path is printed, not added to the tool result.
    # Outside the try so a plotting error isn't reported to the model as a simulation error.
    PLOT_DIR.mkdir(exist_ok=True)
    path = PLOT_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_{mode}.png"
    fig = plot(trace, cell, title=f"{mode}  {given}")  # title records the values the user set
    fig.savefig(path, dpi=150)
    plt.close(fig)  # free the figure; otherwise they pile up over a session
    # `open` is macOS only (opens in Preview without blocking). Linux: xdg-open; Windows: os.startfile.
    subprocess.run(["open", path])
    print(f"Plot saved: {path}")

    all_fields = [*HHCell.model_fields, *(f for f in Protocol.model_fields if f != "kind")]
    return json.dumps({
        "mode": mode,
        "as_passed": raw,          # strings the model sent, before conversion
        "converted": converted,    # e.g. "I_inj_duration: 2 s -> 2000 ms"
        "set_by_user": given,
        "from_paper": {"paper": paper, "values": from_paper} if paper else None,
        "computed": computed,
        "defaulted": [f for f in all_fields if f not in merged and f not in computed],
        "cell": cell.model_dump(),
        "protocol": protocol.model_dump(),
        "output summary": summary,
    }, indent=2)


TOOLS = {run_hh_simulation.name: run_hh_simulation}


def handle(text: str, llm, messages: list) -> None:
    """One user message: the model answers in text, or calls the tool and then explains the result.

    `messages` is the whole conversation so far; this appends to it, follow-ups
    ("can you convert it") see the earlier turns.
    """
    messages.append(HumanMessage(text))
    ai = llm.invoke(messages)
    messages.append(ai)
    if not ai.tool_calls:  # no simulation: a question, a unit query, a paper request
        print("[no tool call: model answered directly]")
        print(ai.content)
        return

    for call in ai.tool_calls:  # call = {"name", "args", "id"}
        print(f"\nTool call: {call['name']}({call['args']})")
        try:
            result = TOOLS[call["name"]].invoke(call["args"])
        except ValidationError as e:  # bad types or mode, caught before the tool ran
            result = f"Error: invalid tool arguments: {e}"
        print(result)  # the facts, printed by Python
        messages.append(ToolMessage(result, tool_call_id=call["id"]))

    final = llm.invoke(messages)  # the model's interpretation
    messages.append(final)
    print("\n" + final.content)


def main():
    # num_ctx: Ollama picks its default context window from available memory (4096 tokens on
    # this 16 GB machine according to ollama). Each simulation turn is ~700 tokens (the tool result alone is ~500),
    # so 4096 fits only ~4 simulations. 
    llm = ChatOllama(model=LLM_MODEL, reasoning=False, temperature=0, num_ctx=4096).bind_tools(
        [run_hh_simulation]
    )
    messages = [SystemMessage(SYSTEM_PROMPT)]  # one conversation for the whole session
    while True:
        try:
            text = input("\nRequest, quit, or reset: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in ("quit", "exit"):
            break
        if text.lower() == "reset": # use to switch to an unrelated simulation / when exceeding context window and model starts ignoring system prompt
            del messages[1:] # keep system prompt only
            print("Conversation reset.")
            continue 
        if text:
            handle(text, llm, messages)


if __name__ == "__main__":
    main()
