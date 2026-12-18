"""Scenario switching: one general start; the brain swaps scenarios by voice (docs/research/scenario_switch.md).

    registry.py  configs/scenarios/switch/<id>.yaml: what a scenario loads, starts, says and allows
    models.py    ModelPool: models in / out on a switch, inside the Thor's budget
    procs.py     the processes a scenario starts (follow as a nav process; the rally stack)
    switcher.py  ScenarioSwitcher: switch, stash / back, the "finish X, then Y" queue, stop words (no LLM)
    live.py      the voice side: the switch_scenario tool (auto mode only), the proxies run.py hands the loop

Off by default: $ROPLAY_SCENARIO_SWITCH=auto turns the auto start on (run.py, --brain tools). A scenario picked in
the console (pinned) runs exactly as before.
"""

from roplay.switch.live import mode  # noqa: F401
