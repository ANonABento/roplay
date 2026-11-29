"""The demo scene's customer lines and scripted decisions per persona (what we expect the decider
to do; used by the twin tests and the recorder until the bake-off picks the model)."""

from roplay.orchestrator.decider import Decision as D

CUSTOMER = [(0.0, "A burger on a tray, please."), ("pick:lift", "Actually, a soda instead!")]
START = [D("", "order", {"items": "burger"}), D("", "fetch", {"item": "burger"})]

AFTER = {  # persona: (decisions after the interruption, the reflex clip, where the burger ends up)
    "hothead": ([D("Seriously? Fine. This one's going on the tray first.", "order", {"items": "soda"}),
                 D("", "go_to", {"place": "counter"}), D("", "place", {"item": "burger_box_0", "where": "tray"}),
                 D("", "fetch", {"item": "soda"}), D("There. Happy?", "hand_over", {})], "hmph_head_snap", "tray"),
    "rookie": ([D("A soda instead of the burger, right? I'll set the burger down on the tray.", "order", {"items": "soda"}),
                D("", "go_to", {"place": "counter"}), D("", "place", {"item": "burger_box_0", "where": "tray"}),
                D("The burger's on the tray. Getting your soda now!", "fetch", {"item": "soda"}),
                D("Here you go, enjoy!", "hand_over", {})], "quick_nod", "tray"),
    "slacker": ([D("*sigh* Soda. Sure.", "order", {"items": "soda"}), D("", "discard", {"item": "burger_box_0"}),
                 D("", "fetch", {"item": "soda"}), D("", "hand_over", {})], "heavy_sigh", "bin"),
}

GREETING = {"hothead": "Burger. Fine.", "rookie": "One burger, coming right up!", "slacker": "Burger. Okay."}


def plan(persona: str):
    first = [D(GREETING[persona], "order", {"items": "burger"}), START[1]]
    return first + AFTER[persona][0] + [D("")]
