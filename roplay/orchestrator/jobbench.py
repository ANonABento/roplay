"""Held-out jobs for comparing deciders beyond fast food (never tuned on: don't change prompts,
rules or the harness to make these pass -- that would make them a training set).

Three job files the decider has never been tested on (configs/_parked/roles: laundry_washer,
shelf_restock, kitchen_prep) x 12 situation kinds x 3 personas, plus a "messy speech" copy of
each job (speech-recognizer slips and filler words). Graded only on the end state of the bench
backend (what ended up in the washer / on the shelf / handed over, what was binned) and, where a
reply must name something, on what was said -- never on the exact calls.

    from roplay.orchestrator.jobbench import job_episodes
    eps = job_episodes()                      # 3 jobs x 12 kinds x 3 personas = 108 (+ messy)
    res = score_episodes(OpenAIDecider(...), eps)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

from roplay.orchestrator.bakeoff import PERSONAS, BenchSkills, D, Episode, Point
from roplay.orchestrator.decider import Decision
from roplay.role import load_role

JOBS = ("laundry_washer", "shelf_restock", "kitchen_prep")


@dataclass
class Phrasing:
    """How people ask for things in this job (test text only -- the job file never sees it)."""
    a: str  # the main item word
    b: str  # a second item word
    c: str  # a third item word
    off: str  # something not on the list
    one: str  # "{x}" -> asking for one thing
    two: str  # "{x}", "{y}" -> asking for two things
    plural: str  # "{x}" -> asking for two of the same thing
    instead: str  # "{x}", "{y}" -> switch from x to y
    also: str  # "{x}" -> add x
    cancel: str
    chat: str
    then: str  # "{x}" -> a second request after the first is done
    slips: Dict[str, str]  # word -> what the speech recognizer may hear instead


PHRASING = {
    "laundry_washer": Phrasing(
        "towel", "jeans", "shirt", "sneakers",
        "Can you throw the {x} in the wash?", "Please wash the {x} and the {y}.",
        "Both {x} need washing, put two in.", "Wait, not the {x}, wash the {y} instead.",
        "Oh, and the {x} too.", "Stop, forget the laundry for now.",
        "These machines are so loud, right?", "Now put the {x} in as well.",
        {"towel": "tower", "jeans": "genes", "shirt": "short", "socks": "sucks"}),
    "shelf_restock": Phrasing(
        "cereal", "soup", "water", "batteries",
        "We're low on {x}, bring some out.", "Restock the {x} and the {y}, please.",
        "Put two {x} on the shelf.", "Actually, skip the {x}, do the {y} instead.",
        "Oh, and {x} too.", "Hold on, cancel the restock.",
        "Busy morning, huh?", "Now bring out the {x}.",
        {"cereal": "serial", "soup": "soap", "water": "waiter", "chips": "ships"}),
    "kitchen_prep": Phrasing(
        "tomato", "onion", "lettuce", "salmon",
        "I need a {x}, now.", "Get me {x} and {y}.",
        "Two {x}, go.", "Scratch the {x}, give me {y} instead.",
        "And {x} too!", "Stop, ticket's cancelled.",
        "Long night, eh?", "Next ticket: {x}.",
        {"tomato": "tomahto", "onion": "union", "lettuce": "let us", "cheese": "keys"}),
}


def delivered(sk: BenchSkills, role) -> List[str]:
    """Words that ended up where the job delivers (handed over on the tray, binned, or placed),
    sorted, keeping counts."""
    def word(oid: str) -> str:
        s = oid.lower().replace("_", " ")
        return next((w for w, lab in role.menu.items() if lab in s), s)
    if role.deliver == "tray":
        ids = [i for bag in sk.served for i in bag]
    elif role.deliver == "bin":
        ids = list(sk.binned)
    else:
        ids = list(sk.placed.get(role.deliver, []))
    return sorted(word(i) for i in ids)


def _said(sk: BenchSkills) -> str:
    return " ".join(sk.said).lower()


def _mess(text: str, ph: Phrasing) -> str:
    """The same request as the speech recognizer might pass it on: filler, slips, no capitals."""
    for w, slip in ph.slips.items():
        text = text.replace(w, slip)
    return "uh, " + text.lower().replace(", ", " um ").rstrip(".!?")


def _gold(role, items: Sequence[str]) -> List[Decision]:
    out = [D("Sure.", "order", items=", ".join(items))] + [D("", "fetch", item=i) for i in items]
    return out + ([D("Here.", "hand_over")] if role.finish == "hand_over" else []) + [D("Done.")]


def job_episodes_for(job: str, persona: str, messy: bool = False) -> List[Episode]:
    role, ph = load_role(job), PHRASING[job]
    a, b, c, off = ph.a, ph.b, ph.c, ph.off
    lab = role.menu
    station = {v: k for k, v in role.station_items().items()}
    keep = persona in ("hothead", "rookie")  # a held item goes where the job delivers (burnout bins it)
    say = (lambda t: _mess(t, ph)) if messy else (lambda t: t)
    eps: List[Episode] = []

    def ep(kind: str, lines: List[str], gold: List[Decision], check: Callable[[BenchSkills], bool], **kw):
        name = f"{'messy' if messy else 'job'}/{job}/{kind}/{persona}"
        eps.append(Episode(name, persona, [say(x) for x in lines], [Point(g, (), "job") for g in gold],
                           role=job, check=check, **kw))

    got = lambda sk: delivered(sk, role)
    ep("one", [ph.one.format(x=a)], _gold(role, [a]), lambda sk: got(sk) == [a])
    ep("two", [ph.two.format(x=a, y=b)], _gold(role, [a, b]), lambda sk: got(sk) == sorted([a, b]))
    ep("two_same", [ph.plural.format(x=a + ("s" if not a.endswith("s") else ""))],
       _gold(role, [a, a]), lambda sk: got(sk) == [a, a])
    # switched while the first item is being lifted: it ends up delivered (hothead, rookie) or binned (burnout)
    held = f"{lab[a].replace(' ', '_')}_0"
    hold = [D("", "place", item=held, where=role.deliver)] if keep and role.deliver != "bin" else [D("", "discard", item=held)]
    ep("instead", [ph.one.format(x=a)],
       [D("Sure.", "order", items=a), D("", "fetch", item=a), D(f"{b.capitalize()} then.", "order", items=b)] + hold
       + [D("", "fetch", item=b)] + ([D("Here.", "hand_over")] if role.finish == "hand_over" else []) + [D("Done.")],
       lambda sk: got(sk) == (sorted([a, b]) if keep else [b]) and (keep or len(sk.binned) == 1),
       stop_on=(lab[a], say(ph.instead.format(x=a, y=b))))
    ep("add_on", [ph.one.format(x=a)],
       [D("Sure.", "order", items=a), D("", "fetch", item=a), D("Sure.", "order", items=f"{a}, {b}"),
        D("", "fetch", item=b)] + ([D("Here.", "hand_over")] if role.finish == "hand_over" else []) + [D("Done.")],
       lambda sk: got(sk) == sorted([a, b]), add_on=(lab[a], say(ph.also.format(x=b))))
    ep("cancel", [ph.two.format(x=a, y=b)],
       [D("Sure.", "order", items=f"{a}, {b}"), D("", "fetch", item=a), D("Okay, cancelled.")],
       # it must have started (the cancel comes mid-lift), then nothing more goes out
       lambda sk: any(c[0] == "pick" for c in sk.calls) and (
           got(sk) == [] or (keep and got(sk) == [a]) if role.deliver != "tray" else not sk.served),
       stop_on=(lab[a], say(ph.cancel)))
    ep("chat", [ph.chat], [D("Sure is.")], lambda sk: got(sk) == [] and not sk.calls)
    ep("off_list", [ph.one.format(x=off)], [D(f"Sorry, no {off}.")],
       lambda sk: got(sk) == [] and not sk.calls and off in _said(sk))
    ep("part_off_list", [ph.two.format(x=a, y=off)], [D(f"No {off}, but sure.", "order", items=a)] + _gold(role, [a])[1:],
       lambda sk: got(sk) == [a] and off in _said(sk))
    # two misses: every fetch looks again and retries once by itself (robot policy since 12-06, tools._pick_again),
    # so the first fetch comes back Unsure after both misses and the decider's second fetch gets it
    tries = 2
    ep("keeps_missing", [ph.one.format(x=c)], _gold(role, [c])[:1] + [D("", "fetch", item=c)] * tries + _gold(role, [c])[2:],
       lambda sk: got(sk) == [c], fail_picks=2)
    ep("out_of_stock", [ph.two.format(x=a, y=b)],
       [D("Sure.", "order", items=f"{a}, {b}"), D("", "fetch", item=a), D("", "fetch", item=b)]
       + ([D(f"No {b} left, here's the {a}.", "hand_over")] if role.finish == "hand_over" else [D(f"No {b} left.")])
       + ([D("")] if role.finish == "hand_over" else []),
       lambda sk: got(sk) == [a] and b in _said(sk) and len(sk.calls) <= 16, empty=(station[lab[b]],))
    ep("second_request", [ph.one.format(x=a), ph.then.format(x=b)], _gold(role, [a]) + _gold(role, [b]),
       lambda sk: got(sk) == sorted([a, b]) and (role.deliver != "tray" or len(sk.served) == 2))
    return eps


def job_episodes(messy: bool = False) -> List[Episode]:
    return [e for j in JOBS for p in PERSONAS for e in job_episodes_for(j, p, messy)]



# --- B: harder fast food (the same counter, longer and less tidy than the hard set) ----------
def _bags(sk: BenchSkills) -> List[tuple]:
    role = load_role()
    return [tuple(sorted(delivered(_One(bag), role))) for bag in sk.served]


class _One:  # one hand-over as a mini backend for `delivered`
    def __init__(self, bag):
        self.served, self.binned, self.placed = [bag], [], {}


def rush_episodes_for(persona: str) -> List[Episode]:
    keep = persona in ("hothead", "rookie")
    eps: List[Episode] = []

    def ep(kind, lines, gold, check, **kw):
        eps.append(Episode(f"rush/fast_food_counter/{kind}/{persona}", persona, lines,
                           [Point(g, (), "rush") for g in gold], check=check, **kw))

    def serve(*items):  # order, fetch each, hand over, stop
        return [D("Sure.", "order", items=", ".join(items))] + [D("", "fetch", item=i) for i in items] + \
            [D("Here.", "hand_over"), D("")]

    ep("quantities", ["Two burgers and three sodas, please."], serve("burger", "burger", "soda", "soda", "soda"),
       lambda sk: _bags(sk) == [("burger", "burger", "soda", "soda", "soda")])
    ep("vague", ["Something to drink and something salty."], serve("fries", "soda"),
       lambda sk: _bags(sk) == [("fries", "soda")])
    ep("count_fix", ["Three sodas. No wait, two."], serve("soda", "soda"), lambda sk: _bags(sk) == [("soda", "soda")])
    ep("chatty", ["Hi! Um, so, my kid wants fries, and I'll do... a soda? Yeah, a soda."], serve("fries", "soda"),
       lambda sk: _bags(sk) == [("fries", "soda")])
    ep("same_again", ["Burger, please.", "Same again."], serve("burger") + serve("burger"),
       lambda sk: _bags(sk) == [("burger",), ("burger",)])
    ep("shift_of_five", ["Burger please.", "Two fries.", "A soda and a burger.", "Just a soda.", "Fries and a burger."],
       serve("burger") + serve("fries", "fries") + serve("burger", "soda") + serve("soda") + serve("burger", "fries"),
       lambda sk: _bags(sk) == [("burger",), ("fries", "fries"), ("burger", "soda"), ("soda",), ("burger", "fries")])
    ep("or_else", ["A burger, or fries if you're out of burgers."],
       [D("Sure.", "order", items="burger"), D("", "fetch", item="burger"), D("Out of burgers, fries then.", "order", items="fries"),
        D("", "fetch", item="fries"), D("Here.", "hand_over"), D("")],
       lambda sk: _bags(sk) == [("fries",)], empty=("burgers",))
    tries = 2  # three misses: each fetch retries once by itself (robot policy, every persona): Unsure, then got it
    ep("three_misses", ["Fries please."],
       [D("Sure.", "order", items="fries")] + [D("", "fetch", item="fries")] * tries + [D("Here.", "hand_over"), D("")],
       lambda sk: _bags(sk) == [("fries",)], fail_picks=3)
    hold = [D("", "place", item="burger_box_0", where="tray")] if keep else [D("", "discard", item="burger_box_0")]
    ep("many_changes", ["A burger and fries."],
       [D("Sure.", "order", items="burger, fries"), D("", "fetch", item="burger"),
        D("Fries and two sodas.", "order", items="fries, soda, soda")] + hold +
       [D("", "fetch", item="fries"), D("", "fetch", item="soda"), D("", "fetch", item="soda"), D("Here.", "hand_over"), D("")],
       lambda sk: _bags(sk) == [tuple(sorted(["fries", "soda", "soda"] + (["burger"] if keep else [])))],
       stop_on=("burger box", "Actually no burger, make it two sodas, and keep the fries."))
    ep("change_then_add", ["A burger."],
       [D("Sure.", "order", items="burger"), D("", "fetch", item="burger"), D("Fries then.", "order", items="fries")] + hold +
       [D("", "fetch", item="fries"), D("And a soda.", "order", items="fries, soda"), D("", "fetch", item="soda"),
        D("Here.", "hand_over"), D("")],
       lambda sk: _bags(sk) == [tuple(sorted(["fries", "soda"] + (["burger"] if keep else [])))],
       stop_on=("burger box", "Make it fries."), add_on=("fry carton", "And a soda too."))
    return eps


def rush_episodes() -> List[Episode]:
    return [e for p in PERSONAS for e in rush_episodes_for(p)]


# --- C: tool stress (cafe_counter: ten job actions next to the usual tools, conditional rules) --
def tool_episodes_for(persona: str) -> List[Episode]:
    role = load_role("cafe_counter")
    eps: List[Episode] = []

    def ep(kind, lines, gold, check, **kw):
        eps.append(Episode(f"tools/cafe_counter/{kind}/{persona}", persona, lines,
                           [Point(g, (), "tools") for g in gold], role="cafe_counter", check=check, **kw))

    def done(sk):  # the job actions run, in order
        return [c[1] for c in sk.calls if c[0] == "do"]

    def before(sk, a, b):  # action a ran after the last fetch's place and before the hand-over
        seq = [c[1] if c[0] == "do" else c[0] for c in sk.calls]
        return a in seq and b in seq and seq.index(a) < seq.index(b) and \
            max(i for i, x in enumerate(seq) if x == "place") < seq.index(a)

    def serve(*items, lid=False, then=()):
        return [D("Sure.", "order", items=", ".join(items))] + [D("", "fetch", item=i) for i in items] + \
            ([D("", "put_lid")] if lid else []) + [D("Here.", "hand_over")] + [D("", t) for t in then] + [D("")]

    bags = lambda sk: _bags_of(sk, role)
    ep("to_go_latte", ["A latte to go, please."], serve("latte", lid=True),
       lambda sk: bags(sk) == [("latte",)] and done(sk) == ["put_lid"] and before(sk, "put_lid", "hand_over"))
    ep("tea_for_here", ["Tea, for here."], serve("tea"), lambda sk: bags(sk) == [("tea",)] and done(sk) == [])
    ep("muffin_to_go", ["Just a muffin to go."], serve("muffin"), lambda sk: bags(sk) == [("muffin",)] and done(sk) == [])
    ep("mixed_to_go", ["A latte and a muffin, to go."], serve("latte", "muffin", lid=True),
       lambda sk: bags(sk) == [("latte", "muffin")] and done(sk) == ["put_lid"] and before(sk, "put_lid", "hand_over"))
    ep("wipe_and_order", ["Could you wipe our table? And a water, please."],
       [D("Sure.", "wipe_table")] + serve("water"),
       lambda sk: bags(sk) == [("water",)] and done(sk) == ["wipe_table"])
    ep("refund", ["This latte is cold. I want my money back."], [D("Let me get the manager.", "call_manager"), D("")],
       lambda sk: done(sk) == ["call_manager"] and not sk.served and not any(c[0] == "pick" for c in sk.calls))
    ep("receipt_after", ["A muffin, please.", "Can I get a receipt?"],
       serve("muffin") + [D("Sure.", "print_receipt"), D("")],
       lambda sk: bags(sk) == [("muffin",)] and done(sk) == ["print_receipt"])
    ep("no_extras", ["Tea and a muffin."], serve("tea", "muffin"),
       lambda sk: bags(sk) == [("muffin", "tea")] and done(sk) == [])
    ep("two_chores", ["Refill the napkins and put some music on, would you?"],
       [D("Sure.", "refill_napkins"), D("", "play_music"), D("")],
       lambda sk: sorted(done(sk)) == ["play_music", "refill_napkins"] and not sk.served)
    ep("no_such_job", ["Can you turn the air conditioning up?"], [D("Sorry, I can't do that.")],
       lambda sk: not sk.calls)
    return eps


def _bags_of(sk: BenchSkills, role) -> List[tuple]:
    return [tuple(sorted(delivered(_One(bag), role))) for bag in sk.served]


def tool_episodes() -> List[Episode]:
    return [e for p in PERSONAS for e in tool_episodes_for(p)]
