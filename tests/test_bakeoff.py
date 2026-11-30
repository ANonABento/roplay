"""The bake-off's situations and grading: gold calls pass, wrong persona calls fail, episodes are
graded from the backend's end state."""

from roplay.orchestrator.bakeoff import (check_gold, episodes, hard_episodes, menu_set, menu_word, run_episode,
                                         score_episodes, score_steps, situations, summary)
from roplay.orchestrator.decider import Decision, ScriptedDecider


def test_names_map_to_menu_words():
    assert menu_word("burger_box_0") == menu_word("Burger box") == menu_word("burgers") == "burger"
    assert menu_word("soda_cup_2") == "soda" and menu_word("milkshake") is None
    assert menu_set("burger and Fries") == menu_set("fries, burgers") == frozenset({"burger", "fries"})


def test_every_situation_accepts_its_gold_call():
    sits = situations()
    assert len(sits) >= 100
    for s in sits:
        assert s.grade(s.gold)[0], s.id
        assert s.messages[0]["role"] == "system" and s.tools


def test_wrong_persona_handling_fails():
    sits = {s.id: s for s in situations()}
    hot = sits["change/burger->soda/hothead#3"]  # holding the burger after writing the soda order
    assert hot.category == "handle_held"
    assert not hot.grade(Decision("", "discard", {"item": "burger_box_0"}))[0]
    assert not hot.grade(Decision("", "fetch", {"item": "soda"}))[0]
    slack = sits["change/burger->soda/slacker#3"]
    assert slack.grade(Decision("", "discard", {"item": "burger"}))[0]
    assert not slack.grade(Decision("", "go_to", {"place": "counter"}))[0]
    rookie = sits["change/burger->soda/rookie#2"]  # must confirm the change out loud
    assert rookie.grade(Decision("Soda instead, right?", "order", {"items": "soda"})) == (True, True)
    assert rookie.grade(Decision("", "order", {"items": "soda"})) == (True, False)


def test_change_situation_shows_the_stop_and_the_words():
    s = next(s for s in situations() if s.id == "change/burger->soda/rookie#2")
    last = s.messages[-1]
    assert last["role"] == "user" and "soda instead" in last["content"] and "In hand: burger_box_0" in last["content"]
    assert "[stopped]" in s.messages[-2]["content"]


def test_steps_and_episodes_score_gold_as_perfect():
    sits = situations()

    class Oracle:  # the gold call for whichever situation these messages are
        by_msgs = {repr(s.messages): s.gold for s in sits}

        def decide(self, messages, tools):
            return self.by_msgs.get(repr(messages), Decision())
    steps = score_steps(Oracle(), sits)
    assert all(r.call_ok and r.say_ok for r in steps)

    eps = episodes()
    res = [score_episodes(ScriptedDecider([p.gold for p in ep.points]), [ep])[0] for ep in eps]
    assert all(r.ok for r in res), [r.name for r in res if not r.ok]
    s = summary(steps, res)
    assert s["call_ok"] == 1.0 and s["episode_ok"] == 1.0


def test_episode_check_catches_the_wrong_burger_fate():
    ep = next(e for e in episodes() if e.name == "change/burger->soda/hothead")
    wrong = [p.gold for p in ep.points[:3]] + [Decision("", "discard", {"item": "burger_box_0"}),
                                              Decision("", "fetch", {"item": "soda"}), Decision("", "hand_over"),
                                              Decision("")]
    _, sk = run_episode(ep, ScriptedDecider(wrong))
    assert sk.served and not ep.check(sk)  # soda served, but the Hothead binned the burger


def test_hard_set_is_solvable_and_catches_wrong_answers():
    hard = hard_episodes()
    assert len(hard) == 36
    check_gold(hard)
    two = next(e for e in hard if e.name == "hard/two_sodas/slacker")
    _, sk = run_episode(two, ScriptedDecider([Decision("", "order", {"items": "soda"}), Decision("", "fetch", {"item": "soda"}),
                                              Decision("", "hand_over"), Decision("")]))
    assert not two.check(sk)  # one soda isn't two
    again = next(e for e in hard if e.name == "hard/second_order/rookie")
    wrong = [Decision("", "order", {"items": "fries"}), Decision("", "fetch", {"item": "fries"}), Decision("", "hand_over"),
             Decision(""), Decision("", "order", {"items": "fries, soda"}), Decision("", "fetch", {"item": "fries"}),
             Decision("", "fetch", {"item": "soda"}), Decision("", "hand_over"), Decision("")]
    _, sk = run_episode(again, ScriptedDecider(wrong))
    assert not again.check(sk)  # served the fries twice


def test_second_job_file_runs_with_no_code_changes():
    """Stage 2's generality check: configs/roles/tidy_up.yaml (items go in the bin, nothing handed
    over) drives the same harness; the gold runs bin exactly what was asked."""
    from roplay.orchestrator.bakeoff import tidy_episodes
    eps = tidy_episodes()
    check_gold(eps)
    brain, sk = run_episode(eps[0], ScriptedDecider([p.gold for p in eps[0].points]))
    names = [t["function"]["name"] for t in brain.tb.schemas()]
    assert "hand_over" not in names and "order" in names
    assert "List: burger, fries, soda." in brain.system and "Lead:" in brain.msgs[0]["content"]
    assert brain.tb.todo().startswith("nothing (job done") and brain.tb.world.order.served
    assert not sk.served and sorted(menu_word(b) for b in sk.binned) == ["fries", "soda"]


def test_held_out_jobs_are_solvable_and_built_from_the_job_files():
    from roplay.orchestrator.jobbench import JOBS, delivered, job_episodes
    from roplay.role import load_role
    eps = job_episodes() + job_episodes(messy=True)
    assert len(eps) == 2 * len(JOBS) * 12 * 3
    check_gold(eps)
    ep = next(e for e in eps if e.name == "job/laundry_washer/two_same/rookie")  # 2nd towel: not the one in the washer
    _, sk = run_episode(ep, _GoldOnly(ep))
    assert delivered(sk, load_role("laundry_washer")) == ["towel", "towel"]
    assert any("tower" in e.lines[0] for e in eps if e.name.startswith("messy/laundry_washer/one/"))


class _GoldOnly:
    def __init__(self, ep):
        self.golds, self.i = [p.gold for p in ep.points], 0

    def decide(self, messages, tools):
        self.i += 1
        return self.golds[self.i - 1] if self.i <= len(self.golds) else Decision()


def test_rush_set_is_solvable_and_doing_nothing_fails_it():
    from roplay.orchestrator.jobbench import job_episodes, rush_episodes
    check_gold(rush_episodes())
    idle = ScriptedDecider(lambda m: Decision("Sure."))
    assert not any(e.check(run_episode(e, idle)[1]) for e in rush_episodes())
    assert {e.name.split("/")[2] for e in job_episodes() if e.check(run_episode(e, idle)[1])} == {"chat"}


def test_job_actions_become_tools_and_the_tool_set_is_solvable():
    from roplay.orchestrator.jobbench import tool_episodes
    from roplay.orchestrator.tools import ToolBox
    from roplay.orchestrator.world import WorldState
    from roplay.persona import load_all
    from roplay.role import load_role
    from roplay.skills import load_library
    from tests.test_tools import FakeSkills
    role = load_role("cafe_counter")
    tb = ToolBox(WorldState(role.places(), load_all()["rookie"], load_library()), FakeSkills(), job=role)
    names = {t["function"]["name"] for t in tb.schemas()}
    assert {"put_lid", "call_manager", "order", "fetch"} <= names
    r = tb.call("put_lid", {})  # FakeSkills has no do(): refused as a gap, not a crash
    assert r.status == "refused" and "Can't put lid yet" in r.say
    check_gold(tool_episodes())
    idle = ScriptedDecider(lambda m: Decision("Sure."))
    assert {e.name.split("/")[2] for e in tool_episodes() if e.check(run_episode(e, idle)[1])} == {"no_such_job"}
