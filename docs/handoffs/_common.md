# Rules for every parallel session (read first)

You are one of several Claude Code sessions working on RoPlay at the same time, on the same
branch (`g2-runtime`). Others right now: the **arm/brain** session (A1/A3/A4: `roplay/motion`,
`roplay/sim/skills.py`, `roplay/sim/rehearse.py`, `roplay/runtime/g2/{real_g2,rehearsed,pick_place,
talk_table}.py`, `roplay/orchestrator/table_*`), the **eyes** session (`roplay/perception/eyes`,
`scripts/eyes_*`), the **console rebuild** session (`roplay/runtime/g2/console`, `console_app/`), and
the **voice/persona** session (`roplay/voice`, `roplay/persona`, `roplay/scenario`, `configs/personas`), and the **navigation** session (`roplay/runtime/navigation`, `runtime/g2/{drive,base_move}.py`,
`roplay/perception/lidar.py`).

1. **Read before you build:** `docs/roadmap.md` (the one list of what's next, incl. the Robot-day
   queue), `docs/plan.md` (design + history), `docs/g2_robot.md` (the robot's facts), and the code
   you'll touch. Don't redo what exists.
2. **Research first.** Every stream starts with a short survey of the current frontier: papers
   (2024-2026), open-source projects, vendor docs, and how the best teams do it. Write it to
   `docs/research/<stream>.md` with links, what each does, what we'd reuse, and a recommendation.
   Prefer reusing a maintained project over writing our own.
3. **File ownership.** Only edit the files your brief says you own. If you need a change in
   someone else's file, write the request in your doc (or a small, clearly separate hook) and tell
   the user; don't edit it.
4. **Git.** Stage only your own files by path (never `git add -A` / `.`), `git pull --rebase` before
   `git push`, and commit only when the user asks. Never commit `data/`, `out/`, secrets.
5. **The robot and the Thor GPU are shared.** Don't run anything on the robot or the Thor without
   the user's go. Code and test in the twin / on the Mac; add what needs the robot to the
   Robot-day queue in `docs/roadmap.md` (one line each: what, why, pass/fail check).
6. **Project rules** (also in memory): config holds robot facts only (places and items are found
   at run time); no hand-tuned grasps (grasping comes from data); MVP first; a fresh camera frame
   before every real robot run; robot compute stays on the Thor except console + voice.
7. **Every milestone ends with a test** that proves it (in `tests/`, runnable with
   `.venv/bin/python -m pytest tests/<file>`), and a short results note in your doc.
8. Report to the user in plain words: what you found, what you built, what's left, what needs them.
