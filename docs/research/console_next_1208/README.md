# Console "next" (12-08): v2 + v3 merged into one app

Served at **/next** beside v2 (**/**, **/v2**) and v3 (**/v3**); nothing about those two changed in behaviour, and
their built bundles in `static/` were not rebuilt. Fake-data screenshots here (`scripts/console_next_shots.py`, fake
live = `scripts/console_v3_fake.sh`, replay = `server.py --replay ~/roplay_data/thor_1205/roplay`).

| shot | what |
|---|---|
| operate_1600x900, operate_1280x720 | Operate: pipeline strip, live world, Conversation (v2's pane), Plan (v3's), camera strip |
| operate_stage_segment, operate_item_focus, operate_world_top_outlines | a stage picked; one item; the live outlines on the camera's image plane |
| page_setup / page_navigation / page_runs / page_system / page_ramp | the other pages |
| keys_sheet | keyboard shortcuts |
| replay_session_start / replay_session_later / replay_details | Replay at two scrubber times; the saved runs' tables |

## Where things went

| v2 / v3 | next |
|---|---|
| v3 world, layers, pipeline strip, stage cards, Plan pane, camera strip | Operate (centre / right / strips) |
| v2 Conversation (transcript, partials, tools incl. failed/stopped/refused, greet/echo/repeat, barge chips, timings, mic) | Operate, beside the world (same component) |
| v2 TopBar (gate buttons, speed pill, status incl. pedal + Base) | same components; tabs Operate · Setup · Navigation · Runs · System · Ramp |
| v2 Setup, System, Ramp | same components, own pages (loaded on first open) |
| v2 Navigation pane | Navigation page: the world with LiDAR + **places** (stations, odometry trail) as layers, beside the drive panel (fixed server rate, no Low/Std/High) |
| v2 Plan pane (every job's runs, ArmNow text rows), Eyes view (any look, marked.png) | Runs page |
| v2 Cameras (head, wrists, depth, stereo L/R) | camera strip (third tile cycles depth -> stereo L -> stereo R) |
| v2 3D Sim + Plan view (ghost, gate obstacles) | the world's Ghost / Path / Obstacles / Twin layers |
| v2 Replay | Replay (world + conversation + plan + scrubber) and Details (v2's tables, unchanged) |

## Liveness

Look-derived things carry "look HH:MM:SS · N s ago" (amber > 15 s, red > 60 s, dashed); live ones a green dot; the
masks tile draws the look's own frame next to the live head; the live head tile and the world's camera plane show
the look's items projected through the live joints, with a live-depth check (still there / moved? / covered).
Proposal for real live masks: `docs/research/console_live_masks.md`.

## Console-process CPU per open page (`scripts/console_next_cost.py --port 8873`, Mac M5, fake live data)

| page | Mac % of a core | over no page | Thor est. (x3) | v3 KB/s | RZ16 frames / 30 s |
|---|---|---|---|---|---|
| no page | 0.97 | 0 | 0 | 0 | 0 |
| v2 / (Operate, default panes) | 4.46 | 3.50 | 10.5 | 0 | 0 |
| v3 /v3 | 5.09 | 4.13 | 12.4 | 0.6 | 112 |
| next Operate (strip open) | 5.16 | 4.20 | 12.6 | 1.0 | 127 |
| next Setup | 2.63 | 1.67 | 5.0 | 0.6 | 0 |
| next Navigation (LiDAR + depth layer) | 5.86 | 4.90 | 14.7 | 1.3 | 150 |

next Operate costs the console the same as v3 (the conversation adds no Thor work: it reads the /ws lines v2 already
gets; the live projection is Mac-only). Bundle: next-app 888 KB (265 KB gz) + lazy pages (Setup 38, Replay 35, Runs,
Ramp 7, System 3 KB); v2 912 KB, v3 795 KB.

## Switching / to next

**12-09: done in code.** `/` serves next by default; `ROPLAY_CONSOLE_ROOT=v2` is the way back (see
`docs/console_plan.md`, "One console"). The paragraph below is how it was before.

Build: `cd console_app && npm run build:next` (writes `static/next*`; v2/v3 untouched). On the Thor, once approved:
restart the console with `ROPLAY_CONSOLE_ROOT=next` in its environment
(`ROPLAY_CONSOLE_ROOT=next bash roplay/runtime/g2/console/console.sh restart`) -- `/` then serves next, v2 stays at
`/v2`, v3 at `/v3`. Unset it to go back. After a few robot days on next, v2's own-only files (components Operate,
Cameras, Sim, PlanView, App.tsx, vite.config.ts) and v3's App3/main can be deleted.
