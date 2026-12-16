# The Thor's cores for ping pong: what is ours, what the vendor runs there, how to widen (12-16)

The user runs every command marked `sudo` and types the password. Nothing here was run on the robot yet: the
commands come from the 12-15 findings (perfguard sets `AllowedCPUs=11-13` at runtime) and systemd's documented
behaviour. Run the read-only checks first; they decide which cores to add.

## What we have now
- Our processes (ssh sessions, the console, voice, Edge-LLM, every `play_rally_robot.py` stage) live in `user.slice`.
  The vendor's perfguard sets `user.slice` `AllowedCPUs=11-13` at runtime: the file
  `/run/systemd/system.control/user.slice.d/50-AllowedCPUs.conf`, written from its quota files
  `~/app/conf/resource_quotas/s1_cg*.conf`. `/run` is a tmpfs: perfguard writes it again at every boot.
- 12-15, idle robot: vendor work takes ~0.9 of a core on 11-13 (`gdk_service` is one: the GDK daemon every GDK client
  talks to, and it does the copies for each subscriber). The other 11 cores sit at 9-32 %.

## Read-only checks (no sudo)
```bash
# who sets it and to what
systemctl show user.slice -p AllowedCPUs -p EffectiveCPUs
systemctl cat user.slice                      # every drop-in, in order (the last AllowedCPUs= wins)
cat /sys/fs/cgroup/user.slice/cpuset.cpus /sys/fs/cgroup/user.slice/cpuset.cpus.effective
grep -rn "AllowedCPUs\|cpuset\|11-13" ~/app/conf/resource_quotas/ 2>/dev/null
pgrep -af perfguard; systemctl list-units --all | grep -i perf
# every process allowed on 11-13 and its CPU over 10 s (our module; the budget stage prints the same)
cd ~/roplay_git && /data/roplay/venv/bin/python -m roplay.rally.cpu_budget --secs 10 --cores 11-13
# the whole machine, per core, to pick cores to add
/data/roplay/venv/bin/python -m roplay.rally.cpu_budget --secs 10 --cores 0-13 | head -3
# real-time threads per core (a core with vendor FIFO / RR threads stays the vendor's)
ps -eLo pid,tid,cls,rtprio,psr,pcpu,comm --sort=psr | awk '$3=="FF" || $3=="RR"'
cat /proc/interrupts | head -1; grep -i can /proc/interrupts
# the recorder: which unit runs it, and what it costs
pgrep -af dds_record; systemctl status $(pgrep -f dds_record | head -1) 2>/dev/null | head -3
```

## Vendor processes on 11-13
Measured 12-15 only in total (~0.9 core). The `budget` stage and the `cpu_budget` command above list them by name
with their CPU. Known from 11-23 (docs/research/teleop_plan_1211.md): `teleop_main_node`, `pico_adapter` and
`dds_record` run even at idle.
- `dds_record`: by its name a DDS topic recorder (format unknown, teleop_plan_1211.md). If the check shows it on 11-13
  with real CPU, stopping it for the session looks safe for play (we record our own data), but it is the vendor's and
  may feed their logs / fault reports: the user's call. Stop for one session (it comes back at boot):
  `sudo systemctl stop <its unit from the check above>`; back: `sudo systemctl start <unit>`.
- `teleop_main_node` / `pico_adapter`: vendor teleop (Quest / Pico). Not used during ping pong; same rule.
- `gdk_service`: never. Every GDK client needs it (ours too).

## Which cores to add
Never: **0** (CAN interrupts), **2, 9, 10** (the arm HAL). Candidates: **1, 3-8**. Take the two with the lowest busy %
in the 0-13 snapshot that carry no vendor FIFO / RR thread (the `ps -eLo` check). Two more cores is the ask: the
budget's Mac numbers put our play load at ~2.5-3.5 cores at full plan rate (watch ~1, tracker ~0.6, planner pool
0.5-1.7, control 0.3), on top of the vendor's 0.9.

## Widen, this boot only (sudo, gone at reboot)
```bash
sudo systemctl set-property --runtime user.slice AllowedCPUs=11-13,7,8     # example: 7 and 8 from the checks
systemctl show user.slice -p EffectiveCPUs                                  # reads 7-8,11-13
```
This rewrites the same runtime file perfguard wrote. If perfguard re-applies its quota while running (check:
`EffectiveCPUs` back at 11-13 a minute later), use the persistent form below.

## Widen across boots (sudo)
A drop-in in `/etc/systemd/system.control/` outranks `/run/systemd/system.control/` (systemd's load order: the
persistent `set-property` directory first), and among drop-ins the later file name wins a setting:
```bash
sudo mkdir -p /etc/systemd/system.control/user.slice.d
printf '[Slice]\nAllowedCPUs=\nAllowedCPUs=7-8,11-13\n' | sudo tee /etc/systemd/system.control/user.slice.d/60-roplay-AllowedCPUs.conf
sudo systemctl daemon-reload
systemctl show user.slice -p AllowedCPUs -p EffectiveCPUs
```
(`AllowedCPUs=` empty first resets anything set before, then the new list.) Check again after the next boot. If
perfguard writes the cgroup directly (`cpuset.cpus` back at 11-13 while `systemctl show` says otherwise), the quota
file is the place: back it up, then change its 11-13 to the new list:
`sudo cp ~/app/conf/resource_quotas/s1_cgX.conf{,.bak_1216}` and edit the line the grep above found.
Undo: `sudo rm /etc/systemd/system.control/user.slice.d/60-roplay-AllowedCPUs.conf && sudo systemctl daemon-reload`
(and restore the `.bak_1216` quota file if it was changed); at the next boot perfguard's 11-13 is back.

## After widening
Run `python scripts/play_rally_robot.py budget --session latest --plan-procs 1,2,3` again: the planner pool size is
picked by its plan p90 (more cores: 3 should win; on 11-13 alone, see the runbook's 12-16 compute rows).
