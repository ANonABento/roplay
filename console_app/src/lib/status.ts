/* Status: one row per thing that can be wrong, worst first in the top-bar pill. */
import type { Level, State } from './store'
import { now } from './store'
import { model } from './conv'
import { feed } from './feed'
import { pedalItem } from './pedal'
import { baseItem } from './base'
import { hbCause, hbLevel, hbText } from './heartbeat'

export type Item = [name: string, level: Level, text: string]
export const rank: Record<Level, number> = { ok: 0, warn: 1, bad: 2 }

export function statusItems(s: State): Item[] {
  const it: Item[] = [], H = s.health, p = H.procs || {}, gate = s.gate, lost = s.lost
  it.push(['Link', lost ? 'bad' : (s.rtt ?? 0) > 150 ? 'warn' : 'ok', lost ? 'lost' : s.rtt == null ? '…' : s.rtt + ' ms'])
  // the dead-man's worst gap of the last minute, as the robot counted it (heartbeat.ts, r3): seen before START
  const hb = s.lease?.hb, hl = lost ? 'bad' : hbLevel(hb)
  it.push(['Heartbeat', hl, lost ? 'no link' : hbText(hb) + (hb && hl !== 'ok' ? ' · ' + hbCause(hb, s.page) : '')])
  it.push(['Motion gate', !gate || gate[0] === 'start' ? 'ok' : gate[0] === 'pause' ? 'warn' : 'bad', !gate ? 'open' : gate[0] + ' · ' + gate[1]])
  const R = H.robot || {}, rh = R.health, pw = R.power
  it.push(['Robot data', R.feed === 'running' ? 'ok' : R.feed === 'down' ? 'bad' : 'warn',
    R.feed === 'running' ? `feed running${R.cpu != null ? ' · ' + R.cpu + '% cpu' : ''}` : R.feed === 'down' ? 'down · ' + (R.why || '?')
      : R.feed === 'starting' ? 'starting' : R.feed === 'restart' ? 'restarting (shedding odometry)' : R.feed ? 'off' : '…'])
  if (R.feed === 'running') {
    const es: string[] = rh ? Object.entries(rh.estop || {}).filter(([, v]) => v).map(([k]) => k.replace('_', ' ') + ' e-stop') : []
    it.push(['Robot', !rh ? 'warn' : es.length || rh.errors.length ? 'bad' : 'ok',
      !rh ? 'no report' : es.length ? es.join(', ') : rh.errors.length ? rh.errors[0] + (rh.errors.length > 1 ? ` (+${rh.errors.length - 1})` : '') : 'no errors'])
    if (pw && pw.soc != null) it.push(['Battery', pw.soc < 20 ? 'bad' : pw.soc < 35 || (pw.faults || []).length ? 'warn' : 'ok',
      `${pw.soc.toFixed(0)}% · ${pw.charging ? 'charging' : pw.plug === 1 ? 'charger plugged in' : 'on battery'} · ${pw.v} V`])
    else if (pw && pw.err) it.push(['Battery', 'warn', 'no reading · ' + pw.err])
    const ped = pedalItem(pw)  // the e-stop pedal and its fault (feed.py power): a fault is shown as bad, plainly
    if (ped) it.push(ped)
    const base = baseItem(pw && pw.base)  // could the base take a move (feed.py power.base = g2base.readiness)
    if (base) it.push(base)
  }
  it.push(['Voice loop', p.voice ? 'ok' : 'bad', p.voice ? 'running' : 'not running'])
  const fresh = model.frontAt && now() - model.frontAt < 45, f = model.front
  it.push(['Voice board', !p.voice ? 'warn' : f && f.link === 'up' && fresh ? 'ok' : f ? 'bad' : 'warn',
    f ? (f.link === 'up' && fresh ? `link up · ${f.cpu ?? '–'}% cpu` : 'link down') : 'no report yet'])
  const l = sessionLlm(s)
  it.push(['LLM', l.ok ? (l.ms > 500 ? 'warn' : 'ok') : 'bad', l.none ? 'not used (echo brain)' : l.ok ? `${l.model || 'local'} · ${l.ms} ms` : 'not responding'])
  it.push(['TTS', p.tts ? 'ok' : 'warn', p.tts ? 'sidecar running' : 'sidecar down (fallback voice)'])
  if (H.gpu) it.push(['Thor GPU', H.gpu.pct > 90 ? 'warn' : 'ok', `${H.gpu.pct}% · ${H.gpu.temp}°C`])
  if (H.cpu != null) it.push(['Thor CPU 11–13', H.cpu > 85 ? 'warn' : 'ok', `${H.cpu.toFixed(0)}%`])
  if (H.console_cpu != null) {
    const c = H.console_cpu + (R.cpu || 0)
    it.push(['Console cost', c > 25 ? 'warn' : 'ok', `${c.toFixed(1)}% of a core · console ${H.console_cpu}%${R.cpu != null ? ' · feed ' + R.cpu + '%' : ''}`])
  }
  return it
}

/** The LLM the running session talks to: a tool-brain session uses Edge-LLM, not the chat brain's
 *  server (llama.cpp), so "LLM down" must not come from the wrong one. */
export function sessionLlm(s: State): any {
  const H = s.health
  if (s.session.live && s.session.mode === 'tools') { const e = (H.llms || {}).edge; if (e) return { ...e, model: (H.running || {}).edge || e.model } }
  return H.llm || {}
}

export function worst(it: Item[]): Item { return it.reduce((w, x) => rank[x[1]] > rank[w[1]] ? x : w, it[0]) }

export function pillText(s: State, it: Item[]): string {
  const w = worst(it), n = it.filter(x => x[1] !== 'ok').length
  return s.gate === undefined && s.lost ? 'Connecting' : n === 0 ? `All OK · ${s.rtt ?? '–'}ms` : n === 1 ? `${w[0]}: ${w[2]}` : `${n} issues · ${w[0]}`
}

/* ---- Preflight (Setup): what must be true before Go live / START */
export const AT_TOL = 0.03  // rad, as home.py
export const jname = (n: string) => n.replace(/^idx\d+_/, '').replace(/_joint/, ' j').replace(/_/g, ' ')
export function poseOff(j: Record<string, number> | undefined): [string, number] | null {
  const a = feed.armsNow()
  if (!a || !j) return null
  const d = Object.entries(j).filter(([n]) => n in a).map(([n, q]) => [n, Math.abs(a[n] - q)] as [string, number]).sort((x, y) => y[1] - x[1])
  return d.length ? d[0] : null
}

/** brain: the brain the picked scenario runs ('tools' -> Edge-LLM, 'echo', else the chat brain). */
export function preflight(s: State, mode?: string): Item[] {
  const H = s.health, gate = s.gate
  const it = statusItems(s).filter(x => !['Console cost', 'Thor CPU 11–13', 'Motion gate'].includes(x[0]) && (s.session.live || !['Voice loop', 'Voice board'].includes(x[0])))
  const S = s.setup.settings || {}, sp = S.start_pose, pz = (s.setup.poses || {})[sp]
  // (open is the normal state of a live session: not a thing to fix; dogfood 12-14)
  it.splice(1, 0, ['Motion gate', !gate ? (s.session.live ? 'ok' : 'warn') : gate[0] === 'stop' ? 'warn' : 'ok',
    !gate ? (s.session.live ? 'open: the session runs' : 'open (a task is running)') : gate[0] === 'start' ? 'START: ready' : gate[0] + ' · ' + gate[1]])
  it.push(['Start pose', pz ? 'ok' : 'bad', pz ? `'${sp}' · saved ${pz.saved || '?'}` : `'${sp}' not saved`])
  if (pz) {
    const w = poseOff(pz.joints)
    it.push(['Arms at start pose', w == null ? 'warn' : w[1] < AT_TOL ? 'ok' : 'warn',
      w == null ? 'no joint reading' : w[1] < AT_TOL ? `yes · worst ${(w[1] * 1000).toFixed(0)} mrad` : `no · ${jname(w[0])} ${(w[1] * 1000).toFixed(0)} mrad off`])
  }
  const bid = mode === 'tools' ? 'edge' : mode === 'echo' ? 'echo' : S.brain
  const b = (s.setup.brains || []).find((x: any) => x.id === bid), bl = (H.llms || {})[bid]
  if (b) it.push(['Brain', b.id === 'echo' ? 'warn' : bl && bl.ok ? 'ok' : b.id === 'local' ? 'warn' : 'bad',
    `${mode === 'tools' ? 'Tool brain: ' : ''}${b.name} · ` + (b.id === 'echo' ? 'no LLM: repeats what it hears' : bl && bl.ok ? `${(H.running || {})[b.id] || bl.model || 'up'} · ${bl.ms} ms`
      : b.id === 'local' ? 'down · Start session starts it' : "not running · it starts at boot (a few minutes); if it stays down: systemctl --user start roplay-edgellm")])
  if (H.disk) it.push(['Disk', H.disk.free_gb < 1 ? 'bad' : H.disk.free_gb < 5 ? 'warn' : 'ok', `${H.disk.free_gb} GB free · ${H.disk.pct}% used`])
  if (H.gpu) it.push(['GPU temperature', H.gpu.temp > 85 ? 'warn' : 'ok', `${H.gpu.temp}°C`])
  return it.filter(x => x[0] !== 'LLM' && x[0] !== 'Thor GPU')
}

export const FIX: Record<string, string> = {
  'Link': 'Check the ssh tunnel (scripts/console.sh).',
  'Heartbeat': 'A gap at the dead-man (0.5 s) stops a run: use Chrome with this tab open, start the heartbeat helper (scripts/console.sh beater), check the Wi-Fi, keep the laptop awake. The control chip (♥) shows where the gap came from.', 'Motion gate': 'STOPPED: RESET drives the arms to the start pose; then START.',
  'Robot data': 'The console restarts the feed by itself; see $ROPLAY_DATA/feed/feed.err.', 'Robot': 'Release the e-stop / clear the error on the robot before START.',
  'Battery': 'Charge before a long session.', 'Base': 'Charger in: unplug it to drive. Task not idle: let the remote / old task end (never loop retries); stuck in 6 (cancelling) or a chassis error / rail off: power-cycle (main switch off ~30 s), see docs/research/base_motion_debug_1208.md.', 'E-stop pedal': 'Pressed: release it (and the arm e-stops) before START. A fault: check the pedal and its cable; until it reads 0 do not rely on it to stop the robot.', 'Start pose': 'Put the arms where they should start and save the pose.', 'Arms at start pose': 'RESET drives them there; START refuses until they are.',
  'Brain': 'Edge-LLM: systemctl --user start roplay-edgellm on the Thor (log /data/roplay/edgellm/serve.log); else pick another brain.', 'TTS': 'Start session starts it; until then the fallback voice speaks.', 'Disk': 'Free space in $ROPLAY_DATA (sessions/, turns/, logs/).',
  'GPU temperature': 'Let it cool; check the fan.', 'Voice loop': 'Start session starts it.', 'Voice board': 'Check the voice board link.',
}
