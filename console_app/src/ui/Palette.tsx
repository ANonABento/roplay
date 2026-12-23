/* The command palette (Cmd-K / Ctrl-K; plan console_redesign_1213 g4, M7; Linear's command menu, Raycast's danger zone).
   Every page, setting and robot action, from the action registry (lib/actions.ts, pure and tested).
   - Not a modal: the chrome (STOP and the three safety buttons) stays visible and clickable under it, and Esc still means STOP
     whenever something moves (chrome.ts, capture phase), then closes the palette.
   - A robot-motion action is a 1 s hold here too: hold Enter, or hold the row. A safety-key action presses that key's own
     slot (safety.ts makeHolds), so it does exactly what the key does; a held command (Start session, Play a skill) is
     sent after the hold and the robot checks it like the same command from any button.
   - The robot data it reads: GET /bench/status once each time it opens (which skills have a fresh rehearsal), nothing
     while closed. */
import { useEffect, useMemo, useRef, useState } from 'react'
import { Command } from 'cmdk'
import { get, goTo, set, useStore } from '../lib/store'
import { send } from '../lib/link'
import { cancelHold, press } from '../lib/safety'
import { getJson } from '../lib/http'
import { chromeState, primaryNow, startCmd, toggleDrawer, toggleFaults } from '../lib/chrome'
import { buildActions, GROUPS, isHold, matchScore, playables, type Action, type BenchStatus, type Playable, type UiId } from '../lib/actions'
import { paletteLabel } from '../lib/keymap'
import { LAYOUTS, LAYOUT_IDS, validPin } from '../lib/layouts'
import { pinLayout } from '../lib/layoutpin'
import { goBlock } from '../lib/navmap'
import { get3, setStrip } from '../world/store3'
import { HOLD_MS } from './HoldButton'
import './palette.css'

const PALETTE_LABEL = paletteLabel(/Mac|iPhone|iPad/.test(navigator.platform))
/** Page-side view keys the palette may press for the operator (a page's own key handler does the rest). Never a safety key. */
const VIEW_KEYS: Partial<Record<UiId, string>> = { cameras: 'c', readouts: 'i', trace: 't' }
const HOLD_SLACK_MS = 50  // a slot hold that ended this close to 1 s fired (makeHolds lets go, then sends)
const PAGE_SETTLE_MS = 80
const CHROME_FALLBACK_PX = 86  // the chrome's two rows, if it can't be measured  // after opening Live, before pressing its view key (its handlers mount)

const togglePalette = (on?: boolean) => set({ palette: on ?? !get().palette })

function pressViewKey(k: string) {
  if (get().screen !== 'Operate') goTo('live')
  setTimeout(() => dispatchEvent(new KeyboardEvent('keydown', { key: k })), PAGE_SETTLE_MS)
}

function runUi(id: UiId) {
  if (id === 'activity') return toggleDrawer(true)
  if (id === 'faults') return toggleFaults(true)
  if (id === 'keys') return set({ keysOpen: true })
  if (id.startsWith('layout:')) { pinLayout(id.slice('layout:'.length)); if (get().screen !== 'Operate') goTo('live'); return }
  if (id === 'cameras' && get().screen === 'Operate') return setStrip(!get3().strip)
  const k = VIEW_KEYS[id]
  if (k) pressViewKey(k)
}

/** A held command: the skill's rehearsal spec is read at the moment it fires (the robot compares it with the run's). */
async function sendHeld(a: Action): Promise<string | null> {
  if (a.run.kind !== 'hold') return null
  const args = { ...a.run.args }
  if (a.run.needs === 'spec') {
    try {
      const v = await getJson<{ spec?: unknown }>(`/bench/runs/${encodeURIComponent(String(args.run))}?from=${Number.MAX_SAFE_INTEGER}`)
      args.spec = v.spec
    } catch (e) { return `could not read the rehearsal: ${(e as Error).message}` }
  }
  send({ ...args, cmd: a.run.cmd })
  return null
}

/** The open palette (App.tsx loads this chunk on the first Cmd-K, and mounts it only while open). */
export function Palette() {
  // what the actions read: the safety state, the lease, a running look, the settings' names (redrawn on their change)
  const gate = useStore(s => s.gate), lost = useStore(s => s.lost), session = useStore(s => s.session), lease = useStore(s => s.lease), me = useStore(s => s.page)
  const info = useStore(s => s.setup.info) as Record<string, { label: string }> | undefined, faults = useStore(s => s.faults), pin = validPin(useStore(s => s.layoutPin))
  const nav = useStore(s => s.nav)
  const [skills, setSkills] = useState<Playable[]>([])
  const [q, setQ] = useState('')
  const [value, setValue] = useState('')
  const [holding, setHolding] = useState<string | null>(null)
  const [note, setNote] = useState<string | null>(null)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const slotHeld = useRef<{ id: string; slot: 'A' | 'B' | 'C'; t0: number } | null>(null)
  useEffect(() => { getJson<BenchStatus>('/bench/status').then(st => setSkills(playables(st)), () => setSkills([])) }, [])
  const actions = useMemo(() => {
    const cs = chromeState()
    return buildActions({
      safety: cs, fault: !!cs.fault, start: startCmd(), retry: primaryNow().id === 'retry',
      lease: { me, holder: lease?.holder ?? null }, looking: (session.looking_now as string | null | undefined) || null, skills,
      settings: [...Object.entries(info || {}).map(([key, v]) => ({ key, label: v.label })), { key: 'contact', label: 'Contact detection (vendor)' }],
      layouts: [{ id: 'auto', label: 'Auto (the task sets it)', on: !pin }, ...LAYOUT_IDS.map(id => ({ id, label: LAYOUTS[id].label, on: pin === id }))],
      nav: nav ? { places: nav.places.map(p => ({ name: p.name, blocked: goBlock({ nav, gate, homing: session.homing || null, linkLost: lost, place: p.name }) })),
        follow: goBlock({ nav, gate, homing: session.homing || null, linkLost: lost, place: null, follow: true }), moving: !!(nav.live && nav.job) } : undefined,
    })
  }, [gate, lost, session, lease, me, info, skills, faults, pin, nav])  // eslint-disable-line react-hooks/exhaustive-deps
  const byValue = useMemo(() => new Map(actions.map(a => [a.id, a])), [actions])
  const sel = byValue.get(value)
  // cmdk picks the first match when the text changes, not when rows arrive later (the bench status): then pick the best
  // match here, so Enter always means the row shown first
  useEffect(() => {
    if (sel && matchScore(q, sel.label, sel.keywords) > 0) return
    let best: Action | null = null, top = 0
    for (const [g] of GROUPS) for (const a of actions) if (a.group === g) { const sc = matchScore(q, a.label, a.keywords); if (sc > top) { top = sc; best = a } }
    if (best) setValue(best.id)
  }, [actions, q])  // eslint-disable-line react-hooks/exhaustive-deps

  const close = () => { endHold(); togglePalette(false) }
  function endHold() {
    if (timer.current) { clearTimeout(timer.current); timer.current = null }
    if (slotHeld.current) { cancelHold(slotHeld.current.slot); slotHeld.current = null }
    setHolding(null)
  }
  useEffect(() => { addEventListener('blur', endHold); return () => { removeEventListener('blur', endHold); endHold() } }, [])  // eslint-disable-line react-hooks/exhaustive-deps
  // a safety-key hold that fired (its slot let go while still held here) closes the palette; one dropped (the state moved
  // under it) stays open with why
  const slotHolding = useStore(s => slotHeld.current ? s.holding[slotHeld.current.slot] : false)
  const wasHolding = useRef(false)
  useEffect(() => {
    if (wasHolding.current && !slotHolding && slotHeld.current) {
      const fired = performance.now() - slotHeld.current.t0 >= HOLD_MS - HOLD_SLACK_MS
      slotHeld.current = null; setHolding(null)
      if (fired) { togglePalette(false); return }
      setNote('the hold was dropped: the robot\'s state changed under it')
    }
    wasHolding.current = slotHolding
  }, [slotHolding])  // eslint-disable-line react-hooks/exhaustive-deps

  /** Press: a tap acts now; a hold starts (released early = nothing sent). */
  function down(a: Action) {
    setNote(null)
    if (a.blocked) { setNote(a.blocked); return }
    if (a.run.kind === 'slot') {
      if (isHold(a)) { slotHeld.current = { id: a.id, slot: a.run.slot, t0: performance.now() }; setHolding(a.id); press(a.run.slot); return }
      press(a.run.slot); close(); return
    }
    if (a.run.kind === 'hold') {
      if (timer.current) return
      setHolding(a.id)
      timer.current = setTimeout(() => {
        timer.current = null; setHolding(null)
        sendHeld(a).then(err => { if (err) setNote(err); else close() })
      }, HOLD_MS)
      return
    }
    if (a.run.kind === 'send') { send({ cmd: a.run.cmd, ...(a.run.args || {}) }); close(); return }
    close()
    if (a.run.kind === 'goto') goTo(a.run.to)
    else runUi(a.run.id)
  }
  const up = () => { if (holding) { endHold(); setNote('let go before 1 s: nothing was sent') } }

  const groups = GROUPS.map(([g, title]) => [g, title, actions.filter(a => a.group === g)] as const).filter(x => x[2].length)
  const top = document.querySelector('header.cx')?.getBoundingClientRect().bottom ?? CHROME_FALLBACK_PX  // under the chrome, never over it
  return <div className="pk-wrap" style={{ top }} role="dialog" aria-label="Command palette" onPointerDown={e => { if (e.target === e.currentTarget) close() }}>
    <Command className="pk" label="Command palette" value={value} onValueChange={v => { setValue(v); if (holding) endHold() }} loop
      filter={(id, search) => { const a = byValue.get(id); return a ? matchScore(search, a.label, a.keywords) : 0 }}
      onKeyDown={e => {
        if (e.key === 'Enter' && sel && isHold(sel)) { e.preventDefault(); if (!e.repeat) down(sel) }  // (cmdk's own Enter is a tap)
      }}
      onKeyUp={e => { if (e.key === 'Enter') up() }}>
      <Command.Input className="pk-in" autoFocus value={q} onValueChange={setQ} placeholder={`A page, a setting or a robot action… (${PALETTE_LABEL})`} />
      <Command.List className="pk-list">
        <Command.Empty className="pk-empty">No match. Esc closes (and is STOP while something moves).</Command.Empty>
        {groups.map(([g, title, list]) => <Command.Group key={g} heading={title} className={'pk-g' + (g === 'motion' ? ' pk-danger' : '')}>
          {list.map(a => <Command.Item key={a.id} value={a.id} keywords={[a.label, ...(a.keywords || [])]} className={'pk-i' + (a.blocked ? ' pk-off' : '') + (holding === a.id ? ' pk-holding' : '')}
            data-action={a.id} data-blocked={a.blocked ? 'yes' : 'no'}
            onSelect={() => { if (!isHold(a)) down(a) }}
            onPointerDown={e => { if (e.button === 0 && isHold(a)) { e.preventDefault(); e.currentTarget.setPointerCapture?.(e.pointerId); down(a) } }}
            onPointerUp={() => { if (isHold(a)) up() }} onPointerCancel={() => { if (isHold(a)) endHold() }}
            style={{ ['--pk-hold-ms' as string]: HOLD_MS + 'ms' }}>
            {isHold(a) && <span className="pk-fill" />}
            <span className="pk-l">{a.label}</span>
            {a.blocked ? <span className="pk-why">{a.blocked}</span> : <span className="pk-h">{a.hint}</span>}
            {isHold(a) && <span className="pk-hold">hold</span>}
            {a.key && <kbd>{a.key}</kbd>}
          </Command.Item>)}
        </Command.Group>)}
      </Command.List>
      <div className="pk-foot" aria-live="polite">{note ? <b>{note}</b> : sel ? (sel.blocked ? <b>Not now: {sel.blocked}</b>
        : isHold(sel) ? <>Hold <kbd>Enter</kbd> (or the row) 1 s: {sel.hint}. The robot checks it again.</> : <><kbd>Enter</kbd> {sel.hint}</>)
        : 'Type to filter'}<span className="pk-fill2" /><kbd>Esc</kbd> close · STOP while moving</div>
    </Command>
  </div>
}
