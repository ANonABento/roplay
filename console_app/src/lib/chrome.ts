/* The v2 chrome's glue (plan console_redesign_1213 e1/e3, user 12-13): the live state the rules read, Start session
   (one path for the Session page's Start button and the G key), the Esc = STOP key and the Activity key. Since 12-15
   the chrome's buttons are the old three safety slots (safety.ts) plus STOP; primaryAction is what Start reads. The rules themselves are pure (rules.ts primaryAction / escStops / pauseOn, tested); the safety keys
   Space / R / E and the holds stay in safety.ts, unchanged. The robot decides every command. */
import { get, go, set, type State } from './store'
import { linkLost, send } from './link'
import { setNavAfter } from './safety'
import { escStops, primaryAction, type ChromeState, type Primary } from './rules'
import { goScenario, hasArm, pickedPersona, usePicks } from './picks'
import { faultActive } from './faults'
import { PALETTE_KEY } from './keymap'

/** A fault the robot still reports (the server's FaultWatch, M3: shelved ones too -- shelving only silences); before
 *  the first fault list arrives, the feed's health as it is. */
export function robotFault(s: State): boolean {
  if (s.faults) return faultActive(s.faults)
  const rh = ((s.health.robot || {}) as any).health
  return !!rh && ((rh.errors || []).length > 0 || Object.values(rh.estop || {}).some(Boolean))
}
export const toggleFaults = (on?: boolean) => set({ faultsOpen: on ?? !get().faultsOpen, ...(on ?? !get().faultsOpen ? { drawer: false } : {}) })

export function chromeState(s: State = get()): ChromeState {
  return { gate: s.gate, session: s.session, lost: linkLost(), fault: robotFault(s) }
}
export const primaryNow = (s: State = get()): Primary => primaryAction(chromeState(s))

/** What Start session would send now, or why not (and where to fix it). */
export function startCmd(s: State = get()): { cmd: Record<string, unknown> } | { why: string } {
  const p = usePicks.getState(), sc = goScenario(s, p.go), persona = pickedPersona(s, p)
  if (s.session.live || s.session.busy) return { why: 'a session is already running' }
  if (!persona || !sc) return { why: 'pick a persona and a scenario on the Session page' }
  return { cmd: { cmd: 'golive', persona: persona.id, scenario: sc.id, ...(hasArm(sc) ? { arm: p.arm } : {}), tts: p.tts } }
}
/** Retry the failed start from its failed step (M5): the server starts the failed attempt's own picks again and keeps
 *  what still holds (a RESET with the gate still at START). */
export function retrySession() {
  setNavAfter('Operate')
  send({ cmd: 'golive', retry: true } as any)
}
/** Start session: sends it when the picks are complete, else opens the Session page (Setup) to finish them. */
export function startSession() {
  const c = startCmd()
  if ('why' in c) { go('Setup'); return }
  setNavAfter('Operate')
  send(c.cmd as any)
}

export const toggleDrawer = (on?: boolean) => set({ drawer: on ?? !get().drawer, ...(on ?? !get().drawer ? { faultsOpen: false } : {}) })

/* Keys the chrome owns. Esc = STOP whenever something moves or may move (capture phase: before any page's Esc),
   and it still closes what is open (the palette too). ` = Activity. G = Start session (no session running).
   Cmd-K / Ctrl-K = the command palette. */
const typing = (t: EventTarget | null) => {
  const el = t as HTMLElement | null
  return !!el && !(el as HTMLInputElement).readOnly && (el.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName))
}
addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    if (escStops(chromeState())) send('stop')  // never blocked by a field: STOP only ever makes things safer
    if (get().drawer || get().faultsOpen || get().palette) set({ drawer: false, faultsOpen: false, palette: false })
    return
  }
  // the command palette (M7): Cmd-K / Ctrl-K anywhere, even in a field (it moves nothing by itself)
  if ((e.metaKey || e.ctrlKey) && !e.altKey && e.key.toLowerCase() === PALETTE_KEY) { e.preventDefault(); e.stopImmediatePropagation(); set({ palette: !get().palette }); return }
  if (typing(e.target) || e.ctrlKey || e.metaKey || e.altKey || e.repeat) return
  if (e.key === '`') { e.preventDefault(); toggleDrawer(); return }
  if (e.key.toLowerCase() === 'g') {  // as the Session bar's button: whenever no session runs (its first step is RESET)
    const s = get()
    if (!s.session.live && !s.session.busy) { e.stopImmediatePropagation(); if (primaryNow(s).id === 'retry') retrySession(); else startSession() }
  }
}, true)
