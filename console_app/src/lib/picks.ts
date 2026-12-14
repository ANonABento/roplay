/* What the next Go live runs: two choices, the scenario (what the robot does) and the persona (who it
   is), plus the arm (twin / real, for the scenarios that move one) and the voice model, plus Setup's open
   tab. Kept per laptop (localStorage keys from the retired classic page, so old picks carry over). The arm is kept
   too (user 12-13: remembered across reloads; the chrome shows REAL in violet, never red); picking another scenario
   puts it back to the twin. */
import { create } from 'zustand'
import { type Scenario, type State } from './store'

export const shared = {
  get<T>(k: string, d: T): T { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v) } catch { return d } },
  set(k: string, v: unknown) { try { localStorage.setItem(k, JSON.stringify(v)) } catch { /* private window */ } },
}

export type Go = { scenario: string }
export type Arm = 'twin' | 'real'
export type Tab = 'sc' | 'per' | 'pre' | 'skills'  // the Session page's side sheet ('pre': none); 'skills': the skill-set drawer (M6b)
interface Picks { persona: string | null; go: Go; arm: Arm; tts: string; tab: Tab; accentN: number; copyN: number }

/** The scenarios that move an arm: Go live asks twin or real. */
export const ARM_SCENARIOS = ['cleanup', 'ping_pong', 'social']
// old scenario / role names (before 12-04: roles folded into 4 scenarios) -> the scenario now
const OLD_SCENARIO: Record<string, string> = { chat_only: 'default', counter_live: 'fast_food', counter_rush: 'fast_food', counter_change_of_mind: 'fast_food', table_live: 'cleanup', tidy_live: 'cleanup', ping_pong_live: 'ping_pong' }
const OLD_ROLE: Record<string, string> = { default: 'default', fast_food_counter: 'fast_food', table_clear: 'cleanup', tidy_up: 'cleanup', ping_pong: 'ping_pong' }
/** A scenario id from a new or an old scenario / role name (a voice loop's log line, a kept pick). */
export const scenarioOf = (scenario?: string | null, role?: string | null): string | null =>
  scenario && scenario !== 'live' ? OLD_SCENARIO[scenario] || scenario : role ? OLD_ROLE[role] || role : null
const keptGo = (g: any): Go => ({ scenario: scenarioOf(g?.scenario, g?.role) || 'fast_food' })
const keptTab = (t: any): Tab => t === 'role' ? 'sc' : t === 'sc' || t === 'per' || t === 'skills' ? t : 'pre'

export const usePicks = create<Picks>(() => ({
  persona: shared.get('persona', null), go: keptGo(shared.get('go', null)), arm: shared.get<Arm>('arm', 'twin') === 'real' ? 'real' : 'twin',
  tts: '1.7b', tab: keptTab(shared.get('setuptab', 'pre')), accentN: 0, copyN: 0,
}))
export const picks = {
  persona(id: string) { usePicks.setState({ persona: id }); shared.set('persona', id) },
  tab(t: Tab) { usePicks.setState({ tab: t }); shared.set('setuptab', t) },
  tts(v: string) { usePicks.setState({ tts: v }) },
  /** Open the picked persona's copy form (the roster's + card). */
  copy() { usePicks.setState(s => ({ copyN: s.copyN + 1 })) },
  /** Use a scenario for Go live (the persona stays as picked; the arm goes back to the twin). */
  use(id: string) {
    const go: Go = { scenario: id }
    usePicks.setState({ go, arm: 'twin' }); shared.set('go', go); shared.set('arm', 'twin')
  },
  arm(a: Arm) { usePicks.setState({ arm: a }); shared.set('arm', a) },
  accent(id: string, c: string) { shared.set('accent:' + id, c); usePicks.setState(s => ({ accentN: s.accentN + 1 })) },
}

export const BRAIN_WORD: Record<string, string> = { tools: 'Tool brain (Gemma, Edge-LLM)', llm: 'Chat only (no tools)', echo: 'Echo (no LLM)' }
export const SWATCH = ['#ec4899', '#b45309', '#1e3a8a', '#7c3aed', '#0e7490', '#be123c', '#52525b', '#18181b']  // emerald left out: it means "OK"
const DEFAULT_ACCENT: Record<string, string> = { default: '#52525b', rookie: '#ec4899', burnout: '#b45309', hothead: '#7c3aed', synthetic: '#1e3a8a' }
export function accent(id: string | null | undefined, personas: { id: string; base?: string }[]): string {
  if (!id) return DEFAULT_ACCENT.default
  const v = shared.get<string | null>('accent:' + id, null)
  return v || DEFAULT_ACCENT[id] || DEFAULT_ACCENT[(personas.find(p => p.id === id) || {}).base || ''] || SWATCH[0]
}
export const short = (n?: string) => String(n || '').replace(/^The /, '')
export const hasArm = (sc: Scenario | null | undefined) => !!sc && ARM_SCENARIOS.includes(sc.id)

export function goScenario(s: State, go: Go): Scenario | null {
  return s.scenarios.find(x => x.id === go.scenario && !x.error)
    || s.scenarios.find(x => x.id === 'fast_food' && !x.error) || null
}
export const goMode = (sc: Scenario | null) => sc ? (sc.options || {}).brain || 'llm' : 'llm'
/** The pick, or the neutral default, or the first one. */
export function pickedPersona(s: State, p: Picks) {
  return s.personas.find(x => x.id === p.persona) || s.personas.find(x => x.id === 'default') || s.personas[0] || null
}
