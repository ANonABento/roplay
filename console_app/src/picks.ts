/* What the next Go live runs: persona, scenario (or a role with no scenario) and voice model, plus
   Setup's open tab. Kept per laptop (localStorage keys from the retired classic page, so old picks carry over). */
import { create } from 'zustand'
import { get as getState, type Scenario, type State } from './store'

export const shared = {
  get<T>(k: string, d: T): T { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v) } catch { return d } },
  set(k: string, v: unknown) { try { localStorage.setItem(k, JSON.stringify(v)) } catch { /* private window */ } },
}

export type Go = { scenario: string; role?: string }
export type Tab = 'sc' | 'per' | 'role' | 'pre' | 'pose' | 'llm' | 'audio'
interface Picks { persona: string | null; go: Go; tts: string; tab: Tab; accentN: number; copyN: number }

export const usePicks = create<Picks>(() => ({
  persona: shared.get('persona', null), go: shared.get('go', { scenario: 'counter_live' }),
  tts: '1.7b', tab: shared.get('setuptab', 'pre'), accentN: 0, copyN: 0,
}))
export const picks = {
  persona(id: string) { usePicks.setState({ persona: id }); shared.set('persona', id) },
  tab(t: Tab) { usePicks.setState({ tab: t }); shared.set('setuptab', t) },
  tts(v: string) { usePicks.setState({ tts: v }) },
  /** Open the picked persona's copy form (the roster's + card). */
  copy() { usePicks.setState(s => ({ copyN: s.copyN + 1 })) },
  /** Use a scenario for Go live (its own persona becomes the pick), or a role with no scenario. */
  use(id: string, role?: string) {
    const go: Go = id === 'live' ? { scenario: 'live', role } : { scenario: id }
    usePicks.setState({ go }); shared.set('go', go)
    const s = goScenario(getState(), go)
    if (s && !s.adhoc && s.persona && getState().personas.some(p => p.id === s.persona)) picks.persona(s.persona)
  },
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
export const roleName = (s: State, id?: string) => (s.roles.find(r => r.id === id) || {}).name || String(id || '').replace(/_/g, ' ')

export function goScenario(s: State, go: Go): Scenario | null {
  if (go.scenario === 'live') {
    const brain = ({ edge: 'tools', echo: 'echo' } as Record<string, string>)[(s.setup.settings || {}).brain] || 'llm'
    return { id: 'live', name: 'Live, no scenario', role: go.role || (s.roles[0] || {}).id || 'fast_food_counter', live: true, options: { brain, greet: 'auto', filler_after_s: 1.5 }, adhoc: true }
  }
  return s.scenarios.find(x => x.id === go.scenario && !x.error && x.live)
    || (go.scenario === 'counter_live' ? null : s.scenarios.find(x => x.id === 'counter_live' && x.live) || null)
}
export const goMode = (sc: Scenario | null) => sc ? (sc.options || {}).brain || 'llm' : 'llm'
/** The pick, or the scenario's own persona, or the first one. */
export function pickedPersona(s: State, p: Picks) {
  const sc = goScenario(s, p.go)
  return s.personas.find(x => x.id === p.persona) || s.personas.find(x => x.id === sc?.persona) || s.personas[0] || null
}
