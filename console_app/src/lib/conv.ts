/* The conversation, the log and the voice meters, built from the voice loop's log lines. Lines come
   fast (mic levels several times a second), so this is a mutable model; components re-read it when
   convVersion / logVersion change (at most once a frame). */
import { get, now, set } from './store'
import { scenarioOf } from './picks'
import { remainder, sod } from './split'
import type { Rehearse, Times } from './timing'
import { toolEndView, toolName } from './tools'
import { sightMarker, type SightRec } from './sight'

export interface LogLine { ts: string; lvl: 'info' | 'warn' | 'error' | string; src: string; msg: string; at?: number; ev?: any }
export interface Chip { t: string; cls?: 'warn' | 'play'; src?: string }
export interface Item {
  id: number; kind: 'cust' | 'bot' | 'partial' | 'sys' | 'err' | 'tools' | 'arm' | 'timing' | 'sight'; text: string; label?: string; ts?: string; chips: Chip[]
  times?: Times | null; reh?: Rehearse | null; at?: number
  status?: 'ok' | 'stop' | 'bad'; say?: string  // an arm item's end: how it went and the tool's own words
}
export interface Seg { k: 'c' | 'p' | 'x'; a: number; b?: number | null }
export type Phase = 'idle' | 'customer' | 'thinking' | 'speaking'

const MAX_ITEMS = 400, MAX_LOG = 3000, MAX_SIGHT = 300
let nextId = 1

export const model = {
  items: [] as Item[], log: [] as LogLine[], segs: [] as Seg[], phase: 'idle' as Phase,
  live: { persona: null as string | null, scenario: null as string | null, vocabN: null as number | null },
  errN: 0, heard: new Set<string>(),
  mic: null as null | { db: number; p: number }, micAt: 0, front: null as any, frontAt: 0,
  arm: null as null | { what: string; at: number },  // a tool running (the twin's or the real arm)
  timings: [] as Item[],  // the looks' stage times (look_times + the rehearsal after it), newest last
  sight: [] as SightRec[],  // every glance, skipped glance and note (the Sight panel), newest last
}
let partial: Item | null = null, lastBot: Item | null = null, lastCust: Item | null = null
let pendingFirst: number | null = null, pendingCut: Chip[] | null = null, awaitingReply = false, gaps: number[] = []
let llm1st: number | null = null, tts1st: number | null = null  // this turn's first token / first audio chunk (ms)
let wordRe: RegExp | null = null
/* the reply in progress: split into bubbles at each tool (12-04: one bubble held the words from before
   and after an 80 s fetch, and its "llm" time counted the fetch) */
let shown = '', curFirst: Item | null = null, prevFirst: Item | null = null, toolMs = 0, armItem: Item | null = null
let speakingSod: number | null = null, pendingWav: Chip[] = []

/* re-render at most once a frame */
let convDirty = false, logDirty = false, raf = 0
function bump(c: boolean, l: boolean) {
  convDirty ||= c; logDirty ||= l
  if (raf) return
  raf = requestAnimationFrame(() => {
    raf = 0
    const s = get()
    set({ convVersion: s.convVersion + (convDirty ? 1 : 0), logVersion: s.logVersion + (logDirty ? 1 : 0) })
    convDirty = logDirty = false
  })
}

function add(kind: Item['kind'], text: string, extra: Partial<Item> = {}): Item {
  const it: Item = { id: nextId++, kind, text, chips: [], ...extra }
  model.items.push(it)
  if (model.items.length > MAX_ITEMS) model.items.splice(0, model.items.length - MAX_ITEMS)
  return it
}
const chip = (it: Item | null, ...c: (string | Chip)[]) => { if (it) it.chips.push(...c.map(x => typeof x === 'string' ? { t: x } : x)) }
const sys = (label: string, text: string, ts: string, err = false) => add(err ? 'err' : label === 'tools' ? 'tools' : 'sys', text, { label, ts })
const openSeg = (k: 'c' | 'p') => [...model.segs].reverse().find(s => s.k === k && s.b == null)
function setPhase(p: Phase) { model.phase = p }

export function wordsFor(p: any, scenario: string | null): string[] {
  return (p && ((p.words_by_scenario || {})[scenario || ''] || p.words)) || []
}
function buildWordRe() {
  const p = get().personas.find(x => x.id === model.live.persona)
  const w = wordsFor(p, model.live.scenario).filter(Boolean).sort((a, b) => b.length - a.length)
  wordRe = w.length ? new RegExp('\\b(' + w.map(x => x.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')\\b', 'gi') : null
}
/** The persona's boost words found in a line, for highlighting; also counted as heard. */
export function splitWords(text: string): { t: string; hit: boolean }[] {
  if (!wordRe) return [{ t: text, hit: false }]
  const out: { t: string; hit: boolean }[] = []
  let i = 0
  for (const m of text.matchAll(wordRe)) {
    if (m.index! > i) out.push({ t: text.slice(i, m.index), hit: false })
    out.push({ t: m[0], hit: true }); i = m.index! + m[0].length
  }
  if (i < text.length) out.push({ t: text.slice(i), hit: false })
  return out
}
function noteHeard(text: string) { if (wordRe) for (const m of text.matchAll(wordRe)) model.heard.add(m[0].toLowerCase()) }

function reset() {
  model.items = []; model.segs = []; model.timings = []; model.sight = []; model.heard = new Set(); partial = lastBot = lastCust = null
  shown = ''; curFirst = prevFirst = armItem = null; toolMs = 0; pendingWav = []; model.arm = null
}

function line(L: LogLine, liveLine: boolean) {
  if (L.ev && L.ev.k === 'level') {  // the mic meter's few-a-second level (segment.py): the meter only, not the log
    const e = L.ev
    if (e.rms != null) { model.mic = { db: e.rms > 0 ? 20 * Math.log10(e.rms) : -99, p: e.p ?? 0 }; model.micAt = L.at || now(); bump(true, false) }
    return
  }
  model.log.push(L); if (model.log.length > MAX_LOG) model.log.shift()
  let c = false
  if (L.lvl === 'error') { model.errN++; sys('error', L.msg, L.ts, true); c = true }
  const e = L.ev
  if (!e) { bump(c, true); return }
  const at = L.at || now(), ts = (L.ts || '').slice(0, 8)
  c = true
  switch (e.k) {
    case 'persona':
      reset(); model.live.persona = e.persona; model.live.scenario = scenarioOf(e.scenario, e.role); buildWordRe()
      sys('persona', `${e.persona} · ${model.live.scenario || '—'}${e.brain === 'tools' ? ' · tool brain' : ''}`, ts); break
    case 'calls':
      if ((e.calls || []).length) sys('tools', e.calls.join('  ·  ') + (e.early_ms ? `  (started ${e.early_ms} ms early)` : ''), ts)
      if (lastCust && e.early_ms) chip(lastCust, `prefetch +${e.early_ms}ms`); break
    case 'vocab': model.live.vocabN = e.n; break
    case 'speech': model.segs.push({ k: 'c', a: at, b: null }); setPhase('customer'); if (!partial) partial = add('partial', '…'); break
    case 'partial': if (!partial) partial = add('partial', ''); partial.text = e.text || '…'; break
    case 'endturn': { const s = openSeg('c'); if (s) s.b = at; setPhase('thinking'); break }
    case 'heard': {
      const s = openSeg('c'); if (s) s.b = at
      if (partial) { model.items = model.items.filter(x => x !== partial); partial = null }
      if (!e.text) { setPhase('idle'); break }
      noteHeard(e.text)
      if (curFirst) prevFirst = curFirst
      shown = ''; curFirst = null; toolMs = 0; pendingWav = []; llm1st = tts1st = null
      lastCust = add('cust', e.text); chip(lastCust, `stt ${e.ms | 0}ms`, ...(e.lag_s != null ? [`lag ${Math.round(e.lag_s * 1e3)}ms`] : []))
      setPhase('thinking'); break
    }
    case 'recheck': sys('recheck', `${JSON.stringify(e.from)} → ${JSON.stringify(e.to)} ${e.why}`, ts); if (!e.kept) chip(lastCust, 're-checked'); break
    case 'gap': gaps.push(e.ms); c = false; break
    case 'replywav': {  // logged a few seconds after its audio: it may belong to the reply now playing
      const c: Chip = { t: `▶ as played ${e.s.toFixed(1)}s`, cls: 'play', src: '/replies/' + e.name }
      const w = sod(e.name)
      if (awaitingReply && w != null && speakingSod != null && w >= speakingSod - 0.5) { if (curFirst) chip(curFirst, c); else pendingWav.push(c) }
      else chip(prevFirst || lastBot, c)
      break
    }
    case 'tool': {
      if (e.state === 'start') {
        const rest = e.said ? remainder(e.said, shown) : ''
        if (rest) {  // the words before the tool get their own bubble
          lastBot = add('bot', rest); noteHeard(rest)
          if (!curFirst) { curFirst = lastBot; if (pendingFirst != null) chip(lastBot, `first audio ${pendingFirst.toFixed(2)}s`); chip(lastBot, ...pendingWav); pendingWav = [] }
          shown = e.said
        }
        model.arm = { what: toolName(e.what), at }
        armItem = add('arm', `${toolName(e.what)} …`, { label: 'arm', ts })
      } else if (e.state === 'progress') {
        if (armItem) armItem.text = `${toolName(e.what)} … ${e.s | 0} s`
      } else {  // the end (done / failed / stopped / error, with the tool's own words), or refused (never started)
        const v = toolEndView(e)
        if (e.state === 'end') toolMs += (e.s || 0) * 1e3
        model.arm = null
        const it = armItem || (v.tone !== 'ok' ? add('arm', '', { label: 'arm', ts }) : null)
        if (it) {
          if (v.drop) model.items = model.items.filter(x => x !== it)  // instant (order, act): the tools line has it
          else { it.text = v.text; it.status = v.tone; it.say = v.say }
        }
        armItem = null
      }
      break
    }
    case 'skip':
      if (partial) { model.items = model.items.filter(x => x !== partial); partial = null }
      // (the echo fix's drops: our own words heard back, a sentence already said in this reply)
      sys(/echo-dropped/.test(e.why) ? 'echo' : /said already/.test(e.why) ? 'repeat' : 'skip', e.why, ts)
      if (model.phase !== 'speaking') setPhase('idle'); break
    case 'speaking': speakingSod = sod(L.ts || ''); pendingFirst = e.first_s; pendingCut = null; awaitingReply = true; gaps = []; model.segs.push({ k: 'p', a: at, b: null }); setPhase('speaking'); break
    case 'reply': {
      const rest = remainder(e.text, shown)
      if (rest || !lastBot || !curFirst) { lastBot = add('bot', rest || e.text); noteHeard(rest || e.text) }
      if (!curFirst) { curFirst = lastBot; chip(lastBot, ...(pendingFirst != null ? [`first audio ${pendingFirst.toFixed(2)}s`] : [])) }
      chip(lastBot, ...pendingWav); pendingWav = []
      // the tools' time is the arm's, not the LLM's
      chip(lastBot, `llm ${Math.max(0, e.ms - toolMs) | 0}ms`, ...(llm1st != null ? [`llm 1st ${llm1st | 0}ms`] : []), ...(tts1st != null ? [`tts 1st ${tts1st | 0}ms`] : []),
        ...(toolMs >= 1e3 ? [`tools ${(toolMs / 1e3).toFixed(1)}s`] : []))
      llm1st = tts1st = null
      if (gaps.length) chip(lastBot, { t: `stutter: ${gaps.length} gap${gaps.length > 1 ? 's' : ''} · ${gaps.reduce((a, b) => a + b, 0)} ms silent`, cls: 'warn' })
      const H = get().health
      if (liveLine && H.gpu && H.gpu.pct > 85) chip(lastBot, { t: `GPU ${H.gpu.pct}% busy`, cls: 'warn' })
      if (pendingCut) chip(lastBot, ...pendingCut)
      prevFirst = curFirst
      gaps = []; pendingFirst = null; pendingCut = null; awaitingReply = false; break
    }
    case 'greet':  // the opening line (roplay.voice.greeting): which source wrote it
      lastBot = add('bot', e.text); noteHeard(e.text); chip(lastBot, `greeting · ${e.source || '?'}`); break
    case 'done': { const s = openSeg('p'); if (s) s.b = at; setPhase('idle'); break }
    case 'cut': {  // the reply's text is logged after the cut: hold the chips for it
      const chips: Chip[] = [{ t: 'barge-in', cls: 'warn' }, { t: e.heard ? `cut after ${JSON.stringify(e.heard.split(' ').slice(-3).join(' '))}` : 'cut before any word' }]
      if (awaitingReply) pendingCut = chips; else chip(lastBot, ...chips)
      const s = openSeg('p'); if (s) s.b = at
      model.segs.push({ k: 'x', a: at }); setPhase('idle'); sys('barge', `cut after ${e.after_s}s`, ts); break
    }
    case 'barge': if (/over the robot/.test(e.msg)) model.segs.push({ k: 'x', a: at }); sys('barge', e.msg, ts); break
    case 'lag': sys('lag', e.msg, ts); break
    case 'look_times': {  // a look's stages (eyes_look.log_stages): its own row, the rehearsal joins it
      const it = add('timing', e.look ? `look ${e.look}` : 'look', { label: 'timing', ts, times: e.times || {}, reh: null, at })
      model.timings.push(it); if (model.timings.length > 20) model.timings.shift()
      break
    }
    case 'rehearse_times': {  // the rehearsal after a look (rehearsed._timing_line): onto the newest look without one
      const reh = { plan_s: e.plan ?? null, rehearse_s: e.rehearse ?? null, total_s: e.total ?? null, tries: e.tries ?? 1, ok: e.ok, item: e.item }
      const last = model.timings[model.timings.length - 1]
      if (last && !last.reh && at - (last.at || 0) < 600) { last.reh = reh; last.text += ` → ${e.item} ${e.ok ? 'PASS' : 'FAIL'}` }
      else { const it = add('timing', `rehearsal ${e.item} ${e.ok ? 'PASS' : 'FAIL'}`, { label: 'timing', ts, times: null, reh, at }); model.timings.push(it) }
      break
    }
    case 'sight': {  // a glance (a brain turn by sight), a skipped one, or the pose watcher's note (roplay.orchestrator.sight)
      const r: SightRec = { ...e, ts }
      delete (r as any).k
      model.sight.push(r); if (model.sight.length > MAX_SIGHT) model.sight.shift()
      const m = sightMarker(r)
      if (m) { const it = add('sight', m, { label: 'saw', ts }); if (r.latency_ms != null) chip(it, `glance ${r.latency_ms} ms`); if (r.why && r.why !== 'period') chip(it, r.why) }
      break
    }
    case 'mic': if (now() - model.micAt > 3) model.mic = { db: e.rms > 0 ? 20 * Math.log10(e.rms) : -99, p: e.p ?? 0 }; break  // (a 10 s peak: only when no live level)
    case 'llm1st': if (llm1st == null && e.ms != null) llm1st = e.ms; c = false; break
    case 'tts1st': if (tts1st == null && e.ms != null) tts1st = e.ms; c = false; break
    case 'front': model.front = { ...(model.front || {}), ...e }; model.frontAt = at; break
    default: c = false
  }
  while (model.segs.length > 200) model.segs.shift()
  bump(c, true)
}

export const conv = {
  line,
  /** hello: the log so far. The persona line goes first so the boost-word highlight is ready. */
  history(lines: LogLine[]) {
    reset(); model.log = []; model.errN = 0; model.phase = 'idle'
    const pl = [...lines].reverse().find(l => l.ev && l.ev.k === 'persona')
    if (pl) { model.live.persona = pl.ev.persona; model.live.scenario = scenarioOf(pl.ev.scenario, pl.ev.role); buildWordRe() }
    for (const l of lines) line(l, false)
    setPhase('idle'); bump(true, true)
  },
  persona() { buildWordRe(); bump(true, false) },
}
