/* Personas: the roster, and the picked one's settings. Edit saves to the robot ($ROPLAY_DATA) for the
   next Go live; ↺ puts one setting back to the config's; Duplicate makes an editable copy. */
import { useEffect, useRef, useState } from 'react'
import { send } from '../../lib/link'
import { useStore, type Persona, type PField } from '../../lib/store'
import { accent, BRAIN_WORD, goMode, goScenario, pickedPersona, picks, short, SWATCH, usePicks, shared } from '../../lib/picks'
import { model } from '../../lib/conv'
import { Prose } from '../../ui/util'

const USE: Record<string, [string, string]> = {
  live: ['live', 'Acts in the live voice loop and face'], brain: ['tools brain', 'Acts through the tool brain (its prompt and tools): live when the session runs the tool brain'],
  motion: ['motion · not yet', 'For the motion lane: nothing on the robot reads it yet'], twin: ['sim only', 'Read by the sim / bench, not on the robot yet'], off: ['off', 'Not used (see help)'],
}
const getp = (o: any, p: string) => p.split('.').reduce((a, k) => a == null ? undefined : a[k], o)
const rgbHex = (v: any) => Array.isArray(v) ? '#' + v.map(c => (+c).toString(16).padStart(2, '0')).join('') : '#000000'
const hexRgb = (h: string) => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16))
const same = (a: any, b: any) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null) || ((a ?? '') === '' && (b ?? '') === '') || (Array.isArray(a) && !a.length && b == null)

function Value({ f, v }: { f: PField; v: any }) {
  if (v == null || v === '' || (Array.isArray(v) && !v.length)) return <span className="none">—</span>
  if (f.kind === 'bool') return <>{v ? 'yes' : 'no'}</>
  if (f.kind === 'lines') return <>{(v as string[]).map((x, i) => <div key={i}>“{x}”</div>)}</>
  if (f.kind === 'rgb') return <><span style={{ display: 'inline-block', width: 14, height: 14, borderRadius: 3, verticalAlign: -2, background: rgbHex(v) }} /> <span className="mono">{v.join(', ')}</span></>
  if (f.kind === 'choice') return <span className="mono">{String(v).replace(/_/g, ' ')}</span>
  if (f.kind === 'number' || f.kind === 'int') return <span className="mono">{String(v)}</span>
  if (f.kind === 'longtext') return <Prose text={String(v)} />
  return <>{String(v)}</>
}
/** An editor for one setting; reports the value as the server wants it (null = unset). */
function Input({ f, v, onChange }: { f: PField; v: any; onChange: (x: any) => void }) {
  const stop = (e: React.KeyboardEvent) => e.stopPropagation()  // typing never moves the robot or switches screens
  if (f.kind === 'bool') return <input type="checkbox" checked={!!v} onChange={e => onChange(e.target.checked)} />
  if (f.kind === 'choice') return <select value={String(v ?? '')} onChange={e => onChange(e.target.value)} onKeyDown={stop}>
    {(f.choices || []).map(c => <option key={c} value={c}>{c === '' ? '—' : c.replace(/_/g, ' ')}</option>)}</select>
  if (f.kind === 'number' || f.kind === 'int') return <input type="number" value={v ?? ''} min={f.min} max={f.max} step={f.step ?? (f.kind === 'int' ? 1 : 'any')} onKeyDown={stop}
    onChange={e => onChange(e.target.value === '' ? null : Number(e.target.value))} />
  if (f.kind === 'lines') return <textarea placeholder="one per line" defaultValue={(v || []).join('\n')} onKeyDown={stop}
    onChange={e => onChange(e.target.value.split('\n').map(x => x.trim()).filter(Boolean))} />
  if (f.kind === 'longtext') return <textarea maxLength={f.max || 4000} value={v ?? ''} onKeyDown={stop} onChange={e => onChange(e.target.value)} />
  if (f.kind === 'rgb') return <span style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
    <input type="color" value={rgbHex(v)} onChange={e => onChange(hexRgb(e.target.value))} />
    <label className="hint"><input type="checkbox" checked={v != null} onChange={e => onChange(e.target.checked ? hexRgb(rgbHex(v)) : null)} /> set</label></span>
  return <input type="text" value={v ?? ''} maxLength={f.max || 200} spellCheck={false} onKeyDown={stop} onChange={e => onChange(e.target.value)} />
}

function Tags({ p }: { p: Persona & Record<string, any> }) {
  const s = useStore()
  return <>{p.mood && <span className="tagp acc">{p.mood}</span>}
    {p.id === model.live.persona && s.session.live && <span className="tagp live">live</span>}
    {p.base && <span className="tagp">copy of {p.base}</span>}
    {(p.edited || []).length > 0 && !p.base && <span className="tagp">edited</span>}
    {p.voice?.locked && <span className="tagp">voice locked</span>}
    {p.error && <span className="tagp bad">broken</span>}</>
}

function Detail({ p }: { p: Persona & Record<string, any> }) {
  const s = useStore(), pk = usePicks()
  const [edit, setEdit] = useState(false), [del, setDel] = useState(false), [copy, setCopy] = useState(false)
  const [draft, setDraft] = useState<Record<string, any>>({})
  const [speaking, setSpeaking] = useState(false)
  const [open, setOpen] = useState<Record<string, boolean>>(() => shared.get('pgroups', { Character: true, Behaviour: true }))
  const copyName = useRef<HTMLInputElement>(null)
  useEffect(() => { setEdit(false); setDel(false); setCopy(false); setDraft({}) }, [p.id])
  useEffect(() => { setSpeaking(false) }, [s.saidN])
  useEffect(() => { if (copy) copyName.current?.focus() }, [copy])
  const copySeen = useRef(pk.copyN)  // only a new press opens it, not coming back to the tab
  useEffect(() => { if (pk.copyN !== copySeen.current) { copySeen.current = pk.copyN; setCopy(true); setEdit(false) } }, [pk.copyN])
  useEffect(() => { if (!del) return; const t = setTimeout(() => setDel(false), 3000); return () => clearTimeout(t) }, [del])

  const a = accent(p.id, s.personas), n = short(p.name), busy = !!s.session.busy || s.session.live
  const mode = goMode(goScenario(s, pk.go)), S = p.settings || {}, ed = new Set<string>(p.edited || [])
  const greet = p.greet || goScenario(s, pk.go)?.job?.greeting || 'Hi there! How can I help?'
  const save = () => {
    const set: Record<string, any> = {}
    for (const [path, v] of Object.entries(draft)) if (!same(v, getp(S, path))) set[path] = v
    if (Object.keys(set).length) send({ cmd: 'persona_edit', id: p.id, set })
    setEdit(false); setDraft({})
  }
  const makeCopy = () => {
    const nm = copyName.current?.value.trim() || `${n} 2`
    let id = nm.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 36) || 'persona'
    while (s.personas.some(x => x.id === id)) id = id.replace(/_\d+$/, '') + '_' + (+((id.match(/_(\d+)$/) || [0, 1])[1]) + 1)
    send({ cmd: 'persona_copy', from: p.id, id, name: nm }); picks.accent(id, a); picks.persona(id); setCopy(false); setEdit(true)
  }
  return (
    <aside className="hero" style={{ ['--a' as any]: a }}>
      <div className="hhead"><div className="av">{n[0] || '?'}</div><div style={{ minWidth: 0 }}><h3>{p.name}</h3><div className="tags"><Tags p={p} /></div></div></div>
      <div className="hbody">
        {p.error && <div className="note warn">{p.error}</div>}
        {p.summary && <div style={{ color: 'var(--mute)' }}>{p.summary}</div>}
        <div className="quote"><span>greeting</span>“{greet}”</div>
        <div className="hacts">
          <button className="btn pri hit" disabled={busy || speaking} title={busy ? 'The voice loop has the speaker' : 'Speaks the greeting on the robot'}
            onClick={() => { send({ cmd: 'say', persona: p.id, text: greet, tts: pk.tts }); setSpeaking(true) }}>{speaking ? 'Speaking…' : '▶ Preview voice'}</button>
          <button className="btn hit" onClick={() => { setEdit(!edit); setCopy(false); setDraft({}) }}>{edit ? 'Cancel' : 'Edit settings'}</button>
          {edit && <button className="btn pri hit" onClick={save}>Save</button>}
          <button className="btn hit" onClick={() => { setCopy(!copy); setEdit(false) }}>Duplicate</button>
          {(p.base || (p.edited || []).length > 0) && <button className="btn hit" style={{ color: 'var(--redInk)' }}
            onClick={() => { if (!del) { setDel(true); return } setDel(false); send({ cmd: 'persona_remove', id: p.id }) }}>{del ? 'Sure?' : p.base ? 'Delete copy' : 'Revert all edits'}</button>}
        </div>
        {copy && <div className="hform"><label className="lbl" htmlFor="cpname">Name of the copy</label><div className="row2">
          <input id="cpname" ref={copyName} maxLength={40} placeholder={`${n} 2`} onKeyDown={e => { e.stopPropagation(); if (e.key === 'Enter') makeCopy(); if (e.key === 'Escape') setCopy(false) }} />
          <button className="btn pri hit" onClick={makeCopy}>Create</button><button className="btn hit" onClick={() => setCopy(false)}>Cancel</button></div></div>}
        {edit && <div className="hform"><span className="lbl">Accent colour (this laptop)</span>
          <div className="sw">{SWATCH.map(c => <button key={c} className={'hit' + (a === c ? ' on' : '')} style={{ background: c }} aria-label={'accent ' + c} onClick={() => picks.accent(p.id, c)} />)}</div>
          <span className="hint">Saved on the robot ($ROPLAY_DATA), used from the next session. ↺ puts one setting back to the config's.</span></div>}
        <div className="legend">No badge: acts live (voice, face). <span className="use brain">tools brain</span>with the tool brain
          {mode !== 'tools' && <span style={{ color: 'var(--amberInk)' }}>(not the picked scenario)</span>} <span className="use">motion · not yet</span><span className="use">sim only</span><span className="use">off</span></div>
        <div className="hcols">{s.pfields.groups.map(g => {
          const fs = s.pfields.fields.filter(f => f.group === g), ne = fs.filter(f => ed.has(f.path)).length, isOpen = edit || open[g]
          return <div className="hsec" key={g}>
            <h4><button className="hit" onClick={() => { const o = { ...open, [g]: !open[g] }; setOpen(o); shared.set('pgroups', o) }}>{isOpen ? '▾' : '▸'} {g}</button>
              <small>{fs.length} settings{ne ? ` · ${ne} changed` : ''}</small></h4>
            {isOpen && fs.map(f => {
              const v = f.path in draft ? draft[f.path] : getp(S, f.path), u = USE[f.uses] || [f.uses, ''], dim = f.uses === 'brain' && mode !== 'tools'
              const lock = f.path === 'voice.qwen3.design' && p.voice?.locked
              return <div className="srow" key={f.path}>
                <div className="k" title={f.help || ''}>{f.label}{ed.has(f.path) && <span className="ed" title="Changed from the config"> •</span>}</div>
                <div className={'v' + (f.kind === 'longtext' && !edit ? ' long' : '')}>
                  {edit && !lock ? <Input f={f} v={v} onChange={x => setDraft(d => ({ ...d, [f.path]: x }))} /> : <Value f={f} v={v} />}
                  {edit && f.help && <div className="hint" style={{ marginTop: 2 }}>{f.help}</div>}
                  {lock && edit && <div className="hint">Locked from a recorded clip: this text changes nothing until the voice is locked again.</div>}</div>
                <div className="u">{f.uses !== 'live' && <span className={`use ${f.uses}${dim ? ' dim' : ''}`} title={u[1] + (dim ? ` (the picked scenario runs the ${BRAIN_WORD[mode]})` : '')}>{u[0]}</span>}
                  {ed.has(f.path) && <button className="rs hit" title="Back to the config's value" onClick={() => send({ cmd: 'persona_edit', id: p.id, reset: [f.path] })}>↺</button>}</div>
              </div>
            })}
          </div>
        })}</div>
      </div>
    </aside>
  )
}

export function Personas() {
  const s = useStore(), pk = usePicks()
  const sel = pickedPersona(s, pk) as (Persona & Record<string, any>) | null
  return (
    <section className="pane gacha">
      <div className="roster">
        {s.personas.map(p => <button key={p.id} className={'ccard' + (p.id === sel?.id ? ' sel' : '')} style={{ ['--a' as any]: accent(p.id, s.personas) }} onClick={() => picks.persona(p.id)}>
          <div className="av">{short(p.name)[0] || '?'}</div><b>{p.name}</b><span className="sub" title={String(p.summary || p.mood || '')}>{String(p.summary || p.mood || '')}</span>
          <div className="tags"><Tags p={p as any} /></div></button>)}
        {sel && <button className="ccard add" title="Copy the selected persona, then edit the copy" onClick={() => picks.copy()}><i>+</i>New from {short(sel.name)}</button>}
      </div>
      {sel && <Detail p={sel} />}
    </section>
  )
}
