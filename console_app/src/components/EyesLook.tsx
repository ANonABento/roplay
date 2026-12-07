/* The eyes' latest look, in the Cameras pane (its "Eyes" view): marked.png ($ROPLAY_DATA/eyes/<stamp>,
   every object numbered, the chosen one in red) with what was said, what was chosen and each item's
   label from the look's scene. The newest look by default; a new one shows up by itself (every 5 s,
   every 1.5 s while a live session's look is in flight: /looks/now says what it is looking for). */
import { useEffect, useState } from 'react'
import { fmtStamp, type Look, type LookEntry } from '../planview'
import { StageBar } from './StageBar'

export function EyesLook() {
  const [looks, setLooks] = useState<LookEntry[] | null>(null)
  const [stamp, setStamp] = useState<string | null>(null)  // null: the newest look
  const [look, setLook] = useState<Look | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [now, setNow] = useState<{ phrase?: string; since?: number } | null>(null)
  const [tick, setTick] = useState(0)
  const cur = stamp || looks?.[0]?.stamp || null
  const mtime = looks?.find(l => l.stamp === cur)?.mtime
  useEffect(() => {
    let live = true
    const load = () => fetch('/looks').then(r => r.json()).then((x: LookEntry[]) => { if (live) { setLooks(x); setErr(null) } }).catch(e => live && setErr(String(e)))
    load(); const iv = setInterval(load, now?.phrase ? 1500 : 5000)
    return () => { live = false; clearInterval(iv) }
  }, [now?.phrase, tick])
  useEffect(() => {  // a look in flight (the live session's eyes)
    let live = true
    const poll = () => fetch('/looks/now').then(r => r.json()).then(x => {
      if (!live) return
      setNow(prev => { if (prev?.phrase && !x?.phrase) setTick(t => t + 1); return x && x.phrase ? x : null })
    }).catch(() => {})
    poll(); const iv = setInterval(poll, 1500)
    return () => { live = false; clearInterval(iv) }
  }, [])
  useEffect(() => {
    if (!cur) { setLook(null); return }
    let live = true
    fetch('/looks/' + cur).then(r => { if (!r.ok) throw new Error(r.status + ' ' + r.statusText); return r.json() })
      .then((x: Look) => live && setLook(x)).catch(e => live && setErr(String(e)))
    return () => { live = false }
  }, [cur, mtime])
  const items: { name: string; kind?: string }[] = (look?.scene?.items || [])
  const msg = err ? `not readable: ${err}` : !looks ? 'loading looks…' : !looks.length ? 'No eyes looks yet ($ROPLAY_DATA/eyes: eyes_scene.py --local).'
    : !look ? 'loading the look…' : !look.marked ? 'This look has no marked.png.' : null
  return (
    <div className="eyeslook">
      <div className="el-img">{look?.marked && <img src={`/looks/${look.stamp}/marked.png?m=${mtime || 0}`} alt="What the eyes saw: every object numbered, the chosen one in red" />}
        {msg && <span className="none">{msg}</span>}
        {now?.phrase && <span className="el-now" role="status">looking for “{now.phrase}”{now.since ? ` · ${Math.max(0, Math.round(Date.now() / 1000 - now.since))} s` : ''}</span>}</div>
      <div className="el-bar">
        <select value={stamp || ''} onChange={e => setStamp(e.target.value || null)} aria-label="Eyes look" title="Which eyes look: the newest by default">
          <option value="">newest look{looks?.[0] ? ': ' + fmtStamp(looks[0].stamp) : ''}</option>
          {(looks || []).map(l => <option key={l.stamp} value={l.stamp}>{fmtStamp(l.stamp)}{l.phrase ? ` · “${l.phrase}”` : ''}{l.chosen ? ` → ${l.chosen}` : ''}</option>)}
        </select>
        {look?.phrase && <span>“{look.phrase}” → <b>{look.chosen || '—'}</b></span>}
        <span className="el-items">{items.map(it => <span key={it.name} className={'tagp' + (it.name === look?.chosen ? ' live' : '')} title={it.kind || ''}>
          {it.name}{it.kind && it.kind.replace(/_/g, ' ') !== it.name.replace(/_\d+$/, '').replace(/_/g, ' ') ? ' · ' + it.kind : ''}</span>)}</span>
      </div>
      {look && <div className="el-times" title="How long this look took, stage by stage (and its newest rehearsal's plan / rehearse)">
        <StageBar look={look.times} reh={look.runs?.[0]?.timing} compact /></div>}
    </div>
  )
}
