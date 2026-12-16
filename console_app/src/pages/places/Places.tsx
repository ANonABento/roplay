/* Places (plan console_redesign_1213 f4, M10; user Q35: voice plus hold-to-go, Q36: places by voice and by the map, Q37:
   the step pad kept). One page for where the robot can go:
   - the map (NavMap): the twin venue until relocalisation is checked on the robot (Q34), the places, the base and its
     job; a click selects a place, a click on the floor (drag to aim) starts a new one;
   - Now: the base's job, where it stands (x, y in m, heading in deg), how far, Stop base, Follow me (hold);
   - Places: each with its kind, its stand-off when it has one (nav4: read tolerantly, navmap placeSpots) and its
     distance from the base; the page's one primary: Hold to go to the selected place (a 1 s hold, then
     one command the robot checks: navdesk.py; greyed with why first: navmap.ts goBlock); forget a taught place;
   - Teach: the clicked point, named; or where the base stands now (while a nav session runs);
   - Step pad: the real base's manual steps and the LiDAR map (the Navigation pane's, unchanged), opened on demand so
     the LiDARs are asked for only while it shows.
   - Suggested (navigation 3, user 12-15): places the robot proposes from what its eyes saw while mapping and driving
     (landmarks.py): rename, accept (then it is a place: never driven to before), reject (never offered there again);
     and the last-seen items layer on the map (object_memory.py), faded by how sure the memory still is.
   Redrawn on the nav message (at most the lane's 5 Hz) and on the page's own clicks; nothing polls. */
import { useEffect, useState } from 'react'
import { send, linkLost } from '../../lib/link'
import { prefs, useStore } from '../../lib/store'
import { onKey } from '../../lib/safety'
import { goBlock, jobLabel, laneState, nameBlock, placeSpots, poseWords, progress, suggested, PLACE_NAME_MAX, type NavLandmark, type NavPlace } from '../../lib/navmap'
import { HoldButton } from '../../ui/HoldButton'
import { useTick } from '../../ui/util'
import { NavMap, useNavMap, type Draft } from './NavMap'
import { DrivePad } from '../operate/DrivePad'
import { StepMap } from '../operate/Minimap'
import './places.css'

const STEP_KEY = 'placesStep'  // per laptop: the step pad open
const ITEMS_KEY = 'placesItems'  // per laptop: the last-seen items layer shown
const deg = (r: number) => Math.round(r * 180 / Math.PI)

export function Places() {
  const nav = useStore(s => s.nav), gate = useStore(s => s.gate), homing = useStore(s => s.session.homing) || null
  const map = useNavMap()
  const [sel, setSel] = useState<string | null>(null)
  const [draft, setDraft] = useState<Draft | null>(null)
  const [step, setStep] = useState<boolean>(() => prefs.get(STEP_KEY, false))
  const [items, setItems] = useState<boolean>(() => prefs.get(ITEMS_KEY, true))
  const [focus, setFocus] = useState<string | null>(null)
  useTick(500)  // (ages and the hold's reasons)
  useEffect(() => onKey(k => { if (k === 'n') { setDraft(null); setSel(null); document.getElementById('pl-name')?.focus(); return true } return false }), [])
  const places = nav?.places || []
  useEffect(() => { if (sel && !places.some(p => p.name === sel)) setSel(null) }, [sel, places])
  const st = laneState(nav)
  const source = map && typeof map !== 'string' ? map.source : ''
  return <div className="v3main pl" data-lane={st.level}>
    <div className="pl-bar">
      <b className="pl-title">Places</b>
      <span className={'pl-lane l-' + st.level} title={st.why} data-lane-word={st.word}>base: {st.word}</span>
      <span className="pl-why" title={source}>{st.why}</span>
      <span className="pl-fill" />
      <label className="pl-src" title="Where the robot last saw things (faded as the memory gets less sure)"><input type="checkbox" checked={items} data-act="items-layer" onChange={e => { setItems(e.target.checked); prefs.set(ITEMS_KEY, e.target.checked) }} /> last-seen items{nav?.items?.length ? ` (${nav.items.length})` : ''}</label>
      <span className="pl-src" title={source}>map: {source.split(' (')[0] || '…'}</span>
    </div>
    <div className="pl-body">
      <div className="pl-left"><NavMap interactive selected={sel} onSelect={n => { setSel(n); setDraft(null) }} draft={draft} onDraft={d => { setDraft(d); setSel(null) }} items={items} focus={focus} /></div>
      <aside className="pl-side">
        <Now />
        <PlaceList places={places} sel={sel} setSel={setSel} gateBlock={goBlock({ nav, gate, homing, linkLost: linkLost(), place: sel })} />
        <Suggested places={places} focus={focus} setFocus={setFocus} />
        <Teach draft={draft} setDraft={setDraft} places={places} live={!!nav?.live} />
        <section className="pl-card pl-step">
          <h3 className="pl-h"><button className="pl-tog" aria-expanded={step} onClick={() => { setStep(!step); prefs.set(STEP_KEY, !step) }}>{step ? '▾' : '▸'} Step pad</button>
            <small>the real base: 5-25 cm steps from START, never blind (the LiDARs are asked for only while this is open)</small></h3>
          {step && <div className="pl-stepbody"><StepMap /><DrivePad /></div>}
        </section>
      </aside>
    </div>
  </div>
}

function Now() {
  const nav = useStore(s => s.nav), gate = useStore(s => s.gate), homing = useStore(s => s.session.homing) || null
  const p = progress(nav, Date.now() / 1000)
  const follow = goBlock({ nav, gate, homing, linkLost: linkLost(), place: null, follow: true })
  return <section className="pl-card" aria-label="The base now">
    <h3 className="pl-h">Now<small>{nav?.live ? `${nav.driver || 'twin'} base · ${nav.map_id}` : laneState(nav).why}</small></h3>
    <div className="pl-row"><span className="pl-k">job</span><span className="pl-v" data-job={nav?.job || ''}>{nav?.live ? jobLabel(nav.job) : '—'}</span></div>
    <div className="pl-row"><span className="pl-k">pose</span><span className="pl-v" data-pose title="Where the base stands on this map (the map frame: metres, heading in degrees)">{nav?.live && nav.pose ? poseWords(nav.pose) : '—'}</span></div>
    {p && <>
      {p.frac != null && <div className="pl-prog" title="Share of the way done, from where it began"><i style={{ width: `${p.frac * 100}%` }} /></div>}
      <div className="pl-row"><span className="pl-k">progress</span><span className="pl-v">{p.dist != null ? `${p.dist.toFixed(2)} m to go` : 'no target'}{p.speed != null ? ` · ${p.speed.toFixed(2)} m/s` : ''}{nav?.lim ? ` (cap ${nav.lim.vx} m/s)` : ''}{p.secs != null ? ` · ${p.secs.toFixed(0)} s` : ''}</span></div>
    </>}
    {nav?.last && <div className="pl-row"><span className="pl-k">last</span><span className={'pl-v' + (nav.last.status === 'done' ? '' : nav.last.status === 'stopped' ? ' pl-warn' : ' pl-bad')}>
      {jobLabel(nav.last.job)} · {nav.last.status}{nav.last.why ? `: ${nav.last.why}` : ''}{nav.last.secs != null ? ` (${nav.last.secs} s)` : ''}</span></div>}
    <div className="pl-acts">
      <button className="pl-btn" data-act="nav-stop" disabled={!nav?.live || !nav.job} title="Stop the base job now (any page; it only makes things safer). PAUSE (Space) stops it too" onClick={() => send({ cmd: 'nav_stop' })}>■ Stop base</button>
      <HoldButton className="pl-hold" data-act="nav-follow" blocked={follow} title="Follow the person who asked, keeping a polite distance" onFire={() => send({ cmd: 'nav_follow' })}>Follow me</HoldButton>
    </div>
  </section>
}

function PlaceList({ places, sel, setSel, gateBlock }: { places: NavPlace[]; sel: string | null; setSel: (n: string | null) => void; gateBlock: string | null }) {
  const nav = useStore(s => s.nav)
  const pose = nav?.live ? nav.pose : undefined
  const dist = (p: NavPlace) => { const f = placeSpots(p).final; return pose ? Math.hypot(f[0] - pose[0], f[1] - pose[1]) : null }
  return <section className="pl-card pl-list" aria-label="Places">
    <h3 className="pl-h">Places<small>{places.length} on this map · distance from the base · click one here or on the map</small></h3>
    <div className="pl-rows" role="listbox" aria-label="Places">
      {places.map(p => { const d = dist(p), sp = placeSpots(p); return <div key={p.name} role="option" aria-selected={p.name === sel} className={'pl-place' + (p.name === sel ? ' on' : '')} data-place={p.name} onClick={() => setSel(p.name === sel ? null : p.name)}
        title={`${p.kind} · ${poseWords(sp.final)}${sp.standoff ? ` · the planner stops ${sp.gap_m!.toFixed(2)} m short (${poseWords(sp.standoff)}), the dock finishes` : ''}${p.aliases?.length ? ' · also: ' + p.aliases.join(', ') : ''}`}>
        <b>{p.name}{sp.standoff && <small className="pl-so" data-standoff={sp.gap_m!.toFixed(2)}> · stand-off {sp.gap_m!.toFixed(1)} m</small>}</b><span className="pl-kind">{p.kind}</span><span className="pl-d">{d != null ? `${d.toFixed(1)} m` : ''}</span>
        {p.kind !== 'station' && <button className="pl-x" aria-label={'Forget ' + p.name} title="Forget this place (venue stations stay)" onClick={e => { e.stopPropagation(); send({ cmd: 'place_forget', name: p.name }) }}>×</button>}
      </div> })}
    </div>
    <HoldButton className="pl-go" data-act="nav-go" blocked={gateBlock} title={sel ? `Drive the base to ${sel}` : 'Pick a place first'} onFire={() => send({ cmd: 'nav_go', place: sel })}>
      {sel ? `Hold: go to ${sel}` : 'Hold: go to a place'}</HoldButton>
    {gateBlock && <p className="pl-note" data-why="go">{gateBlock}</p>}
  </section>
}

function Teach({ draft, setDraft, places, live }: { draft: Draft | null; setDraft: (d: Draft | null) => void; places: NavPlace[]; live: boolean }) {
  const [name, setName] = useState('')
  const bad = nameBlock(name, places)
  const save = (pose: Draft | null) => {
    if (bad) return
    send(pose ? { cmd: 'place_teach', name: name.trim(), x: pose.x, y: pose.y, yaw: pose.yaw } : { cmd: 'place_teach', name: name.trim() })
    setName(''); setDraft(null)
  }
  return <section className="pl-card" aria-label="Teach a place">
    <h3 className="pl-h">Teach a place<small>{draft ? `x ${draft.x.toFixed(2)} y ${draft.y.toFixed(2)} m, facing ${deg(draft.yaw)} deg` : 'click the floor on the map (drag to aim), or use where the base stands'}</small></h3>
    <div className="pl-teach">
      <input id="pl-name" className="pl-in" placeholder="name, e.g. window" maxLength={PLACE_NAME_MAX} spellCheck={false} value={name} aria-label="The new place's name"
        onChange={e => setName(e.target.value)} onKeyDown={e => { e.stopPropagation(); if (e.key === 'Enter' && draft) save(draft); if (e.key === 'Escape') setDraft(null) }} />
      <button className="pl-btn" data-act="teach-map" disabled={!draft || !!bad} title={!draft ? 'Click the floor on the map first' : bad || 'Save the clicked point as this place'} onClick={() => save(draft)}>Save on the map</button>
      <button className="pl-btn" data-act="teach-here" disabled={!live || !!bad} title={!live ? 'Where the base stands is known only while a nav session runs' : bad || 'Save where the base stands now (the voice\'s "remember this as …")'} onClick={() => save(null)}>Here</button>
    </div>
    {name && bad && <p className="pl-note">{bad}</p>}
    <p className="pl-note">By voice: “remember this as the window”. A place is kept per map ({live ? 'the session saves it' : 'saved now'}); venue stations come from the venue file.</p>
  </section>
}

function Suggested({ places, focus, setFocus }: { places: NavPlace[]; focus: string | null; setFocus: (id: string | null) => void }) {
  const nav = useStore(s => s.nav)
  const list = suggested(nav)
  const accepted = (nav?.landmarks || []).filter(l => l.status === 'accepted').length
  return <section className="pl-card pl-sugg" aria-label="Suggested places">
    <h3 className="pl-h">Suggested places<small>{list.length ? `${list.length} the robot saw · ${accepted} accepted · a suggestion is never driven to until you accept it` : 'none waiting: the robot suggests places as it maps and drives (tables, shelves, counters, bins, doors)'}</small></h3>
    <div className="pl-rows">{list.map(l => <SuggestionRow key={l.id} l={l} places={places} on={l.id === focus} setFocus={setFocus} />)}</div>
  </section>
}

function SuggestionRow({ l, places, on, setFocus }: { l: NavLandmark; places: NavPlace[]; on: boolean; setFocus: (id: string | null) => void }) {
  const [name, setName] = useState(l.name)
  useEffect(() => setName(l.name), [l.name])
  const changed = name.trim() !== l.name
  const bad = changed ? nameBlock(name, places) : null
  const accept = () => { if (!bad) send({ cmd: 'landmark_accept', id: l.id, ...(changed ? { name: name.trim() } : {}) }) }
  return <div className={'pl-place pl-sug' + (on ? ' on' : '')} data-landmark={l.id} onMouseEnter={() => setFocus(l.id)} onMouseLeave={() => setFocus(null)}
    title={`${l.label} · ${l.depth.toFixed(2)} x ${l.length.toFixed(2)} m at x ${l.x.toFixed(2)} y ${l.y.toFixed(2)} · seen in ${l.hits} looks, missed in ${l.misses} · would stand at x ${l.stand[0].toFixed(2)} y ${l.stand[1].toFixed(2)}, facing ${deg(l.stand[2])} deg`}>
    <input className="pl-in" value={name} maxLength={PLACE_NAME_MAX} spellCheck={false} aria-label={'Name for the suggested ' + l.label}
      onChange={e => setName(e.target.value)} onKeyDown={e => { e.stopPropagation(); if (e.key === 'Enter') accept(); if (e.key === 'Escape') setName(l.name) }} />
    <span className="pl-kind">{l.label}</span>
    <button className="pl-btn" data-act="landmark-accept" disabled={!!bad} title={bad || `Make it a place${changed ? ` called "${name.trim()}"` : ''}: go_to can then drive there`} onClick={accept}>✓</button>
    <button className="pl-x" data-act="landmark-reject" aria-label={'Reject ' + l.name} title="Not a place: never suggested here again" onClick={() => send({ cmd: 'landmark_reject', id: l.id })}>×</button>
    {bad && <p className="pl-note">{bad}</p>}
  </div>
}
