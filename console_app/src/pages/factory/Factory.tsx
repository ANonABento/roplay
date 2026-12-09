/* Factory: the skill factory's jobs (stage by stage) and the library (items, skills, actions), one tab with a switch.
   Read-only: both views only GET the server's read models (/factory/*, /library). */
import { useState } from 'react'
import { Jobs } from './Jobs'
import { Library } from './Library'

const VIEWS = [['jobs', 'Jobs'], ['library', 'Library']] as const
type View = typeof VIEWS[number][0]

export function Factory() {
  const [view, setView] = useState<View>(() => location.hash === '#library' ? 'library' : 'jobs')
  const tabs = <div className="seg" role="tablist" aria-label="Factory views">{VIEWS.map(([id, label]) =>
    <button key={id} role="tab" aria-selected={view === id} className={view === id ? 'on' : ''} onClick={() => setView(id)}>{label}</button>)}</div>
  return view === 'library' ? <Library tabs={tabs} /> : <Jobs tabs={tabs} />
}
