/* Factory: the skill factory's jobs (stage by stage) and the library (items, skills, actions), one tab with a switch.
   Read-only: both views only GET the server's read models (/factory/*, /library). Each view draws its own bar
   (Bar.tsx): the switch first, then the view's own filters and tools. */
import { useState } from 'react'
import { Seg } from '../../ui/util'
import { Jobs } from './Jobs'
import { Library } from './Library'
import './factory.css'

type View = 'jobs' | 'library'
const VIEWS: [View, string, string][] = [['jobs', 'Jobs', 'The skill factory\'s jobs, stage by stage'], ['library', 'Library', 'Items, skills and actions']]

export function Factory() {
  const [view, setView] = useState<View>(() => location.hash === '#library' ? 'library' : 'jobs')
  const tabs = <Seg value={view} options={VIEWS} onChange={setView} />
  return view === 'library' ? <Library tabs={tabs} /> : <Jobs tabs={tabs} />
}
