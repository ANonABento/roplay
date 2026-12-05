/* Operate: Cameras | 3D Sim (over Navigation, when shown) | Conversation (over Plan, when shown). Sizes are fractions of the
   screen, kept per laptop, and never depend on what a pane holds (an empty pane is as big as a full
   one). A hidden pane reads nothing on the robot. */
import { Fragment, useEffect, useState } from 'react'
import { Panel, PanelGroup, PanelResizeHandle } from 'react-resizable-panels'
import * as Popover from '@radix-ui/react-popover'
import { prefs } from '../store'
import { onKey } from '../safety'
import { Cameras } from './Cameras'
import { Conversation } from './Conversation'
import { Navigation } from './Navigation'
import { Sim } from './Sim'
import { Plan } from './Plan'

const PANES = [
  { id: 'cams', title: 'Cameras', el: <Cameras /> },
  { id: 'sim', title: '3D Sim', el: <Sim /> },
  { id: 'conv', title: 'Conversation', el: <Conversation /> },
  { id: 'nav', title: 'Navigation', el: <Navigation /> },
  { id: 'plan', title: 'Plan', el: <Plan /> },
] as const
type Id = typeof PANES[number]['id']
const ALL: Id[] = PANES.map(p => p.id)
const DEFAULT: Id[] = ['cams', 'sim', 'conv']
/* columns: [width %, min %, panes stacked top to bottom] */
const COLS: [number, number, Id[]][] = [[27, 18, ['cams']], [40, 18, ['sim', 'nav']], [33, 22, ['conv', 'plan']]]
const el = (id: Id) => PANES.find(p => p.id === id)!.el

export function usePanes() {
  const [shown, setShown] = useState<Id[]>(() => { const s = prefs.get<Id[]>('panes', DEFAULT); return Array.isArray(s) && s.length ? s.filter(x => ALL.includes(x)) : DEFAULT })
  const [gen, setGen] = useState(0)
  const toggle = (id: Id) => setShown(s => {
    const n = s.includes(id) ? (s.length > 1 ? s.filter(x => x !== id) : s) : ALL.filter(x => x === id || s.includes(x))
    prefs.set('panes', n); return n
  })
  const reset = () => {
    try { for (const k of Object.keys(localStorage)) if (k.startsWith('react-resizable-panels:v2-')) localStorage.removeItem(k) } catch { /* private window */ }
    setShown(s => { const n = DEFAULT.concat(s.filter(x => !DEFAULT.includes(x))); prefs.set('panes', n); return n }); setGen(g => g + 1)
  }
  return { shown, toggle, reset, gen }
}
export type Panes = ReturnType<typeof usePanes>

export function PanesMenu({ panes }: { panes: Panes }) {
  const [open, setOpen] = useState(false)
  return (
    <Popover.Root open={open} onOpenChange={setOpen}>
      <Popover.Trigger asChild><button className="pill hit" style={{ flex: 'none' }} title="Show / hide panes (1-5); drag the gaps to resize">Panes ▾</button></Popover.Trigger>
      <Popover.Portal><Popover.Content className="pop" align="end" sideOffset={8} style={{ width: 220 }}>
        {PANES.map((p, i) => <label key={p.id}><input type="checkbox" checked={panes.shown.includes(p.id)} onChange={() => panes.toggle(p.id)} />{p.title}<small>{i + 1}</small></label>)}
        <button className="go" onClick={() => { panes.reset(); setOpen(false) }}>Reset layout <kbd>0</kbd></button>
      </Popover.Content></Popover.Portal>
    </Popover.Root>
  )
}

export function Operate({ panes }: { panes: Panes }) {
  useEffect(() => onKey(k => {
    if (k === '0') { panes.reset(); return true }
    if (/^[1-5]$/.test(k)) { panes.toggle(ALL[+k - 1]); return true }
    return false
  }), [panes])
  const cols = COLS.map(([w, min, ids]) => [w, min, ids.filter(i => panes.shown.includes(i))] as const).filter(c => c[2].length)
  const total = cols.reduce((a, c) => a + c[0], 0), key = cols.map(c => c[2].join('+')).join('-')
  return (
    <div className="screen">
      <PanelGroup key={panes.gen + key} direction="horizontal" autoSaveId={'v2-operate-' + key}>
        {cols.map(([w, min, ids], i) => <Fragment key={ids.join()}>
          {i > 0 && <PanelResizeHandle className="gutter" />}
          <Panel id={ids.join()} order={i} defaultSize={w * 100 / total} minSize={min}>
            {ids.length === 1 ? el(ids[0]) :
              <PanelGroup direction="vertical" autoSaveId={'v2-col-' + ids.join('-')}>
                {ids.map((id, j) => <Fragment key={id}>
                  {j > 0 && <PanelResizeHandle className="gutter" />}
                  <Panel id={id} order={j} defaultSize={id === 'nav' || id === 'plan' ? 57 : 43} minSize={20}>{el(id)}</Panel>
                </Fragment>)}
              </PanelGroup>}
          </Panel>
        </Fragment>)}
      </PanelGroup>
    </div>
  )
}
