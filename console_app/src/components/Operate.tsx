/* Operate: Cameras | 3D Sim | Conversation side by side. Sizes are fractions of the screen, kept per
   laptop, and never depend on what a pane holds (an empty pane is as big as a full one). */
import { Fragment, useEffect, useState } from 'react'
import { Panel, PanelGroup, PanelResizeHandle } from 'react-resizable-panels'
import * as Popover from '@radix-ui/react-popover'
import { prefs } from '../store'
import { onKey } from '../safety'
import { Cameras } from './Cameras'
import { Conversation } from './Conversation'
import { Sim } from './Sim'

const PANES = [
  { id: 'cams', title: 'Cameras', size: 27, min: 20, el: <Cameras /> },
  { id: 'sim', title: '3D Sim', size: 40, min: 18, el: <Sim /> },
  { id: 'conv', title: 'Conversation', size: 33, min: 24, el: <Conversation /> },
] as const
type Id = typeof PANES[number]['id']
const ALL: Id[] = PANES.map(p => p.id)

export function usePanes() {
  const [shown, setShown] = useState<Id[]>(() => { const s = prefs.get<Id[]>('panes', ALL); return Array.isArray(s) && s.length ? s.filter(x => ALL.includes(x)) : ALL })
  const toggle = (id: Id) => setShown(s => {
    const n = s.includes(id) ? (s.length > 1 ? s.filter(x => x !== id) : s) : ALL.filter(x => x === id || s.includes(x))
    prefs.set('panes', n); return n
  })
  const reset = () => { setShown(ALL); prefs.set('panes', ALL); try { for (const k of Object.keys(localStorage)) if (k.startsWith('react-resizable-panels:v2-operate')) localStorage.removeItem(k) } catch { /* */ } setGen(g => g + 1) }
  const [gen, setGen] = useState(0)
  return { shown, toggle, reset, gen }
}

export function PanesMenu({ panes }: { panes: ReturnType<typeof usePanes> }) {
  const [open, setOpen] = useState(false)
  return (
    <Popover.Root open={open} onOpenChange={setOpen}>
      <Popover.Trigger asChild><button className="pill hit" style={{ flex: 'none' }} title="Show / hide panes (1-3); drag the gaps to resize">Panes ▾</button></Popover.Trigger>
      <Popover.Portal><Popover.Content className="pop" align="end" sideOffset={8} style={{ width: 220 }}>
        {PANES.map((p, i) => <label key={p.id}><input type="checkbox" checked={panes.shown.includes(p.id)} onChange={() => panes.toggle(p.id)} />{p.title}<small>{i + 1}</small></label>)}
        <button className="go" onClick={() => { panes.reset(); setOpen(false) }}>Reset layout <kbd>0</kbd></button>
      </Popover.Content></Popover.Portal>
    </Popover.Root>
  )
}

export function Operate({ panes }: { panes: ReturnType<typeof usePanes> }) {
  useEffect(() => onKey(k => {
    if (k === '0') { panes.reset(); return true }
    if (/^[1-3]$/.test(k)) { panes.toggle(ALL[+k - 1]); return true }
    return false
  }), [panes])
  const list = PANES.filter(p => panes.shown.includes(p.id))
  return (
    <div className="screen">
      <PanelGroup key={panes.gen + list.map(p => p.id).join()} direction="horizontal" autoSaveId={'v2-operate-' + list.map(p => p.id).join('-')}>
        {list.map((p, i) => <Fragment key={p.id}>
          {i > 0 && <PanelResizeHandle className="gutter" />}
          <Panel id={p.id} order={i} defaultSize={p.size * 100 / list.reduce((a, x) => a + x.size, 0)} minSize={p.min}>{p.el}</Panel>
        </Fragment>)}
      </PanelGroup>
    </div>
  )
}
