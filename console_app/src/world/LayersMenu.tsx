/* The world's one menu: which layers are drawn, how the points are coloured, where the camera stands. The pipeline
   stage pills set these for each stage (world3d.STAGE_VIEW; marked "stage" here); this is for the rest. */
import * as Popover from '@radix-ui/react-popover'
import { robotView } from '../lib/robot3d'
import { Seg } from '../ui/util'
import { LAYER_NAME, LAYER_TIP, setColour, toggleLayer, use3, type LayerId } from './store3'
import { world3 } from './world3d'
import type { ColourMode } from './cloud'
import { LAYER_SOURCE } from './live'

const GROUPS: [string, LayerId[]][] = [['live', ['robot', 'frustum', 'depth', 'lidar', 'places']], ['from the look', ['lookpts', 'fitted', 'std']], ['from the rehearsal', ['twin', 'obst', 'ghost', 'path', 'grips']]]
const SRC_TIP = { live: 'Live: from the robot now', look: 'Remembered from the newest look (not live)', rehearsal: 'From the rehearsal record (not live)', later: '' }

export function LayersMenu({ forced }: { forced: { on: LayerId[]; off?: LayerId[]; colour?: ColourMode } | null }) {
  const layers = use3(s => s.layers), colour = use3(s => s.colour)
  const set = (l: LayerId) => forced?.on.includes(l) ? true : forced?.off?.includes(l) ? false : null
  const n = Object.values(layers).filter(Boolean).length
  return <Popover.Root>
    <Popover.Trigger asChild><button className="lt wmenu" title="Layers, point colours and the camera. Drag: orbit · wheel: zoom · double click: back to the table view">Layers <small className="num">{n}</small> ▾</button></Popover.Trigger>
    <Popover.Portal><Popover.Content className="pop wpop" align="start" sideOffset={6}>
      {GROUPS.map(([g, ls]) => <div key={g} className="wpg"><div className="lbl">{g}</div>
        {ls.map(l => { const f = set(l); return <label key={l} title={LAYER_TIP[l] + '\n' + SRC_TIP[LAYER_SOURCE[l]] + (f != null ? '\nSet by the picked stage (Esc lets go)' : '')}>
          <input type="checkbox" checked={f ?? layers[l]} disabled={f != null} onChange={() => toggleLayer(l)} />{LAYER_NAME[l]}{f != null && <small>stage</small>}</label> })}
      </div>)}
      <div className="wpg wprow"><div className="lbl">points</div>
        <Seg value={forced?.colour || colour} onChange={setColour} title="How the points are coloured: by height above the floor, by the head camera's colour, or by item (the look's masks, projected)"
          options={[['height', 'height'], ['rgb', 'colour'], ['items', 'items']]} /></div>
      <div className="wpg wprow"><div className="lbl">camera</div>
        <Seg value={'' as 'work' | 'top' | 'side' | ''} onChange={v => v === 'work' ? world3.home() : v && robotView.viewFrom(v)} title="Where the camera stands (double click in the world: table)"
          options={[['work', 'table'], ['top', 'top'], ['side', 'side']]} /></div>
    </Popover.Content></Popover.Portal>
  </Popover.Root>
}
