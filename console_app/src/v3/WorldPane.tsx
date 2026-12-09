/* The 3D world pane: robotView in a box, the layer toggles, the points' colouring, the item legend, the picked
   stage's card. What the robot sends follows what is on: joints always, the head depth only with a depth layer on
   (compressed, 5 Hz), the head colour with the camera / colour layers, the LiDARs with theirs. */
import { useEffect, useRef, useState } from 'react'
import { robotView } from '../robot3d'
import { useStore } from '../store'
import { feed } from '../feed'
import { useTick, useWant } from '../components/util'
import { LAYER_NAME, LAYER_TIP, setColour, set3, toggleLayer, use3, type LayerId } from './store3'
import { STAGE_VIEW, world3 } from './world3d'
import { StageCard } from './StageStrip'
import { itemColours } from './palette'
import type { ColourMode } from './cloud'
import { LAYER_SOURCE } from '../next/live'
import { Badge, LiveBadge, STATUS_TIP, STATUS_WORD, statusColour, useLiveVer, useLookLabel, useRehearsalLabel } from '../next/Source'
import { LIVE } from '../next/livestate'
import { startLive } from '../next/liveproj'

const GROUPS: [string, LayerId[]][] = [['robot', ['robot', 'frustum']], ['seen', ['depth', 'lookpts', 'fitted', 'std']], ['plan', ['twin', 'obst', 'ghost', 'path', 'grips']], ['around', ['lidar', 'map', 'places']]]
const LATER: LayerId[] = ['map']
const SRC_TIP = { live: 'LIVE: from the robot now', look: "REMEMBERED from the newest look (not live): see its clock and age", rehearsal: 'From the rehearsal record (not live)', later: '' }

export function WorldPane({ hud }: { hud?: React.ReactNode } = {}) {
  const host = useRef<HTMLDivElement>(null)
  const model = useStore(s => s.model), rig = use3(s => s.rig), layers = use3(s => s.layers), colour = use3(s => s.colour), stage = use3(s => s.stage)
  const look = use3(s => s.look), strip = use3(s => s.strip), focus = use3(s => s.focusItem)
  const [ready, setReady] = useState(false)
  useEffect(() => { robotView.mount(host.current); world3.start(); startLive(); return () => robotView.mount(null) }, [])
  const replay = use3(s => s.replayAt != null), LL = useLookLabel(), RL = useRehearsalLabel()
  useLiveVer()
  useEffect(() => { if (model) robotView.load(model).then(() => { setReady(!!robotView.model); world3.home(); robotView.markDirty() }) }, [model])
  const pageView = use3(s => s.pageView)
  const view: { on: LayerId[]; off?: LayerId[]; colour?: ColourMode } | null = stage ? STAGE_VIEW[stage] : pageView
  const on = (l: LayerId) => view?.on.includes(l) ? true : view?.off?.includes(l) ? false : layers[l]
  const col: ColourMode = view?.colour || colour
  const R = rig?.rates
  useWant(() => replay ? {} : ({
    hz: R?.q_hz ?? 30, odom: on('places'),
    depth: on('depth') ? R?.depth_hz ?? 5 : 0, zdepth: true,
    cams: (on('frustum') || (on('depth') && col === 'rgb')) ? { head: R?.head_hz ?? 10 } : {} as Record<string, number>,
    lidar: on('lidar') ? { hz: R?.lidar_hz ?? 5, stride: R?.lidar_stride ?? 2 } : undefined,
  }), [R, layers, stage, col, strip, replay, pageView])
  useTick(500)
  const cols = itemColours(look?.legend || [], look?.chosen)
  const clock = world3.ghostClock()
  const depthFresh = feed.fresh('depth', 2500)
  return <div className="world3" ref={host}>
    {!ready && <div className="wmsg">{model ? 'Loading the robot model…' : 'Waiting for the console…'}</div>}
    <div className="wtools" onPointerDown={e => e.stopPropagation()}>
      {GROUPS.map(([g, ls]) => <div key={g} className="wgrp" aria-label={g}>
        {ls.map(l => <button key={l} className={'lt src-' + LAYER_SOURCE[l] + (on(l) ? ' on' : '') + (view && (view.on.includes(l) || view.off?.includes(l)) ? ' forced' : '')} disabled={LATER.includes(l)}
          title={LAYER_TIP[l] + '\n' + SRC_TIP[LAYER_SOURCE[l]] + (view && (view.on.includes(l) || view.off?.includes(l)) ? ' (set by the picked stage)' : '')} onClick={() => toggleLayer(l)}>{LAYER_NAME[l]}</button>)}
      </div>)}
      <div className="wgrp seg" title="How the points are coloured">
        {(['height', 'rgb', 'items'] as ColourMode[]).map(m => <button key={m} className={'lt' + (col === m ? ' on' : '')} onClick={() => setColour(m)}
          title={{ height: 'By height above the floor', rgb: "By the head camera's colour (the same pixel: depth is registered to colour)", items: "By item: the look's masks, projected" }[m]}>{m === 'rgb' ? 'colour' : m}</button>)}
      </div>
      <div className="wgrp">
        {(['work', 'top', 'side'] as const).map(v => <button key={v} className="lt" onClick={() => v === 'work' ? world3.home() : robotView.viewFrom(v)} title="Camera">{v === 'work' ? 'table' : v}</button>)}
      </div>
    </div>
    {look && <div className="legend3" onPointerDown={e => e.stopPropagation()}>
      <Badge L={LL} className="lgsrc" />
      {(look.scene?.items || []).map(it => { const st0 = LIVE.look === look.stamp ? LIVE.items.find(x => x.name === it.name)?.check.status : undefined, st = replay && st0 === 'no depth' ? undefined : st0
        return <button key={it.name} className={'lg' + (focus === it.name ? ' on' : '') + (st ? ' st-' + st.replace(/[^a-z]/g, '') : '')} onClick={() => set3({ focusItem: focus === it.name ? null : it.name })}
        title={`${it.name}${it.kind ? ' · ' + it.kind : ''}: show its points alone${st ? `\nlive check: ${STATUS_TIP[st]}` : ''}`}><i style={{ background: statusColour(st, cols[it.name] || '#64748b') }} />{it.name}{st && st !== 'here' && <small>{STATUS_WORD[st]}</small>}</button> })}
    </div>}
    <div className="wstat num" title="What the world is drawn from: live (the robot now) and remembered (a look, a rehearsal)">
      {replay ? <span className="src3 rehearsal">replay · no live data</span> : <LiveBadge text={`robot ${feed.armsNow() ? 'live' : '—'}${on('depth') ? ` · depth ${depthFresh ? feed.fps('depth').toFixed(0) + ' Hz' : '—'}` : ''}`} />}
      {on('depth') && col === 'items' && look && <span className="src3 look mix" title="The live points are coloured by the look's masks (projected): the colours are remembered, the points are live">live pts · look colours</span>}
      {!look && (on('lookpts') || on('fitted') || on('std')) && <span className="src3 look stale">no look yet</span>}
      {LIVE.headMoved != null && LIVE.headMoved > 0.02 && <span className="src3 look stale" title="The head (or waist) has moved since the look: its frame no longer lines up with the live view">head moved {(LIVE.headMoved * 57.3).toFixed(0)}° since</span>}
      {(on('twin') || on('ghost') || on('grips') || on('path')) && <Badge L={RL} short />}
      {clock && on('ghost') && <span>ghost {(clock.t - clock.t0).toFixed(1)}/{(clock.t1 - clock.t0).toFixed(0)} s</span>}
    </div>
    {hud}
    <StageCard />
  </div>
}

