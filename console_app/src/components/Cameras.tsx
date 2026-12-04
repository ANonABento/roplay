/* Cameras: the head view big, the wrists small (click one to swap it in). Frames come only while this
   pane is on screen; the robot sends its own JPEGs and this laptop decodes them. The Eyes view shows
   the eyes' latest look instead (marked.png and its labels; no frames asked for meanwhile). */
import { useEffect, useRef, useState } from 'react'
import { feed, type Cam } from '../feed'
import { prefs, useStore } from '../store'
import { Pane, Seg, useTick, useWant } from './util'
import { EyesLook } from './EyesLook'

const CAMQ = { low: { main: 10, tile: 2 }, std: { main: 15, tile: 5 }, high: { main: 30, tile: 10 } }
type Q = keyof typeof CAMQ
const BIG_MAX = 10  // a wrist JPEG is ~400 KB, a stereo one ~520 KB: 10 fps is 4-5 MB/s on its own
const CAMNAME: Record<string, string> = { head: 'Head RGB', left: 'Left wrist', right: 'Right wrist', depth: 'Head depth', stereo_l: 'Head stereo L', stereo_r: 'Head stereo R' }
type HeadV = 'head' | 'depth' | 'stereo_l' | 'stereo_r'
type SlotCam = 'head' | 'left' | 'right'

function Feed({ cam, main, onClick }: { cam: Cam; main?: boolean; onClick?: () => void }) {
  const cv = useRef<HTMLCanvasElement>(null)
  const [has, setHas] = useState(!!feed.cams[cam].bmp)
  useTick(500)
  useEffect(() => {
    const el = cv.current!
    const paint = () => {
      const st = feed.cams[cam], dpr = Math.min(devicePixelRatio || 1, 2)
      const W = Math.round(el.clientWidth * dpr), H = Math.round(el.clientHeight * dpr)
      if (!W || !H) return
      if (el.width !== W || el.height !== H) { el.width = W; el.height = H }
      const g = el.getContext('2d')!
      g.clearRect(0, 0, W, H)
      setHas(!!st.bmp)
      if (!st.bmp) return
      const s = Math.min(W / st.bmp.width, H / st.bmp.height), dw = st.bmp.width * s, dh = st.bmp.height * s
      g.imageSmoothingQuality = 'high'; g.drawImage(st.bmp, (W - dw) / 2, (H - dh) / 2, dw, dh)
    }
    paint()
    const ro = new ResizeObserver(paint); ro.observe(el)
    const off = feed.subFrame(c => { if (c === cam) paint() })
    return () => { ro.disconnect(); off() }
  }, [cam])
  const fresh = feed.fresh(cam), st = feed.cams[cam]
  return (
    <div className={'feed' + (main ? ' main' : '')} onClick={onClick} title={onClick ? 'Click: show it big' : undefined}>
      <canvas ref={cv} />
      {!has && <span className="none">no frames</span>}
      <span className="tag l">{CAMNAME[cam]}</span>
      {fresh && <span className="tag r num">{feed.fps(cam).toFixed(0)} fps · {st.age} ms</span>}
    </div>
  )
}

export function Cameras() {
  const [q, setQ] = useState<Q>(() => prefs.get('camq', 'std'))
  const [headV, setHeadV] = useState<HeadV>(() => prefs.get('headv', 'head'))
  const [view, setView] = useState<'live' | 'look'>(() => prefs.get('camview', 'live'))
  const [slots, setSlots] = useState<SlotCam[]>(() => {
    const s = prefs.get<SlotCam[]>('camslots', ['head', 'left', 'right'])
    return Array.isArray(s) && [...s].sort().join() === 'head,left,right' ? s : ['head', 'left', 'right']
  })
  const shown = (i: number): Cam => slots[i] === 'head' ? headV : slots[i]
  useWant(() => {
    const Q = CAMQ[q], cams: Record<string, number> = {}
    let depth = 0
    if (view === 'look') return { cams, depth }  // the look is a file: no frames meanwhile
    slots.forEach((_, i) => {
      const c = shown(i)
      let f = i === 0 ? Q.main : Q.tile
      if (c !== 'head') f = Math.min(f, BIG_MAX)
      if (c === 'depth') depth = f; else cams[c] = f
    })
    return { cams, depth }
  }, [q, headV, slots, view])

  const robot = useStore(s => s.health.robot) || {}
  useTick(1000)
  const any = (['head', 'left', 'right', 'depth', 'stereo_l', 'stereo_r'] as Cam[]).some(c => feed.fresh(c, 3000))
  const k = !robot.feed ? 'wait' : robot.feed !== 'running' ? robot.feed : any ? null : 'frames'
  const notice = k && view === 'live' ? {
    title: ({ wait: 'Waiting for the robot…', starting: 'Robot data starting…', restart: 'Robot data restarting…', down: 'Robot data down', off: 'Robot data off', frames: 'Waiting for frames…' } as any)[k] || 'Robot data ' + k,
    text: ({ wait: '', starting: 'Opening the GDK on the robot (about 2 s).', restart: 'A fresh feed process sheds the odometry reader (about 2 s).', down: (robot.why || '') + ' · the console retries by itself.', off: robot.why || '', frames: 'The cameras send only while this pane is on screen.' } as any)[k],
    kind: k === 'down' ? 'err' as const : undefined,
  } : null

  const swap = (i: number) => { const s = [...slots]; [s[0], s[i]] = [s[i], s[0]]; setSlots(s); prefs.set('camslots', s) }
  return (
    <Pane id="p-cams" title="Cameras" headClass="camph" notice={notice} tools={<>
      <Seg value={view} onChange={v => { setView(v); prefs.set('camview', v) }} title="Live: the cameras. Eyes: the eyes' latest look (marked.png: every object numbered, the chosen one in red) and its labels"
        options={[['live', 'Live'], ['look', 'Eyes']]} />
      {view === 'live' && <><Seg value={q} onChange={v => { setQ(v); prefs.set('camq', v) }} title="Frame rate: main view / small views. The robot sends its own JPEGs; this laptop decodes them."
        options={[['low', 'Low'], ['std', 'Std'], ['high', 'High']]} />
      <Seg value={headV} onChange={v => { setHeadV(v); prefs.set('headv', v) }} title="Which head camera the head view shows. Depth: 320x200, coloured on this laptop (not registered to the colour view). Stereo: 1920x1536, ~0.5 MB a frame, so at most 10 fps"
        options={[['head', 'RGB'], ['depth', 'Depth'], ['stereo_l', 'SL', 'Head stereo left, 1920x1536'], ['stereo_r', 'SR', 'Head stereo right, 1920x1536']]} /></>}
    </>}>
      {view === 'look' ? <div className="pbody cams"><EyesLook /></div> : <div className="pbody cams">
        <Feed cam={shown(0)} main />
        <div className="feeds"><Feed cam={shown(1)} onClick={() => swap(1)} /><Feed cam={shown(2)} onClick={() => swap(2)} /></div>
      </div>}
    </Pane>
  )
}
