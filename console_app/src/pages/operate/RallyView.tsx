/* The Rally layout's big pane (plan console_redesign_1213 f1, M11): a ping-pong stage seen from above and from the
   robot's right side -- the table and the net, the ball's newest flight as the stereo tracked it (dots), the rest of
   its flight as predicted (dashed), the paddle's planned stroke (a line) and where the paddle is now, the stage and its
   step. Drawn on this laptop from what the stage publishes (rally_status.py, at most 10 Hz); grey first, the ball ink,
   amber while the arm holds, red only for a stop or a failure (ISA-101).

   With no stage publishing it says how a stage starts (by script on the Thor, Q39: the console only shows) and the
   newest run's verdict; the task card lists the pass lines. */
import { useEffect, useRef, useState } from 'react'
import { now, useStore } from '../../lib/store'
import { fitSide, fitTop, lastFlight, NET_H, rallyScore, rallyState, stageTitle, sidePx, TABLE_HALF_X, TABLE_HALF_Y, topPx, type Pt3, type RallyMsg } from '../../lib/rally'

const PAD_PX = 14
const BALL_PX = 3.2
const LABEL_OFF_M = 0.3  // the end labels, this far beyond each end line (the robot's at its right corner: the paddle holds mid-end)
const RUN_HINT = 'python scripts/play_rally_robot.py <stage>'  // the runbook's one script (docs/research/ping_pong_robot_day.md)

export function RallyView() {
  const r = useStore(s => s.rally)
  const top = useRef<HTMLCanvasElement>(null), side = useRef<HTMLCanvasElement>(null)
  const [size, setSize] = useState(0)
  useEffect(() => {
    const ro = new ResizeObserver(() => setSize(n => n + 1))
    for (const c of [top.current, side.current]) if (c) ro.observe(c)
    return () => ro.disconnect()
  }, [])
  useEffect(() => { if (top.current) drawTop(top.current, r); if (side.current) drawSide(side.current, r) }, [r, size])
  const st = rallyState(r)
  const { title, hint } = stageTitle(r)  // (the stage's own title, else its id: nothing here names a stage)
  return <div className="lv-rally" data-rally={st.word}>
    <div className="lv-rhead"><b title={hint}>{title}</b><span className={'lv-rst l-' + st.level}>{st.word}</span><span className="lv-rstep" title={st.why}>{st.why}</span></div>
    <Score r={r} />
    <div className="lv-rviews">
      <div className="lv-rtop"><canvas ref={top} aria-label="The table from above: the ball, its prediction, the stroke" /><span className="lv-rcap">from above · the robot's end at the bottom</span></div>
      <div className="lv-rside"><canvas ref={side} aria-label="The table from the robot's right side" /><span className="lv-rcap">from the side · the person to the right</span></div>
    </div>
    {!r?.live && <p className="lv-rnone">No stage is publishing. A stage starts from its script on the Thor (<code>{RUN_HINT}</code>); this
      layout then shows it live, and STOP / PAUSE work on it as on any motion.{r?.runs?.[0] ? ` Newest: ${r.runs[0].stage} ${r.runs[0].pass ? 'PASSED' : 'NOT PASSED'} (${r.runs[0].name}).` : ''}</p>}
  </div>
}

function setup(el: HTMLCanvasElement) {
  const dpr = Math.min(devicePixelRatio || 1, 2), W = Math.round(el.clientWidth * dpr), H = Math.round(el.clientHeight * dpr)
  if (!W || !H) return null
  if (el.width !== W || el.height !== H) { el.width = W; el.height = H }
  const g = el.getContext('2d')!, css = getComputedStyle(el), v = (k: string, d: string) => css.getPropertyValue(k).trim() || d
  g.clearRect(0, 0, W, H); g.lineWidth = dpr; g.font = `${10 * dpr}px JetBrains Mono, monospace`
  return { g, W, H, dpr, ink: v('--t0', '#e6e8ec'), mute: v('--t1', '#a3aab6'), faint: v('--t2', '#6b7380'), line: v('--l1', '#2b313b'),
    floor: v('--b2', '#1b1f26'), warn: v('--warn', '#f59e0b'), bad: v('--bad', '#ef4444') }
}

function poly(g: CanvasRenderingContext2D, pts: [number, number][]) { g.beginPath(); pts.forEach(([a, b], i) => i ? g.lineTo(a, b) : g.moveTo(a, b)) }

function drawTop(el: HTMLCanvasElement, r: RallyMsg | null) {
  const c = setup(el)
  if (!c) return
  const { g, W, H, dpr } = c, f = fitTop(W, H, PAD_PX * dpr), P = (x: number, y: number) => topPx(f, x, y)
  const [x0, y0] = P(TABLE_HALF_X, TABLE_HALF_Y), [x1, y1] = P(-TABLE_HALF_X, -TABLE_HALF_Y)
  g.fillStyle = c.floor; g.fillRect(x0, y0, x1 - x0, y1 - y0); g.strokeStyle = c.faint; g.strokeRect(x0, y0, x1 - x0, y1 - y0)
  g.setLineDash([3 * dpr, 3 * dpr]); poly(g, [P(TABLE_HALF_X, 0), P(-TABLE_HALF_X, 0)]); g.stroke(); g.setLineDash([])  // the centre line
  g.lineWidth = 2 * dpr; g.strokeStyle = c.mute; poly(g, [P(0, TABLE_HALF_Y + 0.15), P(0, -TABLE_HALF_Y - 0.15)]); g.stroke(); g.lineWidth = dpr  // the net
  g.fillStyle = c.faint; g.textAlign = 'center'; g.fillText('robot', ...P(-TABLE_HALF_X - LABEL_OFF_M, -TABLE_HALF_Y)); g.fillText('person', ...P(TABLE_HALF_X + LABEL_OFF_M, 0))
  draw3(g, c, r, (p: Pt3) => P(p[0], p[1]), dpr)
}

function drawSide(el: HTMLCanvasElement, r: RallyMsg | null) {
  const c = setup(el)
  if (!c) return
  const { g, dpr } = c, f = fitSide(c.W, c.H, PAD_PX * dpr), P = (x: number, z: number) => sidePx(f, x, z)
  g.lineWidth = 3 * dpr; g.strokeStyle = c.faint; poly(g, [P(-TABLE_HALF_X, 0), P(TABLE_HALF_X, 0)]); g.stroke()  // the table top
  g.lineWidth = 2 * dpr; g.strokeStyle = c.mute; poly(g, [P(0, 0), P(0, NET_H)]); g.stroke(); g.lineWidth = dpr  // the net
  g.setLineDash([2 * dpr, 4 * dpr]); g.strokeStyle = c.line
  for (const z of [0.2, 0.4, 0.6]) { poly(g, [P(-TABLE_HALF_X - 0.45, z), P(TABLE_HALF_X + 0.45, z)]); g.stroke() }
  g.setLineDash([])
  g.fillStyle = c.faint; g.textAlign = 'left'; g.fillText('0.2 m', ...P(TABLE_HALF_X + 0.1, 0.2))
  draw3(g, c, r, (p: Pt3) => P(p[0], p[2]), dpr)
}

/** The stroke, the paddle, the ball's flight and its prediction, in either view (`at`: a table point -> px). */
function draw3(g: CanvasRenderingContext2D, c: NonNullable<ReturnType<typeof setup>>, r: RallyMsg | null, at: (p: Pt3) => [number, number], dpr: number) {
  if (!r?.live) return
  const plan = r.stroke?.plan || []
  if (plan.length > 1) { g.strokeStyle = c.mute; g.lineWidth = 2 * dpr; poly(g, plan.map(at)); g.stroke(); g.lineWidth = dpr }
  const pad = r.paddle?.p
  if (pad) { const [a, b] = at(pad); g.strokeStyle = r.state === 'holding' || r.person?.stop ? c.warn : c.ink; g.lineWidth = 2.5 * dpr; g.beginPath(); g.arc(a, b, 7 * dpr, 0, 7); g.stroke(); g.lineWidth = dpr }
  const pred = r.ball?.pred || []
  if (pred.length > 1) { g.strokeStyle = c.mute; g.setLineDash([4 * dpr, 4 * dpr]); poly(g, pred.map(at)); g.stroke(); g.setLineDash([]) }
  const fl = lastFlight(r.ball?.track)
  fl.forEach((p, i) => {
    const [a, b] = at([p[1], p[2], p[3]])
    g.globalAlpha = 0.35 + 0.65 * (i + 1) / fl.length; g.fillStyle = c.ink; g.beginPath(); g.arc(a, b, BALL_PX * dpr, 0, 7); g.fill()
  })
  g.globalAlpha = 1
}

/** The counts a player cares about (polish 12-14 #8), over the views: this rally's robot hits, the best rally today,
 *  returns / balls today, the last miss and why. A dash is "not reported", with why in the tooltip; never a made-up 0. */
function Score({ r }: { r: RallyMsg | null }) {
  const sc = rallyScore(r, now()), n = (v: number | null) => v == null ? '—' : String(v)
  return <div className="lv-score" aria-label="Score" title={`From ${sc.source}.`}>
    <div data-score="rally" title={'This rally: ' + sc.rallyWhy}><b>{n(sc.rally)}</b><span>{r?.live ? 'this rally' : 'last rally'} · robot hits</span></div>
    <div data-score="best"><b>{n(sc.best)}</b><span>best rally today</span></div>
    <div data-score="returns"><b>{sc.returns == null ? '—' : `${sc.returns} / ${sc.balls}`}</b><span>returns / balls today</span></div>
    <div data-score="miss" className="lv-miss"><b>{sc.lastMiss || '—'}</b><span>last miss</span></div>
  </div>
}
