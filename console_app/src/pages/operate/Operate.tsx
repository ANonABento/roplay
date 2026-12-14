/* Live (was Operate; plan console_redesign_1213 f1, M8; user Q7: task-driven layouts). The task the robot is doing sets
   the whole layout (lib/task.ts taskOf → nextLayout; the layouts are data in lib/layouts.ts):
     talk     the conversation leads, the world smaller, the head camera
     pick     the world leads with its read-outs, the pipeline strip and LOOK NOW, all three cameras
     gesture  the world leads (live robot + the twin's ghost), the play's progress, the head camera
     nav      the nav map leads (over the world, which stays mounted), the base's job, the head camera (M10)
     rally    a ping-pong stage from above and the side over the world, its pass lines and person watch (M11)
   Every layout: the layout bar (the task, Auto or a pinned layout -- a pin says what the task would show), the world,
   the side column (the task card with the sticky refusal, the conversation, the drive pad), the camera strip.
   The world is never remounted on a layout change (the split is moved instead); each layout keeps its own split per
   laptop (0 resets this one's). The task is read TASK_HZ times a second: a layout follows its task within 1/TASK_HZ s. */
import { useEffect, useMemo, useRef } from 'react'
import { Panel, PanelGroup, PanelResizeHandle, type ImperativePanelGroupHandle } from 'react-resizable-panels'
import { onKey } from '../../lib/safety'
import { get, prefs, useStore } from '../../lib/store'
import { model } from '../../lib/conv'
import { goScenario, hasArm, usePicks } from '../../lib/picks'
import { nextLayout, taskOf, type LayoutPick, type Task, type TaskInput } from '../../lib/task'
import { LAYOUTS, LAYOUT_IDS, validPin, type LayoutId } from '../../lib/layouts'
import { pinLayout } from '../../lib/layoutpin'
import { useTick } from '../../ui/util'
import { PipelineStrip } from '../../world/StageStrip'
import { WorldPane } from '../../world/WorldPane'
import { WorldHud } from '../../world/Hud'
import { CamStrip } from '../../world/CamStrip'
import { get3, setStrip } from '../../world/store3'
import { Conversation } from './Conversation'
import { DrivePad } from './DrivePad'
import { Minimap } from './Minimap'
import { TaskCard } from './TaskCard'
import { NavMap } from '../places/NavMap'
import { RallyView } from './RallyView'
import '../places/places.css'
import './live.css'

export const TASK_HZ = 4
const MIN_WORLD_PCT = Math.min(...LAYOUT_IDS.map(id => LAYOUTS[id].minWorldPct))
const MIN_SIDE_PCT = Math.min(...LAYOUT_IDS.map(id => LAYOUTS[id].minSidePct))
const SPLITS_KEY = 'liveSplits'  // per laptop: each layout's [world, side] percentages

/** The task's inputs, read from the store and the conversation model now. */
function taskInput(): TaskInput {
  const s = get(), sess = s.session, live = sess.live || sess.state === 'ready'
  const sc = live ? s.scenarios.find(x => x.id === sess.scenario) : goScenario(s, usePicks.getState().go)
  const nav = s.nav?.live ? s.nav.job || null : null
  const rally = s.rally?.live && s.rally.state !== 'done' ? s.rally.stage || 'stage' : null
  return { sessionLive: live, scenarioUsesArm: hasArm(sc), homing: sess.homing || null, tool: model.arm?.what || null, nav, rally,
    skill: sess.homing && /^playing /.test(sess.homing) ? s.skillProgress?.gesture || null : null }  // (progress outlives the play)
}

const splits = (): Partial<Record<LayoutId, number[]>> => prefs.get(SPLITS_KEY, {})
const splitOf = (id: LayoutId): number[] => { const v = splits()[id]; return Array.isArray(v) && v.length === 2 && v.every(x => typeof x === 'number') ? v : [LAYOUTS[id].worldPct, 100 - LAYOUTS[id].worldPct] }

export function Operate() {
  useTick(1000 / TASK_HZ)
  useStore(s => s.session); useStore(s => s.skillProgress); useStore(s => s.nav?.job); useStore(s => s.rally?.live)  // (a task change on these redraws at once)
  const pin = validPin(useStore(s => s.layoutPin))
  const inp = taskInput(), task = taskOf(inp)
  const prev = useRef<LayoutPick | null>(null)
  const L = nextLayout(prev.current, task, inp.scenarioUsesArm, pin, Date.now())
  prev.current = L
  const lay = LAYOUTS[L.id]
  const group = useRef<ImperativePanelGroupHandle>(null), shown = useRef<LayoutId>(L.id)
  useEffect(() => { shown.current = L.id; group.current?.setLayout(splitOf(L.id)) }, [L.id])
  useEffect(() => onKey(k => {
    if (k === '0') { const v = splits(); delete v[shown.current]; prefs.set(SPLITS_KEY, v); group.current?.setLayout(splitOf(shown.current)); return true }
    if (k === 'c') { setStrip(!get3().strip); return true }
    return false
  }), [])
  // the heavy parts are the same elements across the TASK_HZ redraws (React skips them): only the bar and the card redraw
  const world = useMemo(() => <WorldPane hud={lay.hud ? <WorldHud /> : undefined} corner={<Minimap />} />, [lay.hud])
  const side = useMemo(() => <><Conversation /><DrivePad /></>, [])
  return <div className="v3main nextop lv" data-layout={L.id} data-auto={L.auto} data-pinned={L.pinned ? 'yes' : 'no'}>
    <LayoutBar pick={L} task={task} />
    {lay.pipeline && <PipelineStrip />}
    <div className="nrow">
      <PanelGroup ref={group} direction="horizontal" onLayout={v => { if (v.length === 2) prefs.set(SPLITS_KEY, { ...splits(), [shown.current]: v }) }}>
        <Panel id="world" order={0} defaultSize={splitOf(L.id)[0]} minSize={MIN_WORLD_PCT}><div className="lv-main" data-main={lay.main}>{world}{lay.main === 'map' && <div className="lv-over"><NavMap /></div>}{lay.main === 'rally' && <div className="lv-over"><RallyView /></div>}</div></Panel>
        <PanelResizeHandle className="ngutter" />
        <Panel id="side" order={1} defaultSize={splitOf(L.id)[1]} minSize={MIN_SIDE_PCT}><div className="nconv lv-side"><TaskCard task={task} layout={L.id} />{side}</div></Panel>
      </PanelGroup>
    </div>
    <CamStrip cams={lay.cams} />
  </div>
}

/** The task in words and the layout: Auto (the task's) or a pinned one, which then says what the task would show. */
function LayoutBar({ pick, task }: { pick: LayoutPick; task: Task }) {
  return <div className="lv-bar0" role="toolbar" aria-label="Live layout">
    <span className="lv-k">Task</span><b className="lv-task" data-task={task.kind}>{task.kind === 'idle' ? 'none' : task.kind}</b>
    <span className="lv-why" title={pick.why}>{pick.why}</span>
    <span className="lv-fill" />
    {pick.pinned && <span className="lv-pin" data-pin={pick.id} title="This layout stays whatever the task; Auto lets the task set it again">
      pinned {LAYOUTS[pick.id].label} · the task would show {LAYOUTS[pick.auto].label}</span>}
    <span className="lv-k">Layout</span>
    <div className="lv-seg">
      <button className={!pick.pinned ? 'on' : ''} data-layout-btn="auto" onClick={() => pinLayout('auto')} title="The task sets the layout (talk, pick, gesture, nav, rally)">
        Auto{!pick.pinned ? ` · ${LAYOUTS[pick.auto].label}` : ''}</button>
      {LAYOUT_IDS.map(id => <button key={id} className={pick.pinned && pick.id === id ? 'on' : ''} data-layout-btn={id} onClick={() => pinLayout(id)}
        title={`Pin ${LAYOUTS[id].label}: ${LAYOUTS[id].hint}`}>{LAYOUTS[id].label}</button>)}
    </div>
  </div>
}
