/* The Live layouts (plan console_redesign_1213 f1, M8; user Q7: task-driven -- the task sets the whole Live layout).
   Data only: what each layout shows and how big, so the page is drawn from this table and a new task kind is a row.
   - talk: the conversation leads (the world smaller), the head camera only;
   - pick: the world leads with its read-outs open and the pipeline strip (capture → replay, LOOK NOW), all three
     cameras (the wrists see the grasp);
   - gesture: the world leads (live robot + the twin's ghost), the head camera;
   - nav: the map leads (the base, its target, the places, the trail; M10) over the world (kept mounted), the head
     camera.
   `main` is what fills the big pane: the 3-D world, or the nav map drawn over it.
   Every layout keeps the task card (with the sticky refusal) and the camera strip (Q11). Fewer cameras is also less
   for the robot to send: a camera not shown is not asked for (useWant). The operator may pin one (shown as pinned,
   never hidden); a pin from an older page that names no layout here falls back to Auto (validPin). Pure: the pin itself
   is kept by layoutpin.ts. */
export type LayoutId = 'talk' | 'pick' | 'gesture' | 'nav'
export type CamId = 'head' | 'left' | 'right'
export type MainView = 'world' | 'map'
export interface Layout { label: string; worldPct: number; minWorldPct: number; minSidePct: number; cams: CamId[]; pipeline: boolean; hud: boolean; main: MainView; hint: string }

export const LAYOUTS: Record<LayoutId, Layout> = {
  talk: { label: 'Talk', worldPct: 42, minWorldPct: 25, minSidePct: 30, cams: ['head'], pipeline: false, hud: false, main: 'world',
    hint: 'the conversation leads: turns, timings, the gestures offered; the head camera' },
  pick: { label: 'Pick', worldPct: 66, minWorldPct: 40, minSidePct: 22, cams: ['head', 'left', 'right'], pipeline: true, hud: true, main: 'world',
    hint: 'the world leads with its read-outs, the look\'s pipeline and LOOK NOW; all three cameras' },
  gesture: { label: 'Gesture', worldPct: 70, minWorldPct: 40, minSidePct: 22, cams: ['head'], pipeline: false, hud: true, main: 'world',
    hint: 'the world leads: the live robot and the twin\'s plan as a ghost; the play\'s progress' },
  nav: { label: 'Nav', worldPct: 62, minWorldPct: 40, minSidePct: 22, cams: ['head'], pipeline: false, hud: false, main: 'map',
    hint: 'the map leads: the base, where it is going, the places and its trail; the head camera' },
}
export const LAYOUT_IDS = Object.keys(LAYOUTS) as LayoutId[]
export const PIN_KEY = 'layoutPin'  // per laptop (prefs), never safety state

/** A stored pin, if it names a layout here (else Auto: an old or broken value never breaks Live). */
export function validPin(x: unknown): LayoutId | null {
  return typeof x === 'string' && (LAYOUT_IDS as string[]).includes(x) ? x as LayoutId : null
}
