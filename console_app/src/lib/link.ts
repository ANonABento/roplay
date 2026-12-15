/* The safety link. The WebSocket lives in a Worker so a background tab keeps the heartbeat: Chrome
   throttles main-thread timers in hidden tabs to 1/s, which would trip the robot's 0.5 s dead-man.
   Same messages as the classic page; the server can't tell the two apart. */
import { clockSample, get, set, type Gate } from './store'
import { conv } from './conv'
import { addEvents } from './events'

const WORKER = `let ws,open=false;
function connect(url){ws=new WebSocket(url);
  ws.onopen=()=>{open=true;postMessage({t:'_open'})};
  ws.onmessage=e=>postMessage(e.data);
  ws.onclose=()=>{const was=open;open=false;postMessage({t:'_close'});setTimeout(()=>connect(url),was?200:1000)}}
setInterval(()=>{if(open)ws.send(JSON.stringify({cmd:'hb',ts:Date.now()}))},100);
onmessage=e=>{if(e.data.url)connect(e.data.url);else if(open)ws.send(JSON.stringify(e.data))};`

const worker = new Worker(URL.createObjectURL(new Blob([WORKER], { type: 'text/javascript' })))
worker.postMessage({ url: (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws' })

export type Cmd = string | { cmd: string; [k: string]: unknown }
export const send = (x: Cmd) => worker.postMessage(typeof x === 'string' ? { cmd: x } : x)

let lastMsg = 0
/** Lost: socket closed, or nothing heard for 1 s (the robot sends the gate at least that often). */
export const linkLost = () => !get().linkUp || performance.now() - lastMsg > 1000

worker.onmessage = e => {
  const m = typeof e.data === 'string' ? JSON.parse(e.data) : e.data
  lastMsg = performance.now()
  switch (m.t) {
    case '_open': set({ linkUp: true }); break
    case '_close': set({ linkUp: false }); break
    case 'pong': set({ rtt: Date.now() - m.ts }); break
    case 'gate': clockSample(m.now); set({ gate: m.state as Gate, gateSince: m.since || null, active: m.active || null }); break
    case 'hello': onHello(m); break
    case 'health': set({ health: m }); break
    case 'arm': set({ arm: m.arm ?? null }); break
    case 'session': set({ session: m }); break
    case 'setup': set({ setup: m, startJoints: m.start_joints || null }); break
    case 'personas': set({ personas: m.personas || [] }); conv.persona(); break
    case 'log': conv.line(m.line, true); break
    case 'llm_test': set({ llmTest: m }); break
    case 'drive': set({ lastDrive: m }); break
    case 'said': set({ saidN: get().saidN + 1 }); break
    case 'skill_progress': set({ skillProgress: m }); break
    case 'skill_play': set({ skillPlay: m }); break
    case 'skill_clear': set({ skillClear: m }); break
    // the event spine (events.ts): every page sees every refusal, command, state, owner and control change
    case 'event': set({ events: addEvents(get().events, [m]), ...(m.kind === 'owner' ? { owner: m.owner } : {}) }); break
    case 'lease': set({ lease: { holder: m.holder ?? null, pages: m.pages || [], hb: m.hb } }); break  // (hb: the dead-man's health, heartbeat.ts)
    case 'faults': set({ faults: m }); break  // the robot's faults as alarms (faults.ts)
    case 'skillsets': set({ skillsetsN: get().skillsetsN + 1 }); break  // a skill set changed (skills.ts): read it again
    case 'nav': set({ nav: m }); break  // the session's nav lane (navmap.ts, M10)
    case 'rally': set({ rally: m }); break  // a ping-pong stage's status (rally.ts, M11)
    case 'factory_runs': set({ factoryRuns: m }); break  // this console's factory runs (factory/format.ts, M11)
    case 'bye': set({ bye: { why: m.why || 'the console is stopping', at: Date.now() } }); break  // (version.ts: "restarting", not "gone")
  }
  tickLost()
}
function tickLost() { const l = linkLost(); if (l !== get().lost) set({ lost: l }) }
setInterval(tickLost, 200)

function onHello(m: any) {
  clockSample(m.now)
  set({
    gate: m.state, personas: m.personas || [], scenarios: m.scenarios || [],
    llmUrl: m.llm || 'the LLM server', pfields: m.persona_fields || { groups: [], fields: [] }, ttsSize: m.tts || null, startJoints: m.start_joints || null, model: m.model || null, logPath: m.log_path || '',
    replay: m.replay || null,
    page: m.page || null, owner: m.owner || null, events: addEvents(get().events, m.events || []),
    server: m.server || null,  // (version.ts: its boot and bundle: a restart, a page from before a deploy)
  })
  conv.history(m.lines || [])
}
