/* Robot -> Settings (plan console_redesign_1213 M2; user 12-13 Q21: all in one place, no mirrored controls): every
   setting the robot runs with, each saying when it applies, and the read-backs the robot gives (contact detection).
   The chrome's "Running with" strip points here, at one setting. Controls send `set`; the robot checks the value
   and every page's strip follows its answer (a refused value is a refusal toast, with this page as the fix). */
import { useEffect, useState } from 'react'
import { send } from '../../lib/link'
import { set, useStore } from '../../lib/store'
import { appliesText, contactBlock, contactView, MOTION_KEYS, type ContactInfo, type SettingInfo } from '../../lib/settings'
import { linkLost } from '../../lib/link'
import { HoldButton } from '../../ui/HoldButton'
import { useWant } from '../../ui/util'
import { lazyPart } from '../../ui/lazyPart'
// the start pose's 3-D view: its own chunk with three.js (r3 speed), loaded when Settings draws it
const Pose = lazyPart<Record<string, never>>(() => import('../setup/Pose'), 'Pose', <div className="wmsg">loading the 3-D view…</div>)
import { Llm } from '../setup/Llm'
import { Audio } from '../setup/Audio'

type Sec = 'motion' | 'pose' | 'brain' | 'voice'
/** Which section holds a setting (the strip's chips name settings). */
const SECTION_OF: Record<string, Sec> = { speed: 'motion', arms: 'motion', ready_plans: 'motion', nav: 'motion', nav_speed: 'motion', contact: 'motion',
  start_pose: 'pose', brain: 'brain', local_model: 'brain', edge_model: 'brain', volume: 'voice', endpoint: 'voice' }
const SECTIONS: [Sec, string, React.ComponentType][] = [['motion', 'Motion & safety', Motion], ['pose', 'Start pose', Pose], ['brain', 'Brain', Llm], ['voice', 'Voice & audio', Audio]]
const FOCUS_MS = 2500  // how long a setting a chip pointed at stays marked
const FOCUS_SCROLL_MS = [50, 400, 1000]  // when it is scrolled into view
const POSE_HZ = 15  // the arms against the start pose (its 3D ghost) while that section shows
const IDLE_HZ = 2

export function Settings() {
  const focus = useStore(s => s.settingFocus)
  const [sec, setSec] = useState<Sec>('motion')
  useEffect(() => { if (focus && SECTION_OF[focus]) setSec(SECTION_OF[focus]) }, [focus])
  useEffect(() => {  // scroll to the setting a chip pointed at, mark it a moment, then forget it
    if (!focus) return
    const to = () => document.getElementById('set-' + focus)?.scrollIntoView({ block: 'center' })
    const ts = FOCUS_SCROLL_MS.map(ms => setTimeout(to, ms))  // (again once the page's chunk and its data have laid out)
    const t1 = setTimeout(() => set({ settingFocus: null }), FOCUS_MS)
    return () => { ts.forEach(clearTimeout); clearTimeout(t1) }
  }, [focus, sec])
  useWant(() => ({ hz: sec === 'pose' ? POSE_HZ : IDLE_HZ }), [sec])
  const Body = (SECTIONS.find(x => x[0] === sec) || SECTIONS[0])[2]
  return <div className="setrow">
    <nav className="side" aria-label="Settings">
      <div className="sh lbl">Settings</div>
      {SECTIONS.map(([id, label]) => <button key={id} className={sec === id ? 'on' : ''} onClick={() => setSec(id)}>{label}</button>)}
    </nav>
    <div className="stage"><Body /></div>
  </div>
}

function Motion() {
  const setup = useStore(s => s.setup), focus = useStore(s => s.settingFocus)
  const contact = useStore(s => ((s.health.robot || {}) as any).power?.contact)
  const S = setup.settings || {}, info = (setup.info || {}) as Record<string, SettingInfo>, cinfo = setup.contact as ContactInfo | undefined
  const cv = contactView(contact, cinfo)
  return <section className="pane">
    <div className="ph"><h2>Motion &amp; safety</h2><div className="tools"><span className="hint">What the arm and the base run with · each says when it applies</span></div></div>
    <div className="rs-list">
      {MOTION_KEYS.map(k => {
        const inf = info[k]
        if (!inf) return <div key={k} className="rs-row" id={'set-' + k}><b>{k}</b><span className="hint">the robot did not describe this setting (an older console?)</span></div>
        return <div key={k} id={'set-' + k} className={'rs-row' + (focus === k ? ' rs-focus' : '')}>
          <div className="rs-head"><b>{inf.label}</b><span className="rs-when">{appliesText(inf)}</span></div>
          <div className="rs-seg" role="radiogroup" aria-label={inf.label}>{(inf.choices || []).map(c =>
            <button key={c} role="radio" aria-checked={S[k] === c} className={'hit' + (S[k] === c ? ' on' : '')} onClick={() => S[k] !== c && send({ cmd: 'set', key: k, value: c })}>{c}</button>)}</div>
          {inf.help && <span className="hint">{inf.help}</span>}
        </div>
      })}
      <div id="set-contact" className={'rs-row' + (focus === 'contact' ? ' rs-focus' : '')}>
        <div className="rs-head"><b>Vendor contact detection</b><span className="rs-when">read-back (every 10 s while robot data runs)</span></div>
        <div className={'rs-read ' + cv.level}><i className={'dot ' + cv.level} />{cv.text}</div>
        <ContactSet on={!!contact?.enabled} />
        <span className="hint">{cv.title}. ON sets the vendor's MEDIUM sensitivity, checkout 10 (what its own gestures use; vendor-limit
          plays need it); OFF goes back to what it was before (off after every boot). Logged in Activity. Same as
          <code> python -m roplay.runtime.g2.vendor_safety on | off</code> on the Thor.</span>
      </div>
    </div>
  </section>
}

/** Contact detection on / off (user 12-13 Q20): a 1 s hold, only at START or STOPPED with nothing moving; the robot
 *  checks again, runs vendor_safety on | off and reads it back; every page's read-back and strip follow. */
function ContactSet({ on }: { on: boolean }) {
  const gate = useStore(s => s.gate), owner = useStore(s => s.owner), homing = useStore(s => s.session.homing)
  const blocked = contactBlock({ gate, lost: linkLost(), owner, homing })
  return <div className="rs-seg rs-contact">
    <HoldButton data-contact="on" blocked={on ? 'already on (read back)' : blocked} title="Contact detection ON at MEDIUM" onFire={() => send({ cmd: 'contact_set', on: true })}>Hold: turn ON</HoldButton>
    <HoldButton data-contact="off" blocked={!on ? 'already off (read back)' : blocked} title="Contact detection OFF (vendor-limit plays fall back to the operator caps)" onFire={() => send({ cmd: 'contact_set', on: false })}>Hold: turn OFF</HoldButton>
  </div>
}
