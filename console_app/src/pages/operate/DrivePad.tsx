/* The drive pad under the conversation: six hold-to-step buttons and one line saying why not / what it did. One gated
   base move per 1 s hold, only from START, never blind: the checks are rules.ts through nav.ts, exactly as the
   Navigation pane ran them; the step and the stations are in the map (the minimap, M). */
import { useStore } from '../../lib/store'
import { driveBlock, LIDQ, recentDrive, stationBlock, stepBlock } from '../../lib/nav'
import { useDrive } from '../../lib/drive'
import { driveCmd, driveHint, PAD } from '../../lib/drivelogic'
import { HoldBtn } from '../../ui/HoldBtn'
import { useTick, useWant } from '../../ui/util'

export function DrivePad() {
  const homing = useStore(s => s.session.homing), odom = useStore(s => s.odom)
  const { step, target } = useDrive()
  useTick(300)
  // no driving blind: the pad itself asks for the LiDARs, at the rate the Navigation pane did (its checks need both
  // sweeps under 2 s old); joints too: the robot's own body is filtered out
  useWant(() => ({ lidar: LIDQ.std, odom, hz: 5 }), [odom])
  const blk = driveBlock(), driving = homing === 'driving the base'
  const hint = driveHint({ driving, block: blk, target, stationBlock: target && blk == null ? stationBlock(target) : null, last: recentDrive(), step })
  return <div className="dpad" role="group" aria-label="Drive the base">
    <div className="dkeys">{PAD.map(([d, label, t]) => {
      const b = blk == null ? stepBlock(d, step) : blk
      return <HoldBtn key={d} className="dir" blocked={b || driving} recheck={() => driveBlock() || stepBlock(d, step)} title={'Hold 1 s: ' + t} cmd={() => driveCmd(d, step)}>{label}</HoldBtn>
    })}</div>
    <div className="dsay"><span className="lbl">drive · {Math.round(step * 100)} cm</span><span className={'hint ' + hint.level} title={hint.text}>{hint.text}</span></div>
  </div>
}
