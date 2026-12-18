import { describe, expect, it } from 'vitest'
import { blockers, recordingOn, robotFix, robotStep, runsStep, safeFixes, startStep, whoStep, type Item, type RobotCtx } from './session'

const C = (o: Partial<RobotCtx> = {}): RobotCtx => ({ gate: ['start', 'x'], startPoseSaved: true, brain: 'edge', llmJob: null, fix: { Battery: 'Charge it.' }, ...o })

describe('Session stepper (M5)', () => {
  it('each robot row gets its fix: RESET is a hold (never safe), the LLM start is a safe command', () => {
    expect(robotFix(['Arms at start pose', 'warn', 'no'], C())).toMatchObject({ kind: 'hold', slot: 'B', safe: false })
    expect(robotFix(['Arms at start pose', 'warn', 'no'], C({ startPoseSaved: false }))).toBeNull()
    expect(robotFix(['Motion gate', 'warn', 'stop · x'], C({ gate: ['stop', 'x'] }))).toMatchObject({ kind: 'hold' })
    expect(robotFix(['Brain', 'bad', 'down'], C())).toMatchObject({ kind: 'cmd', safe: true, cmd: { cmd: 'llm', action: 'start', brain: 'edge' } })
    expect(robotFix(['Brain', 'bad', 'down'], C({ llmJob: { action: 'start' } }))).toMatchObject({ off: true, label: 'starting…' })
    expect(robotFix(['Brain', 'bad', 'down'], C({ brain: 'remote' }))).toBeNull()  // nothing the console can start
    expect(robotFix(['Robot', 'bad', 'left arm e-stop'], C())).toMatchObject({ kind: 'faults', safe: false })
    expect(robotFix(['Start pose', 'bad', 'not saved'], C())).toMatchObject({ kind: 'page', to: 'robot/settings/start_pose' })
    expect(robotFix(['Battery', 'ok', '80%'], C())).toBeNull()
  })
  it('the robot step: worst first, a summary that counts, the advice text kept', () => {
    const it: Item[] = [['Link', 'ok', '20 ms'], ['Battery', 'warn', '30%'], ['Brain', 'bad', 'down']]
    const s = robotStep(it, C())
    expect(s.rows.map(r => r.id)).toEqual(['Brain', 'Battery', 'Link'])
    expect(s.level).toBe('bad')
    expect(s.summary).toBe('1 to fix · 1 to check')
    expect(s.rows[1].help).toBe('Charge it.')
    expect(robotStep([['Link', 'ok', '1 ms']], C()).summary).toBe('all clear')
  })
  it('Fix all safe items runs only the safe commands, once each, never a hold', () => {
    const s = robotStep([['Brain', 'bad', 'down'], ['Arms at start pose', 'warn', 'no'], ['Robot', 'bad', 'e-stop']], C())
    const f = safeFixes([s, robotStep([['Brain', 'bad', 'down']], C())])
    expect(f).toHaveLength(1)
    expect(f[0].cmd).toEqual({ cmd: 'llm', action: 'start', brain: 'edge' })
    expect(safeFixes([robotStep([['Brain', 'bad', 'down']], C({ llmJob: { action: 'start' } }))])).toEqual([])  // already starting
  })
  it('what & who: missing picks are bad and open their sheet; the arm shows only when the scenario moves one', () => {
    const s = whoStep({ scenario: null, persona: { id: 'mateo', name: 'Mateo' }, arm: null })
    expect(s.level).toBe('bad')
    expect(s.rows[0].fix).toMatchObject({ kind: 'sheet', sheet: 'sc' })
    expect(s.rows.map(r => r.id)).toEqual(['scenario', 'persona'])
    const t = whoStep({ scenario: { id: 'social', name: 'Social' }, persona: { id: 'mateo', name: 'Mateo' }, arm: 'real' })
    expect(t.summary).toBe('Social · Mateo · REAL')
    expect(t.rows[2].text).toBe('REAL robot')
    expect(blockers([s, t])).toBe('1 to fix first: Scenario')
  })
  it('runs with: the strip\'s chips minus the session chip, the amber ones in the summary', () => {
    const s = runsStep([{ key: 'speed', label: 'Arm speed', value: 'operator', level: 'ok', title: '', to: 'robot/settings/speed' },
      { key: 'contact', label: 'Contact detection', value: 'OFF', level: 'warn', title: '', to: 'robot/settings/contact' },
      { key: 'who', label: 'session', value: 'x', level: 'ok', title: '', to: 'setup' }])
    expect(s.rows.map(r => r.id)).toEqual(['speed', 'contact'])
    expect(s.level).toBe('warn')
    expect(s.summary).toBe('Contact detection: OFF')
  })
  it('start: each flow state in words; a kept step is marked; a retry counts its attempt', () => {
    expect(startStep({ state: 'off' }).level).toBe('todo')
    const e = startStep({ state: 'error', attempt: 2, error: { step: 'arm', label: 'Robot connection (GDK)', why: 'GDK down' },
      steps: [{ id: 'reset', label: 'RESET', state: 'ok', detail: 'gate stayed at START', kept: true }, { id: 'arm', label: 'Robot connection (GDK)', state: 'fail', detail: 'GDK down' }] })
    expect(e.level).toBe('bad')
    expect(e.summary).toBe('failed at Robot connection (GDK) (attempt 2): GDK down')
    expect(e.rows[0].text).toBe('kept · gate stayed at START')
    expect(e.rows[1].level).toBe('bad')
    expect(startStep({ state: 'starting', steps: [{ id: 'a', label: 'A', state: 'ok', detail: '' }, { id: 'b', label: 'B', state: 'running', detail: '' }] }).summary).toBe('starting: 1/2 steps')
    expect(startStep({ state: 'ready' }).level).toBe('ok')
  })
})

describe('recording badge', () => {
  it('shows while a live session reports its recording step, never otherwise', () => {
    const step = { id: 'recording', state: 'ok', detail: 'ON: voices, faces and the robot are recorded' }
    expect(recordingOn({ live: true, steps: [step] })).toContain('ON:')
    expect(recordingOn({ live: false, state: 'ready', steps: [step] })).toContain('ON:')
    expect(recordingOn({ live: false, state: 'ended', steps: [step] })).toBeNull()
    expect(recordingOn({ live: true, steps: [{ id: 'arm', state: 'ok' }] })).toBeNull()
    expect(recordingOn(null)).toBeNull()
  })
})
