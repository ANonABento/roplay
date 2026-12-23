/* Factory: every skill-factory job (Track E), and for the job picked every stage -- its state, the reason in plain
   words, whether it is a stub, its timings, and what it made (pictures, previews, tables), found from the stage's
   folder by the server's read model. Beside the jobs, the work in progress that is not a skill yet (drafts from
   video, skill packages, the video verbs: Cards.tsx). M11 (user Q40): a job can be run, retried from its failed stage,
   one stage re-run, or this console's run cancelled -- on the desktop or the Mac only (the Thor refuses: factorydesk.py);
   nothing here deletes a job or touches the robot. */
import { useEffect, useState } from 'react'
import { CardsPage, type Pick } from './Cards'
import { useJson } from '../../lib/http'
import { bytes, clock, duration, words } from '../../lib/format'
import { BlockList } from './Blocks'
import { FactoryBar } from './Bar'
import { JOBS_POLL_MS, ROUTES, RUNNING_POLL_MS, refUrl, type JobDetail, type JobList, type JobSummary, type Links, type StageRow, type Wip } from './api'
import { firstStage, jobActions, timeShares, tone } from './format'
import { send } from '../../lib/link'
import { useStore } from '../../lib/store'

const StatePill = ({ state, running }: { state: string; running?: boolean }) =>
  <span className={'bz-pill ' + tone(running ? 'running' : state)}>{running ? 'running' : words(state)}</span>
const StubTag = () => <span className="bz-stub" title="A placeholder stage: it passed without doing any real work">STUB</span>

/** The job's stages as a row of marks (the list's at-a-glance strip). */
function StageDots({ stages }: { stages: StageRow[] }) {
  return <span className="bz-dots">{stages.map(s => <i key={s.stage} className={tone(s.state) + (s.stub ? ' stub' : '')}
    title={`${words(s.stage)}: ${words(s.state)}${s.stub ? ' (stub)' : ''}`} />)}</span>
}

function JobCard({ job, on, pick }: { job: JobSummary; on: boolean; pick: () => void }) {
  return <button className={'bz-job' + (on ? ' on' : '')} onClick={pick} aria-pressed={on}>
    <span className="bz-job-top"><b className="mono">{job.job_id}</b><StatePill state={job.state} running={job.running} /></span>
    <span className="bz-job-req">{job.request || job.reason}</span>
    <span className="bz-job-foot"><StageDots stages={job.stages} /><span className="hint">{job.route ? `${words(job.route)} · ` : ''}{clock(job.updated_at)}</span></span>
  </button>
}

/** The stages in order: one segment each (all the same width), and under each its share of the job's time as a bar. */
function StageRail({ stages, picked, pick }: { stages: StageRow[]; picked: string | null; pick: (s: string) => void }) {
  const shares = timeShares(stages)
  return <div className="bz-rail" role="tablist" aria-label="Stages">{stages.map((s, i) =>
    <button key={s.stage} role="tab" aria-selected={picked === s.stage} className={'bz-seg ' + tone(s.state) + (picked === s.stage ? ' on' : '')} onClick={() => pick(s.stage)}
      title={`${words(s.stage)}: ${words(s.state)}${s.reason ? '\n' + s.reason : ''}`}>
      <span className="bz-seg-n">{s.index ?? i + 1}</span>
      <span className="bz-seg-name">{words(s.stage)}{s.stub && <StubTag />}</span>
      <span className="bz-seg-state">{words(s.state)}{s.has_visuals && <span className="bz-eye" title="This stage has pictures">◉</span>}</span>
      <span className="bz-seg-time num">{duration(s.duration_s)}</span>
      <span className="bz-seg-share" title={`${Math.round(shares[i] * 100)} % of the job's time`}><i style={{ width: `${shares[i] * 100}%` }} /></span>
    </button>)}</div>
}

function StagePanel({ s, links }: { s: StageRow; links: Links }) {
  const opts = Object.keys(s.options || {}).length ? JSON.stringify(s.options) : ''
  return <article className="bz-stage">
    <header className={'bz-verdict ' + tone(s.state)}>
      <h3>{s.index}. {words(s.stage)} <StatePill state={s.state} />{s.stub && <StubTag />}</h3>
      <p className="bz-reason">{s.reason || (s.state === 'pending' ? 'Not run yet.' : 'No reason recorded.')}</p>
      {s.state === 'stale' && <p className="hint">Stale: this result was made from inputs that have changed since (the recorded verdict was {words(s.verdict)}).</p>}
    </header>
    <dl className="bz-meta">
      <div><dt>implementation</dt><dd className="mono">{s.impl || '—'}</dd></div>
      <div><dt>started</dt><dd>{clock(s.started_at)}</dd></div>
      <div><dt>finished</dt><dd>{clock(s.finished_at)}</dd></div>
      <div><dt>took</dt><dd>{duration(s.duration_s)}</dd></div>
      {opts && <div><dt>options</dt><dd className="mono">{opts}</dd></div>}
      {s.inputs_hash && <div><dt>inputs / outputs hash</dt><dd className="mono">{s.inputs_hash} / {s.outputs_hash || '—'}</dd></div>}
    </dl>
    {s.blocks?.length ? <BlockList blocks={s.blocks} links={links} /> : <div className="hint bz-empty">{s.state === 'pending' ? 'Nothing made yet.' : 'This stage made nothing to show.'}</div>}
    {!!s.files?.length && <details className="bz-files">
      <summary>{s.files_total} files in {s.dir}</summary>
      <ul>{s.files.map(f => <li key={f.path}><a href={refUrl(links, { type: 'file', path: f.ref }) || '#'} target="_blank" rel="noreferrer">{f.path}</a><span className="num hint">{bytes(f.bytes)}</span></li>)}</ul>
      {s.files_total! > s.files.length && <div className="hint">the first {s.files.length} are listed</div>}
    </details>}
  </article>
}

/** One job. `again` counts the bar's Refresh presses: each one reads the job again (as its own poll does while it runs). */
function JobView({ id, again }: { id: string; again: number }) {
  const [poll, setPoll] = useState(0)
  const { data: job, err, reload } = useJson<JobDetail>(ROUTES.job(id), poll)
  const [picked, setPicked] = useState<string | null>(null)
  useEffect(() => { setPicked(null) }, [id])
  useEffect(() => { setPoll(job?.running ? RUNNING_POLL_MS : 0) }, [job?.running])
  useEffect(() => { if (again) reload() }, [again, reload])
  const mine = useStore(s => !!s.factoryRuns?.runs.some(r => r.job === id))
  useEffect(() => { reload() }, [mine, reload])  // this console's run began or ended (a short run never shows its lock)
  if (!job) return <div className="bz-main"><div className="wmsg">{err || 'Loading…'}</div></div>
  const stage = job.stages.find(s => s.stage === (picked || firstStage(job)))
  return <div className="bz-main">
    <header className="bz-jobhead">
      <div className="bz-jobhead-top"><h2>{job.request}</h2><StatePill state={job.state} running={job.running} /></div>
      {job.reason && <p className={'bz-reason ' + tone(job.state)}>{job.stopped_at ? `Stopped at ${words(job.stopped_at)}: ` : ''}{job.reason}</p>}
      <dl className="bz-meta">
        <div><dt>job</dt><dd className="mono">{job.job_id}</dd></div>
        <div><dt>route</dt><dd title={job.route_reason}>{words(job.route)}</dd></div>
        <div><dt>items</dt><dd>{(job.items || []).join(', ') || '—'}</dd></div>
        <div><dt>success</dt><dd>{String(job.spec.success_check ?? '—')}</dd></div>
        <div><dt>made</dt><dd>{clock(job.created_at)}</dd></div>
        <div><dt>last touched</dt><dd>{clock(job.updated_at)}</dd></div>
        <div><dt>in stages</dt><dd>{duration(job.duration_s)}</dd></div>
      </dl>
      {(job.stubs.length > 0 || job.status_source === 'recorded') && <p className="bz-stubnote">
        {job.stubs.length > 0 && `${job.stubs.length} of ${job.stages.length} stages are stubs: they passed without doing any real work.`}
        {job.status_source === 'recorded' && ' States are the recorded results, not re-checked.'}</p>}
      {err && <p className="bz-reason bad">Could not read it again: {err}</p>}
      <JobActs job={job} picked={stage?.stage ?? null} />
    </header>
    <StageRail stages={job.stages} picked={stage?.stage ?? null} pick={setPicked} />
    {stage && <StagePanel s={stage} links={job.links} />}
    <details className="bz-files bz-log">
      <summary>Log: {job.log_total} events{job.log_total > job.log.length ? ` (the last ${job.log.length} shown)` : ''} · <a href={refUrl(job.links, { type: 'file', path: job.log_file }) || '#'} target="_blank" rel="noreferrer">{job.log_file}</a></summary>
      <ul>{job.log.map((e, i) => <li key={i}><span className="num hint">{clock(e.t)}</span><b>{words(e.event)}</b><span>{e.stage ? words(String(e.stage)) : ''}</span>
        <span className="hint">{String(e.reason ?? e.verdict ?? e.error ?? '')}</span></li>)}</ul>
    </details>
  </div>
}

/** Run / Retry from the failed stage / Re-run the stage on screen / Cancel (M11): one command each, the server decides. */
function JobActs({ job, picked }: { job: JobDetail; picked: string | null }) {
  const runs = useStore(s => s.factoryRuns)
  const a = jobActions(job, runs, picked), mine = runs?.runs.find(r => r.job === job.job_id)
  return <div className="bz-acts" aria-label="Run this job">
    {mine && <span className="bz-running">running here{mine.stage ? ` (${words(mine.stage)} only)` : ''} · pid {mine.pid}{mine.cancelling ? ' · cancelling…' : ''}</span>}
    {a.cancel && <button className="bz-act" data-act="factory-cancel" onClick={() => send({ cmd: 'factory_cancel', job: job.job_id })} title="Stop this console's run (SIGTERM, then SIGKILL after 10 s)">Cancel</button>}
    {a.primary && <button className="bz-act bz-pri" data-act="factory-run" disabled={!!a.primary.blocked} title={a.primary.blocked || 'Run the job on this machine (the factory\'s own CLI, nice 10); its stages that passed are kept'}
      onClick={() => send({ cmd: 'factory_run', job: job.job_id, state: job.state })}>{a.primary.label}</button>}
    {a.rerun && <button className="bz-act" data-act="factory-rerun" disabled={!!a.rerun.blocked} title={a.rerun.blocked || 'Run only this stage again (its needs must have passed)'}
      onClick={() => send({ cmd: 'factory_run', job: job.job_id, stage: a.rerun!.stage })}>{a.rerun.label}</button>}
    {(a.primary?.blocked || a.rerun?.blocked) && !mine && <span className="hint">{a.primary?.blocked || a.rerun?.blocked}</span>}
  </div>
}

/** No job to show: say where jobs are read from and how one is made (nothing on this page makes one). */
function NoJobs({ list }: { list: JobList }) {
  return <div className="bz-none">
    <h2>No factory jobs yet</h2>
    <p>A job takes one task request through the skill factory's stages: {list.stage_order.map(words).join(' → ')}. This page shows each stage's result as it is written.</p>
    <p>{list.exists ? 'Jobs are read from' : 'Jobs would be read from this folder, which does not exist yet:'}</p>
    <code>{list.root}</code>
    <p>Make one from a terminal (this page runs, retries and cancels jobs; it doesn't make them):</p>
    <code>python scripts/factory/job.py new scripts/factory/example_stack_cups.json{'\n'}python scripts/factory/job.py run &lt;job id&gt;</code>
  </div>
}

type JobsView = 'jobs' | 'wip'

/** The work in progress: drafts, packages and video verbs as cards (GET /factory/wip). */
function WipView({ again }: { again: number }) {
  const { data, err, reload } = useJson<Wip>(ROUTES.wip)
  const [picked, setPicked] = useState<Pick | null>(null)
  useEffect(() => { if (again) reload() }, [again, reload])
  return <CardsPage colls={data?.collections || null} err={err} query="" picked={picked} pick={setPicked} />
}

export function Jobs({ tabs }: { tabs: React.ReactNode }) {
  const { data, err, loading, reload } = useJson<JobList>(ROUTES.jobs, JOBS_POLL_MS)
  const runsKey = useStore(s => (s.factoryRuns?.runs || []).map(r => r.job).join(','))
  const runsAllowed = useStore(s => s.factoryRuns?.allowed ?? false), runsWhy = useStore(s => s.factoryRuns?.why)
  useEffect(() => { reload() }, [runsKey, reload])  // a run of this console began or ended: the list's states now
  const [picked, setPicked] = useState<string | null>(null)
  const [again, setAgain] = useState(0)
  const [view, setView] = useState<JobsView>('jobs')
  const jobs = data?.jobs || [], id = picked && jobs.some(j => j.job_id === picked) ? picked : jobs[0]?.job_id ?? null
  const tab = (v: JobsView, title: string, hint: string, n?: number) => <button role="tab" aria-selected={view === v} className={'pst' + (view === v ? ' sel' : '')}
    title={hint} onClick={() => setView(v)}><span className="pn">{title}</span>{n != null && <span className="pt">{n}</span>}</button>
  return <div className="v3main bz">
    <FactoryBar tabs={tabs} loading={loading} reload={() => { reload(); setAgain(n => n + 1) }}
      note={view === 'wip' ? 'read-only' : !runsAllowed ? `runs: ${runsWhy || 'not here'}` : 'runs on this machine · one at a time · never on the Thor'}>
      <div className="bz-sections" role="tablist" aria-label="Factory pages">
        {tab('jobs', 'Jobs', 'The factory\'s jobs, stage by stage', data ? jobs.length : undefined)}
        {tab('wip', 'Work in progress', 'Not skills yet: drafts from video, skill packages, the video verbs')}
      </div>
      {view === 'jobs' && data && jobs.length > 0 && <span className="hint mono bz-root" title="The factory's data root (ROPLAY_FACTORY_ROOT, else ROPLAY_DATA/factory)">{data.root}</span>}
      {err && <span className="bz-reason bad">{err}</span>}
    </FactoryBar>
    {view === 'wip' ? <WipView again={again} /> : <div className="bz-body">
      {jobs.length > 0 && <aside className="bz-side">{jobs.map(j => <JobCard key={j.job_id} job={j} on={j.job_id === id} pick={() => setPicked(j.job_id)} />)}</aside>}
      {id ? <JobView key={id} id={id} again={again} /> : data ? <NoJobs list={data} /> : <div className="bz-main"><div className="wmsg">{err ? '' : 'Loading…'}</div></div>}
    </div>}
  </div>
}
