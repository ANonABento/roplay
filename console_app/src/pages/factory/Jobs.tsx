/* Factory: every skill-factory job (Track E), and for the job picked every stage -- its state, the reason in plain
   words, whether it is a stub, its timings, and what it made (pictures, previews, tables), found from the stage's
   folder by the server's read model. Read-only: nothing here starts, changes or deletes a job. */
import { useEffect, useState } from 'react'
import { BlockList } from './Blocks'
import { JOBS_POLL_MS, ROUTES, RUNNING_POLL_MS, refUrl, useJson, type JobDetail, type JobList, type JobSummary, type Links, type StageRow } from './api'
import { bytes, clock, duration, firstStage, timeShares, tone, words } from './format'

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
    <dl className="bz-kv bz-facts">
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

function JobView({ id }: { id: string }) {
  const [poll, setPoll] = useState(0)
  const { data: job, err, reload } = useJson<JobDetail>(ROUTES.job(id), poll)
  const [picked, setPicked] = useState<string | null>(null)
  useEffect(() => { setPicked(null) }, [id])
  useEffect(() => { setPoll(job?.running ? RUNNING_POLL_MS : 0) }, [job?.running])
  if (!job) return <div className="bz-main"><div className="hint bz-empty">{err || 'Loading…'}</div></div>
  const stage = job.stages.find(s => s.stage === (picked || firstStage(job)))
  return <div className="bz-main">
    <header className="bz-jobhead">
      <div className="bz-jobhead-top"><h2>{job.request}</h2><StatePill state={job.state} running={job.running} />
        <button className="ghost" onClick={reload} title="Read the job again">Refresh</button></div>
      {job.reason && <p className={'bz-reason ' + tone(job.state)}>{job.stopped_at ? `Stopped at ${words(job.stopped_at)}: ` : ''}{job.reason}</p>}
      <p className="hint">
        <span className="mono">{job.job_id}</span> · route {words(job.route)} ({job.route_reason}) · items: {(job.items || []).join(', ')} · success: {String(job.spec.success_check ?? '')}
        {' '}· made {clock(job.created_at)} · last touched {clock(job.updated_at)} · {duration(job.duration_s)} in stages
        {job.stubs.length > 0 && <> · <b className="bz-stubnote">{job.stubs.length} of {job.stages.length} stages are stubs</b></>}
        {job.status_source === 'recorded' && <> · <b className="bz-stubnote">states are the recorded results, not re-checked</b></>}
      </p>
      {err && <p className="bz-reason bad">Could not read it again: {err}</p>}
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

export function Jobs({ tabs }: { tabs?: React.ReactNode }) {
  const { data, err, loading, reload } = useJson<JobList>(ROUTES.jobs, JOBS_POLL_MS)
  const [picked, setPicked] = useState<string | null>(null)
  const jobs = data?.jobs || [], id = picked && jobs.some(j => j.job_id === picked) ? picked : jobs[0]?.job_id ?? null
  return <div className="v3main bz">
    <aside className="bz-side">
      {tabs}
      <div className="bz-side-head"><h2>Factory jobs<small>{data ? jobs.length : ''}</small></h2>
        <button className="ghost" onClick={reload} title="Read the job list again">{loading ? '…' : 'Refresh'}</button></div>
      <p className="hint" title="The factory's data root (ROPLAY_FACTORY_ROOT, else ROPLAY_DATA/factory)">read-only · {data?.root || ''}</p>
      {err && <p className="bz-reason bad">{err}</p>}
      {data && !jobs.length && <p className="hint bz-empty">{data.exists ? 'No jobs in this folder yet.' : 'This folder does not exist yet.'} A job is made with scripts/factory/job.py new.</p>}
      <div className="bz-joblist">{jobs.map(j => <JobCard key={j.job_id} job={j} on={j.job_id === id} pick={() => setPicked(j.job_id)} />)}</div>
    </aside>
    {id ? <JobView key={id} id={id} /> : <div className="bz-main"><div className="hint bz-empty">{data ? 'Pick a job.' : err ? '' : 'Loading…'}</div></div>}
  </div>
}
