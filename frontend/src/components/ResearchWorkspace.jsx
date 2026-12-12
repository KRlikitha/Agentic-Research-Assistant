import React from 'react';

const STAGES = [
  { key: 'research_planning', label: '1. Planning' },
  { key: 'task_assignment', label: '2. Task Assignment' },
  { key: 'agent_execution', label: '3. 4 Agents + SearXNG' },
  { key: 'reflection', label: '4. Reflection' },
  { key: 'gap_analysis', label: '5. Gap Analysis' },
  { key: 'report_synthesis', label: '6. Synthesis' },
  { key: 'ieee_formatting', label: '7. IEEE Paper' },
  { key: 'completed', label: 'Done' },
];

const AGENT_ORDER = ['background', 'literature', 'technical', 'analysis'];

export default function ResearchWorkspace({ run, onNavigateTab }) {
  if (!run) {
    return (
      <div className="card">
        <p className="empty-state">Select or start a research run from the Dashboard.</p>
      </div>
    );
  }

  const currentStageIndex = STAGES.findIndex((s) => s.key === run.current_stage);
  const isCompleted = run.status === 'completed';
  const isFailed = run.status === 'failed';

  return (
    <div className="workspace-stack">
      <section className="card workspace-header-card">
        <div className="workspace-top-row">
          <div>
            <span className={`status-badge status-${run.status}`}>{run.status.toUpperCase()}</span>
            <span className="iter-pill">
              Iteration {run.iteration || 0} / {run.max_iterations}
            </span>
          </div>
          {isCompleted && (
            <div className="workspace-actions">
              <button type="button" className="btn btn-secondary" onClick={() => onNavigateTab('results')}>
                View Report &amp; Sources
              </button>
              <button type="button" className="btn btn-primary" onClick={() => onNavigateTab('ieee')}>
                Open IEEE Paper &amp; PDF
              </button>
            </div>
          )}
        </div>
        <h2 className="workspace-query">{run.query}</h2>

        <div className="pipeline-stepper" aria-label="Workflow progress">
          {STAGES.map((stage, index) => {
            let stateClass = 'upcoming';
            if (isCompleted || (currentStageIndex >= 0 && index < currentStageIndex)) {
              stateClass = 'done';
            } else if (!isFailed && index === currentStageIndex) {
              stateClass = 'active';
            } else if (isFailed && index === Math.max(currentStageIndex, 0)) {
              stateClass = 'failed';
            }
            return (
              <div key={stage.key} className={`step-pill ${stateClass}`}>
                {stage.label}
              </div>
            );
          })}
        </div>

        {run.errors && run.errors.length > 0 && (
          <div className="alert alert-error">
            <strong>Workflow Error(s):</strong>
            <ul>
              {run.errors.map((err, i) => (
                <li key={i}>{err}</li>
              ))}
            </ul>
          </div>
        )}
      </section>

      <div className="workspace-two-col">
        <section className="card">
          <h3>Research Plan</h3>
          {!run.research_plan ? (
            <p className="muted-loading">Generating structured research plan with Qwen3.8-27B...</p>
          ) : (
            <div>
              <p className="plan-objective">
                <strong>Objective:</strong> {run.research_plan.objective}
              </p>
              <div className="theme-chips">
                {(run.research_plan.key_themes || []).map((theme) => (
                  <span key={theme} className="theme-chip">
                    {theme}
                  </span>
                ))}
              </div>
            </div>
          )}
        </section>

        <section className="card">
          <h3>Live Execution Timeline</h3>
          <div className="timeline-list">
            {(run.progress_events || [])
              .slice()
              .reverse()
              .map((ev, idx) => (
                <div key={idx} className="timeline-item">
                  <span className="timeline-stage">{ev.stage}</span>
                  <span className="timeline-msg">{ev.message}</span>
                </div>
              ))}
          </div>
        </section>
      </div>

      <section className="card">
        <h3>Specialized Research Agents (LangGraph Parallel Execution)</h3>
        <div className="agents-grid">
          {AGENT_ORDER.map((agentKey) => {
            const agent = run.agent_outputs?.[agentKey];
            if (!agent) return null;
            return (
              <article key={agentKey} className={`agent-card agent-${agent.status}`}>
                <div className="agent-card-head">
                  <h4>{agent.role_title}</h4>
                  <span className={`status-badge status-${agent.status}`}>{agent.status}</span>
                </div>

                <div className="agent-meta">
                  Sources collected: <strong>{agent.sources_collected_count || 0}</strong> &bull; Queries:{' '}
                  <strong>{agent.search_queries_executed?.length || 0}</strong>
                </div>

                {agent.assigned_subtasks?.length > 0 && (
                  <div className="agent-subtasks">
                    <strong>Assigned Subtasks:</strong>
                    <ul>
                      {agent.assigned_subtasks.map((st, idx) => (
                        <li key={idx}>{st}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {agent.summary && <p className="agent-summary">{agent.summary}</p>}
                {agent.error && <p className="agent-error-text">Note: {agent.error}</p>}
              </article>
            );
          })}
        </div>
      </section>

      <div className="workspace-two-col">
        <section className="card">
          <h3>Reflection &amp; Gap Analysis</h3>
          {!run.reflection ? (
            <p className="muted-loading">Awaiting agent completion for reflection and gap analysis...</p>
          ) : (
            <div className="reflection-box">
              <div className="score-row">
                <span>Completeness Score</span>
                <strong>{run.reflection.completeness_score} / 100</strong>
              </div>
              <div className="progress-bar-track">
                <div
                  className="progress-bar-fill"
                  style={{ width: `${run.reflection.completeness_score}%` }}
                />
              </div>
              <p className="reflection-assessment">{run.reflection.overall_assessment}</p>

              {run.reflection.weak_or_incomplete_findings?.length > 0 && (
                <div className="mini-list">
                  <strong>Weak / Incomplete Findings:</strong>
                  <ul>
                    {run.reflection.weak_or_incomplete_findings.map((item, idx) => (
                      <li key={idx}>{item}</li>
                    ))}
                  </ul>
                </div>
              )}

              {run.reflection.contradictions?.length > 0 && (
                <div className="mini-list">
                  <strong>Contradictions Noted:</strong>
                  <ul>
                    {run.reflection.contradictions.map((item, idx) => (
                      <li key={idx}>{item}</li>
                    ))}
                  </ul>
                </div>
              )}

              {run.gap_analysis && (
                <div className="gap-box">
                  <strong>Gap Analysis Decision:</strong> {run.gap_analysis.decision_reason}
                  {run.gap_analysis.missing_aspects?.length > 0 && (
                    <ul>
                      {run.gap_analysis.missing_aspects.map((gap, idx) => (
                        <li key={idx}>{gap}</li>
                      ))}
                    </ul>
                  )}
                </div>
              )}
            </div>
          )}
        </section>

        <section className="card">
          <h3>SearXNG Web Search Progress ({run.search_logs?.length || 0} queries)</h3>
          {!run.search_logs || run.search_logs.length === 0 ? (
            <p className="muted-loading">No SearXNG queries executed yet...</p>
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Agent</th>
                    <th>Search Query</th>
                    <th>Results</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {run.search_logs.map((log, idx) => (
                    <tr key={idx}>
                      <td>{log.agent}</td>
                      <td>{log.query}</td>
                      <td>{log.result_count}</td>
                      <td>
                        <span className={`status-badge status-${log.status === 'success' ? 'completed' : log.status === 'empty' ? 'running' : 'failed'}`}>
                          {log.status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
