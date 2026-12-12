import React from 'react';

export default function ResearchResults({ run, onOpenIeee }) {
  if (!run) {
    return (
      <div className="card">
        <p className="empty-state">No research run selected.</p>
      </div>
    );
  }

  const report = run.synthesized_report;
  const sources = run.sources || [];

  return (
    <div className="results-layout">
      <section className="card report-card">
        <div className="card-header-row">
          <div>
            <span className="eyebrow">Synthesized Research Report</span>
            <h2>{report?.title || run.query}</h2>
          </div>
          {run.ieee_paper && (
            <button type="button" className="btn btn-primary" onClick={onOpenIeee}>
              Preview &amp; Export IEEE Paper (PDF)
            </button>
          )}
        </div>

        {!report ? (
          <p className="muted-loading">
            {run.status === 'failed'
              ? 'Synthesis could not complete because the workflow failed. Inspect errors in the Research Workspace.'
              : 'Report synthesis is still in progress...'}
          </p>
        ) : (
          <div className="report-sections">
            <div className="report-block highlight-block">
              <h3>Executive Summary</h3>
              <p>{report.executive_summary}</p>
            </div>

            {report.key_takeaways?.length > 0 && (
              <div className="report-block">
                <h3>Key Takeaways</h3>
                <ul className="takeaways-list">
                  {report.key_takeaways.map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>
            )}

            <div className="report-block">
              <h3>Introduction</h3>
              <p>{report.introduction}</p>
            </div>
            <div className="report-block">
              <h3>Literature Overview</h3>
              <p>{report.literature_overview}</p>
            </div>
            <div className="report-block">
              <h3>Technical Findings</h3>
              <p>{report.technical_findings}</p>
            </div>
            <div className="report-block">
              <h3>Comparative Analysis</h3>
              <p>{report.comparative_analysis}</p>
            </div>
            <div className="report-block">
              <h3>Challenges and Limitations</h3>
              <p>{report.challenges_and_limitations}</p>
            </div>
            <div className="report-block">
              <h3>Future Directions</h3>
              <p>{report.future_directions}</p>
            </div>
            <div className="report-block">
              <h3>Conclusion</h3>
              <p>{report.conclusion}</p>
            </div>
          </div>
        )}
      </section>

      <aside className="card sources-card">
        <h3>Retrieved Sources ({sources.length})</h3>
        <p className="sources-note">
          All citations [n] in the report and IEEE paper map strictly to these SearXNG-retrieved URLs.
        </p>

        {sources.length === 0 ? (
          <p className="empty-state">No web sources were retrieved for this run.</p>
        ) : (
          <ol className="sources-list">
            {sources.map((src) => (
              <li key={src.id} className="source-item">
                <div className="source-head">
                  <span className="source-id">[{src.id}]</span>
                  <a href={src.url} target="_blank" rel="noopener noreferrer" className="source-title">
                    {src.title}
                  </a>
                </div>
                <div className="source-meta">
                  <span>{src.domain}</span>
                  <span>&bull; Author: {src.author}</span>
                  <span>&bull; Date: {src.published_date}</span>
                </div>
                <div className="source-badges">
                  <span className={`access-pill access-${src.access_status}`}>
                    {src.access_status === 'extracted'
                      ? 'Full Text Extracted'
                      : src.access_status === 'snippet_only'
                      ? 'Snippet Only'
                      : 'Page Inaccessible'}
                  </span>
                  {(src.agent_owners || []).map((ag) => (
                    <span key={ag} className="agent-tag">
                      {ag}
                    </span>
                  ))}
                </div>
                {src.snippet && <p className="source-snippet">{src.snippet}</p>}
              </li>
            ))}
          </ol>
        )}
      </aside>
    </div>
  );
}
