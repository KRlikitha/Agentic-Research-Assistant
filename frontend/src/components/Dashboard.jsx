import React, { useState } from 'react';

const SAMPLE_QUERIES = [
  'Federated Learning in Healthcare Diagnostics: Privacy-Preserving Architectures and Clinical Challenges',
  'Post-Quantum Cryptography Migration Strategies for Enterprise Cloud Infrastructure',
  'Retrieval-Augmented Generation vs Fine-Tuning for Domain-Specific Enterprise Question Answering',
];

export default function Dashboard({
  onStartResearch,
  isSubmitting,
  submitError,
  historyRuns,
  onSelectRun,
  onClearLocalHistory,
  health,
}) {
  const [query, setQuery] = useState('');
  const [maxIterations, setMaxIterations] = useState(2);
  const [showAuthorOptions, setShowAuthorOptions] = useState(false);
  const [authorDetails, setAuthorDetails] = useState({
    name: 'Research Author',
    department: 'Department of Computer Science and Engineering',
    institution: 'University / Research Institute',
    city_country: 'City, Country',
    email: 'author@institution.edu',
  });

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!query.trim()) return;
    onStartResearch({
      query: query.trim(),
      max_iterations: Number(maxIterations),
      author_details: authorDetails,
    });
  };

  return (
    <div className="dashboard-grid">
      <section className="hero-card card">
        <div className="hero-badge">Final-Year Major Project &bull; Automated Academic Research</div>
        <h2 className="hero-title">
          Intelligent Multi-Source Knowledge Synthesis &amp; IEEE Paper Generation
        </h2>
        <p className="hero-desc">
          Enter any complex research question or topic. Our LangGraph multi-agent pipeline decomposes your
          query into targeted subtasks, dispatches four specialized AI agents powered by{' '}
          <strong>Qwen3.8-27B (Groq)</strong>, retrieves live web evidence via <strong>SearXNG</strong>,
          performs iterative reflection and gap analysis, and produces a citation-verified{' '}
          <strong>IEEE academic paper</strong> ready for editing and PDF export.
        </p>

        {health && (!health.groq_configured || !health.searxng_reachable) && (
          <div className="alert alert-warning">
            <strong>Integration Setup Notice:</strong>
            <ul>
              {!health.groq_configured && (
                <li>
                  <strong>GROQ_API_KEY</strong> is not configured in <code>.env</code>. Add your Groq key
                  before running research.
                </li>
              )}
              {!health.searxng_reachable && (
                <li>
                  <strong>SearXNG</strong> is not reachable at <code>{health.searxng_url}</code> (
                  {health.searxng_error || 'connection refused'}). Start SearXNG via Docker Compose or update{' '}
                  <code>SEARXNG_URL</code> in <code>.env</code>.
                </li>
              )}
            </ul>
          </div>
        )}

        <form className="query-form" onSubmit={handleSubmit}>
          <label htmlFor="research-query-input" className="field-label">
            Research Topic or Question
          </label>
          <textarea
            id="research-query-input"
            className="query-textarea"
            rows={3}
            placeholder="e.g., Evaluate edge-cloud collaborative inference frameworks for autonomous IoT systems..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            required
          />

          <div className="sample-queries">
            <span className="sample-label">Try an example:</span>
            {SAMPLE_QUERIES.map((sample) => (
              <button
                key={sample}
                type="button"
                className="sample-chip"
                onClick={() => setQuery(sample)}
              >
                {sample.length > 64 ? `${sample.slice(0, 64)}...` : sample}
              </button>
            ))}
          </div>

          <div className="form-controls-row">
            <div className="control-group">
              <label htmlFor="max-iterations" className="field-label-inline">
                Max Reflection Loops
              </label>
              <select
                id="max-iterations"
                className="select-input"
                value={maxIterations}
                onChange={(e) => setMaxIterations(e.target.value)}
              >
                <option value={1}>1 Pass (Fast)</option>
                <option value={2}>2 Iterations (Recommended)</option>
                <option value={3}>3 Iterations (Deep)</option>
              </select>
            </div>

            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => setShowAuthorOptions((prev) => !prev)}
            >
              {showAuthorOptions ? 'Hide IEEE Author Defaults' : 'Configure IEEE Author Details'}
            </button>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={isSubmitting || query.trim().length < 5}
            >
              {isSubmitting ? 'Starting Workflow...' : 'Start Research'}
            </button>
          </div>

          {showAuthorOptions && (
            <div className="author-fieldset">
              <div className="author-grid">
                <label className="input-stack">
                  <span>Author Name</span>
                  <input
                    type="text"
                    value={authorDetails.name}
                    onChange={(e) => setAuthorDetails({ ...authorDetails, name: e.target.value })}
                  />
                </label>
                <label className="input-stack">
                  <span>Department</span>
                  <input
                    type="text"
                    value={authorDetails.department}
                    onChange={(e) => setAuthorDetails({ ...authorDetails, department: e.target.value })}
                  />
                </label>
                <label className="input-stack">
                  <span>Institution</span>
                  <input
                    type="text"
                    value={authorDetails.institution}
                    onChange={(e) => setAuthorDetails({ ...authorDetails, institution: e.target.value })}
                  />
                </label>
                <label className="input-stack">
                  <span>City, Country</span>
                  <input
                    type="text"
                    value={authorDetails.city_country}
                    onChange={(e) => setAuthorDetails({ ...authorDetails, city_country: e.target.value })}
                  />
                </label>
                <label className="input-stack">
                  <span>Email</span>
                  <input
                    type="email"
                    value={authorDetails.email}
                    onChange={(e) => setAuthorDetails({ ...authorDetails, email: e.target.value })}
                  />
                </label>
              </div>
            </div>
          )}

          {submitError && (
            <div className="alert alert-error" role="alert">
              <strong>Unable to start research:</strong> {submitError}
            </div>
          )}
        </form>
      </section>

      <section className="card architecture-card">
        <h3>Multi-Agent System Architecture</h3>
        <div className="arch-steps">
          <div className="arch-item">
            <span className="arch-num">01</span>
            <div>
              <strong>Research Planner</strong>
              <p>Decomposes complex topics into structured subtasks across specialized domains.</p>
            </div>
          </div>
          <div className="arch-item">
            <span className="arch-num">02</span>
            <div>
              <strong>4 Specialized Agents</strong>
              <p>Background, Literature, Technical, and Analysis agents execute concurrently in LangGraph.</p>
            </div>
          </div>
          <div className="arch-item">
            <span className="arch-num">03</span>
            <div>
              <strong>SearXNG + Reflection + Gap Loop</strong>
              <p>Retrieves verifiable web sources, checks contradictions, and re-queries critical gaps.</p>
            </div>
          </div>
          <div className="arch-item">
            <span className="arch-num">04</span>
            <div>
              <strong>Synthesis &amp; IEEE PDF</strong>
              <p>Compiles verified citations into an editable two-column IEEE academic manuscript.</p>
            </div>
          </div>
        </div>
      </section>

      <section className="card history-card">
        <div className="card-header-row">
          <h3>Recent Research History</h3>
          {historyRuns.length > 0 && (
            <button type="button" className="btn-link" onClick={onClearLocalHistory}>
              Clear Cached History
            </button>
          )}
        </div>

        {historyRuns.length === 0 ? (
          <p className="empty-state">
            No research runs yet. Submit a topic above to launch the multi-agent pipeline.
          </p>
        ) : (
          <div className="history-list">
            {historyRuns.map((item) => (
              <button
                key={item.run_id}
                type="button"
                className="history-item"
                onClick={() => onSelectRun(item.run_id)}
              >
                <div className="history-item-top">
                  <span className={`status-badge status-${item.status}`}>{item.status}</span>
                  <span className="history-meta">
                    {item.sources_count ?? 0} sources &bull; {new Date(item.created_at).toLocaleString()}
                  </span>
                </div>
                <div className="history-query">{item.paper_title || item.query}</div>
              </button>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
