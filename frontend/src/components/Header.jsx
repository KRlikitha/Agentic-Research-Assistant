import React from 'react';

const TABS = [
  { id: 'dashboard', label: 'Dashboard' },
  { id: 'workspace', label: 'Research Workspace' },
  { id: 'results', label: 'Research Results' },
  { id: 'ieee', label: 'IEEE Paper & PDF' },
];

export default function Header({ activeTab, onSelectTab, activeRun, health, onRefreshHealth }) {
  const groqOk = health?.groq_configured;
  const searxOk = health?.searxng_reachable;

  return (
    <header className="app-header no-print">
      <div className="header-inner">
        <div className="brand">
          <div className="brand-badge" aria-hidden="true">AR</div>
          <div>
            <h1 className="brand-title">Agentic Research Assistant</h1>
            <p className="brand-subtitle">
              Multi-Source Knowledge Synthesis Platform &bull; LangGraph + Qwen3.8-27B + SearXNG
            </p>
          </div>
        </div>

        <nav className="main-nav" aria-label="Primary navigation">
          {TABS.map((tab) => {
            const disabled = tab.id !== 'dashboard' && !activeRun;
            return (
              <button
                key={tab.id}
                type="button"
                className={`nav-tab ${activeTab === tab.id ? 'active' : ''}`}
                onClick={() => onSelectTab(tab.id)}
                disabled={disabled}
                title={disabled ? 'Start or select a research run first' : tab.label}
              >
                {tab.label}
                {tab.id === 'workspace' && activeRun?.status === 'running' && (
                  <span className="pulse-dot" aria-label="Running" />
                )}
              </button>
            );
          })}
        </nav>

        <div className="health-strip">
          <button
            type="button"
            className="health-pill-btn"
            onClick={onRefreshHealth}
            title="Click to refresh service connectivity"
          >
            <span className={`status-dot ${groqOk ? 'ok' : 'warn'}`} />
            Groq API: {groqOk ? 'Ready' : 'Key Missing'}
          </button>
          <button
            type="button"
            className="health-pill-btn"
            onClick={onRefreshHealth}
            title={health?.searxng_error || `SearXNG at ${health?.searxng_url || 'localhost:8080'}`}
          >
            <span className={`status-dot ${searxOk ? 'ok' : 'warn'}`} />
            SearXNG: {searxOk ? 'Online' : 'Offline'}
          </button>
        </div>
      </div>
    </header>
  );
}
