import React, { useCallback, useEffect, useState } from 'react';
import { fetchHealth, fetchResearchRun, fetchResearchRuns, startResearchRun } from './api/client';
import Dashboard from './components/Dashboard';
import Header from './components/Header';
import IeeePaperView from './components/IeeePaperView';
import ResearchResults from './components/ResearchResults';
import ResearchWorkspace from './components/ResearchWorkspace';

const HISTORY_STORAGE_KEY = 'agentic_research_history_v1';

function loadCachedHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [activeRun, setActiveRun] = useState(null);
  const [historyRuns, setHistoryRuns] = useState(loadCachedHistory);
  const [health, setHealth] = useState(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState('');

  const refreshHealth = useCallback(async () => {
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch {
      setHealth({
        status: 'unreachable',
        groq_configured: false,
        searxng_reachable: false,
        searxng_error: 'Backend API is unreachable.',
      });
    }
  }, []);

  const refreshHistory = useCallback(async () => {
    try {
      const serverRuns = await fetchResearchRuns();
      setHistoryRuns((prev) => {
        const byId = new Map();
        serverRuns.forEach((r) => byId.set(r.run_id, r));
        prev.forEach((r) => {
          if (!byId.has(r.run_id)) byId.set(r.run_id, r);
        });
        const merged = Array.from(byId.values())
          .sort((a, b) => new Date(b.created_at) - new Date(a.created_at))
          .slice(0, 20);
        try {
          localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(merged));
        } catch {
          // Ignore storage quota errors
        }
        return merged;
      });
    } catch {
      // Keep cached history if backend is temporarily unreachable
    }
  }, []);

  useEffect(() => {
    refreshHealth();
    refreshHistory();
  }, [refreshHealth, refreshHistory]);

  // Poll active run via REST API while queued or running
  useEffect(() => {
    if (!activeRun || !['queued', 'running'].includes(activeRun.status)) {
      return undefined;
    }

    const timerId = setInterval(async () => {
      try {
        const updated = await fetchResearchRun(activeRun.run_id);
        setActiveRun(updated);
        if (['completed', 'failed'].includes(updated.status)) {
          refreshHistory();
        }
      } catch (err) {
        setActiveRun((prev) =>
          prev
            ? {
                ...prev,
                errors: [...(prev.errors || []), `Polling error: ${err.message}`],
              }
            : prev
        );
      }
    }, 1200);

    return () => clearInterval(timerId);
  }, [activeRun?.run_id, activeRun?.status, refreshHistory]);

  const handleStartResearch = async (payload) => {
    setIsSubmitting(true);
    setSubmitError('');
    try {
      const created = await startResearchRun(payload);
      setActiveRun(created);
      setActiveTab('workspace');
      refreshHistory();
    } catch (err) {
      setSubmitError(err.message);
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleSelectRun = async (runId) => {
    setSubmitError('');
    try {
      const run = await fetchResearchRun(runId);
      setActiveRun(run);
      setActiveTab(run.status === 'completed' ? 'results' : 'workspace');
    } catch (err) {
      setSubmitError(`Could not load run ${runId} from backend: ${err.message}`);
    }
  };

  const handleClearHistory = () => {
    try {
      localStorage.removeItem(HISTORY_STORAGE_KEY);
    } catch {
      // Ignore
    }
    setHistoryRuns([]);
    refreshHistory();
  };

  return (
    <div className="app-shell">
      <Header
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        activeRun={activeRun}
        health={health}
        onRefreshHealth={refreshHealth}
      />

      <main className="main-container">
        {activeTab === 'dashboard' && (
          <Dashboard
            onStartResearch={handleStartResearch}
            isSubmitting={isSubmitting}
            submitError={submitError}
            historyRuns={historyRuns}
            onSelectRun={handleSelectRun}
            onClearLocalHistory={handleClearHistory}
            health={health}
          />
        )}

        {activeTab === 'workspace' && (
          <ResearchWorkspace run={activeRun} onNavigateTab={setActiveTab} />
        )}

        {activeTab === 'results' && (
          <ResearchResults run={activeRun} onOpenIeee={() => setActiveTab('ieee')} />
        )}

        {activeTab === 'ieee' && (
          <IeeePaperView
            run={activeRun}
            onRunUpdated={(updatedRun) => {
              setActiveRun(updatedRun);
              refreshHistory();
            }}
          />
        )}
      </main>
    </div>
  );
}
