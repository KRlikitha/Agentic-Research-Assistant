import React, { useEffect, useState } from 'react';
import { regenerateIeeePaper, updateIeeePaper } from '../api/client';

export default function IeeePaperView({ run, onRunUpdated }) {
  const ieee = run?.ieee_paper;
  const [isEditing, setIsEditing] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [isRegenerating, setIsRegenerating] = useState(false);
  const [feedback, setFeedback] = useState(null);
  const [draft, setDraft] = useState(null);

  useEffect(() => {
    if (ieee) {
      setDraft({
        paper_title: ieee.paper_title,
        author_details: { ...ieee.author_details },
        abstract: ieee.abstract,
        keywordsText: (ieee.keywords || []).join(', '),
        sections: (ieee.sections || []).map((s) => ({ ...s })),
      });
    }
  }, [ieee]);

  if (!run || !ieee || !draft) {
    return (
      <div className="card">
        <p className="empty-state">
          IEEE paper preview will be available once the research workflow completes IEEE formatting.
        </p>
      </div>
    );
  }

  const handleSave = async () => {
    setIsSaving(true);
    setFeedback(null);
    try {
      const payload = {
        paper_title: draft.paper_title,
        author_details: draft.author_details,
        abstract: draft.abstract,
        keywords: draft.keywordsText
          .split(',')
          .map((k) => k.trim())
          .filter(Boolean),
        sections: draft.sections,
      };
      const updated = await updateIeeePaper(run.run_id, payload);
      onRunUpdated({ ...run, ieee_paper: updated });
      setFeedback({ type: 'success', text: 'IEEE manuscript edits saved and citations verified.' });
      setIsEditing(false);
    } catch (err) {
      setFeedback({ type: 'error', text: err.message });
    } finally {
      setIsSaving(false);
    }
  };

  const handleRegenerate = async () => {
    setIsRegenerating(true);
    setFeedback(null);
    try {
      const regenerated = await regenerateIeeePaper(run.run_id, draft.author_details);
      onRunUpdated({ ...run, ieee_paper: regenerated });
      setFeedback({ type: 'success', text: 'IEEE paper regenerated from synthesized report.' });
    } catch (err) {
      setFeedback({ type: 'error', text: err.message });
    } finally {
      setIsRegenerating(false);
    }
  };

  const handlePrintPdf = () => {
    try {
      window.print();
    } catch (err) {
      setFeedback({
        type: 'error',
        text: `Unable to open browser print dialog for PDF export: ${err.message}`,
      });
    }
  };

  const displayAuthor = isEditing ? draft.author_details : ieee.author_details;
  const displayTitle = isEditing ? draft.paper_title : ieee.paper_title;
  const displayAbstract = isEditing ? draft.abstract : ieee.abstract;
  const displayKeywords = isEditing
    ? draft.keywordsText
        .split(',')
        .map((k) => k.trim())
        .filter(Boolean)
    : ieee.keywords || [];
  const displaySections = isEditing ? draft.sections : ieee.sections || [];

  return (
    <div className="ieee-workspace">
      <div className="card ieee-toolbar no-print">
        <div className="ieee-toolbar-info">
          <h3>IEEE Academic Paper Preview &amp; Editor</h3>
          <p>
            Review, edit author details or manuscript sections, and click <strong>Download as PDF</strong>{' '}
            (uses browser Print &rarr; Save as PDF in native two-column IEEE layout).
          </p>
        </div>
        <div className="ieee-toolbar-actions">
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => setIsEditing((prev) => !prev)}
          >
            {isEditing ? 'Close Editor' : 'Edit Content & Author'}
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={handleRegenerate}
            disabled={isRegenerating}
          >
            {isRegenerating ? 'Regenerating...' : 'Regenerate IEEE Format'}
          </button>
          <button type="button" className="btn btn-primary" onClick={handlePrintPdf}>
            Download as PDF
          </button>
        </div>
      </div>

      {feedback && (
        <div className={`alert ${feedback.type === 'error' ? 'alert-error' : 'alert-success'} no-print`}>
          {feedback.text}
        </div>
      )}

      {ieee.citation_warnings?.length > 0 && (
        <div className="alert alert-warning no-print">
          <strong>Citation &amp; Metadata Integrity Notice:</strong>
          <ul>
            {ieee.citation_warnings.map((w, idx) => (
              <li key={idx}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      <div className={`ieee-split ${isEditing ? 'editing' : ''}`}>
        {isEditing && (
          <section className="card ieee-editor-panel no-print">
            <div className="card-header-row">
              <h4>Edit Manuscript</h4>
              <button type="button" className="btn btn-primary" onClick={handleSave} disabled={isSaving}>
                {isSaving ? 'Saving...' : 'Save Changes'}
              </button>
            </div>

            <div className="editor-fields">
              <label className="input-stack">
                <span>Paper Title</span>
                <input
                  type="text"
                  value={draft.paper_title}
                  onChange={(e) => setDraft({ ...draft, paper_title: e.target.value })}
                />
              </label>

              <div className="author-grid">
                <label className="input-stack">
                  <span>Author Name</span>
                  <input
                    type="text"
                    value={draft.author_details.name}
                    onChange={(e) =>
                      setDraft({
                        ...draft,
                        author_details: { ...draft.author_details, name: e.target.value },
                      })
                    }
                  />
                </label>
                <label className="input-stack">
                  <span>Department</span>
                  <input
                    type="text"
                    value={draft.author_details.department}
                    onChange={(e) =>
                      setDraft({
                        ...draft,
                        author_details: { ...draft.author_details, department: e.target.value },
                      })
                    }
                  />
                </label>
                <label className="input-stack">
                  <span>Institution</span>
                  <input
                    type="text"
                    value={draft.author_details.institution}
                    onChange={(e) =>
                      setDraft({
                        ...draft,
                        author_details: { ...draft.author_details, institution: e.target.value },
                      })
                    }
                  />
                </label>
                <label className="input-stack">
                  <span>City, Country</span>
                  <input
                    type="text"
                    value={draft.author_details.city_country}
                    onChange={(e) =>
                      setDraft({
                        ...draft,
                        author_details: { ...draft.author_details, city_country: e.target.value },
                      })
                    }
                  />
                </label>
                <label className="input-stack">
                  <span>Email</span>
                  <input
                    type="email"
                    value={draft.author_details.email}
                    onChange={(e) =>
                      setDraft({
                        ...draft,
                        author_details: { ...draft.author_details, email: e.target.value },
                      })
                    }
                  />
                </label>
              </div>

              <label className="input-stack">
                <span>Abstract</span>
                <textarea
                  rows={5}
                  value={draft.abstract}
                  onChange={(e) => setDraft({ ...draft, abstract: e.target.value })}
                />
              </label>

              <label className="input-stack">
                <span>Keywords (comma-separated)</span>
                <input
                  type="text"
                  value={draft.keywordsText}
                  onChange={(e) => setDraft({ ...draft, keywordsText: e.target.value })}
                />
              </label>

              {draft.sections.map((sec, idx) => (
                <label key={sec.heading} className="input-stack">
                  <span>{sec.heading}</span>
                  <textarea
                    rows={6}
                    value={sec.content}
                    onChange={(e) => {
                      const nextSections = [...draft.sections];
                      nextSections[idx] = { ...nextSections[idx], content: e.target.value };
                      setDraft({ ...draft, sections: nextSections });
                    }}
                  />
                </label>
              ))}
            </div>
          </section>
        )}

        <div className="ieee-preview-wrapper">
          <article className="ieee-paper-sheet" aria-label="IEEE Academic Paper Preview">
            <header className="ieee-header-block">
              <h1 className="ieee-title">{displayTitle}</h1>
              <div className="ieee-authors">
                <div className="ieee-author-name">{displayAuthor.name}</div>
                <div className="ieee-author-affil">{displayAuthor.department}</div>
                <div className="ieee-author-affil">{displayAuthor.institution}</div>
                <div className="ieee-author-affil">{displayAuthor.city_country}</div>
                <div className="ieee-author-email">{displayAuthor.email}</div>
              </div>
            </header>

            <div className="ieee-two-columns">
              <section className="ieee-abstract-block">
                <p>
                  <strong>
                    <em>Abstract</em>&mdash;
                  </strong>
                  {displayAbstract}
                </p>
                <p className="ieee-keywords">
                  <strong>
                    <em>Index Terms</em>&mdash;
                  </strong>
                  {displayKeywords.join(', ')}.
                </p>
              </section>

              {displaySections.map((sec) => (
                <section key={sec.heading} className="ieee-section">
                  <h2 className="ieee-section-heading">{sec.heading}</h2>
                  {sec.content.split(/\n+/).map((para, pIdx) => (
                    <p key={pIdx} className="ieee-paragraph">
                      {para}
                    </p>
                  ))}

                  {sec.heading.startsWith('V.') && ieee.summary_table && (
                    <figure className="ieee-table-figure">
                      <figcaption className="ieee-table-caption">
                        {ieee.summary_table.caption}
                      </figcaption>
                      <table className="ieee-table">
                        <thead>
                          <tr>
                            {ieee.summary_table.headers.map((h) => (
                              <th key={h}>{h}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {ieee.summary_table.rows.map((row, rIdx) => (
                            <tr key={rIdx}>
                              {row.map((cell, cIdx) => (
                                <td key={cIdx}>{cell}</td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </figure>
                  )}
                </section>
              ))}

              <section className="ieee-section ieee-references-section">
                <h2 className="ieee-section-heading">References</h2>
                {ieee.references && ieee.references.length > 0 ? (
                  <ol className="ieee-references-list">
                    {ieee.references.map((ref, idx) => (
                      <li key={idx}>{ref}</li>
                    ))}
                  </ol>
                ) : (
                  <p className="ieee-paragraph">
                    No external web references were retrieved during this research run.
                  </p>
                )}
              </section>
            </div>
          </article>
        </div>
      </div>
    </div>
  );
}
