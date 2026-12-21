import React, { useState } from 'react';
import MarkdownText from './MarkdownText';

const URGENCY_CLS = {
  CRITICAL: 'urgency-critical',
  WARNING: 'urgency-warning',
  ADVISORY: 'urgency-advisory',
  INFO: 'urgency-info',
};

export default function PitWallRadioFeed({ radioLog, isStreamActive }) {
  const [expandedId, setExpandedId] = useState(null);

  if (!radioLog || radioLog.length === 0) {
    return (
      <div className="pw-empty-state">
        <div className="pw-empty-state__title">Radio Channel Quiet</div>
        <p>
          {isStreamActive
            ? 'Proactive race engineer alerts (crossover, tyre cliff, undercut, SC/VSC, corner spikes) will appear here as laps complete.'
            : 'Start a replay from "Select / Start Race" for live proactive radio triggers, or switch to Chat / Strategy / Coaching to inspect a cached race.'}
        </p>
      </div>
    );
  }

  return (
    <div className="pw-radio-feed" aria-live="polite">
      {radioLog.map((entry, idx) => {
        const key = entry.id || `${entry.driver}-${entry.lap}-${idx}`;
        const urgency = (entry.urgency || 'INFO').toUpperCase();
        const urgencyCls = URGENCY_CLS[urgency] || 'urgency-info';
        const isExpanded = expandedId === key;
        const evidence = Array.isArray(entry.evidence_used) ? entry.evidence_used : [];

        return (
          <div key={key} className={`pw-radio-card ${urgencyCls}`}>
            <div className="pw-radio-card__top">
              <div className="pw-radio-card__badges">
                <span className={`pw-urgency-badge ${urgencyCls}`}>{urgency}</span>
                {entry.category && <span className="pw-meta-pill">{entry.category}</span>}
                {entry.driver != null && <span className="pw-meta-pill">#{entry.driver}</span>}
                {entry.lap != null && <span className="pw-meta-pill">L{entry.lap}</span>}
              </div>
              <div className="pw-radio-card__badges">
                {entry.confidence != null && (
                  <span className="pw-conf-text">{Math.round(entry.confidence * 100)}%</span>
                )}
                <span className={`pw-ai-badge ${entry.fallback ? 'is-fallback' : 'is-live'}`}>
                  {entry.fallback ? 'Fallback' : 'Live AI'}
                </span>
              </div>
            </div>

            <div className="pw-radio-card__msg">
              <MarkdownText content={entry.message} />
            </div>

            {(entry.recommended_action || entry.corner_ref || evidence.length > 0) && (
              <div className="pw-radio-card__footer">
                <div className="pw-radio-card__badges">
                  {entry.recommended_action && (
                    <span className="pw-action-pill">{entry.recommended_action}</span>
                  )}
                  {entry.corner_ref && (
                    <span className="pw-meta-pill">{entry.corner_ref}</span>
                  )}
                </div>

                {evidence.length > 0 && (
                  <button
                    type="button"
                    className="pw-link-btn"
                    onClick={() => setExpandedId(isExpanded ? null : key)}
                  >
                    {isExpanded ? 'Hide evidence' : `Evidence (${evidence.length})`}
                  </button>
                )}
              </div>
            )}

            {isExpanded && evidence.length > 0 && (
              <div className="pw-evidence-chips">
                {evidence.map((ev) => (
                  <span key={ev} className="pw-evidence-chip">{ev}</span>
                ))}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
