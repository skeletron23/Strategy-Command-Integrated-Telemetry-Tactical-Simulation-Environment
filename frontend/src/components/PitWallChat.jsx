import React, { useState, useRef, useEffect } from 'react';
import MarkdownText from './MarkdownText';

const QUICK_PROMPTS = [
  'Should we box this lap or stay out?',
  'What is our tyre cliff risk?',
  'Where am I losing time vs ref?',
  'Check wet crossover conditions.',
];

export default function PitWallChat({
  messages,
  loading,
  error,
  onSend,
  driver,
  driverAbbr,
  lap,
  sessionLabel,
}) {
  const [input, setInput] = useState('');
  const [expandedEvidence, setExpandedEvidence] = useState({});
  const scrollRef = useRef(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, loading]);

  function handleSubmit(e) {
    e.preventDefault();
    if (!input.trim() || loading) return;
    onSend(input);
    setInput('');
  }

  function toggleEvidence(id) {
    setExpandedEvidence((prev) => ({ ...prev, [id]: !prev[id] }));
  }

  return (
    <div className="pw-chat">
      <div className="pw-chat__context">
        <span>
          Thread: <strong>#{driver ?? '—'}{driverAbbr ? ` ${driverAbbr}` : ''}</strong>
          {lap ? ` · L${lap}` : ''}
        </span>
        {sessionLabel && <span className="pw-chat__session">{sessionLabel}</span>}
      </div>

      <div className="pw-chat__prompts">
        {QUICK_PROMPTS.map((q) => (
          <button
            key={q}
            type="button"
            className="pw-prompt-chip"
            disabled={loading}
            onClick={() => onSend(q)}
          >
            {q}
          </button>
        ))}
      </div>

      <div className="pw-chat__messages" ref={scrollRef}>
        {messages.length === 0 ? (
          <div className="pw-empty-state">
            <div className="pw-empty-state__title">Ask Your Race Engineer</div>
            <p>
              Grounded in live telemetry, XGBoost tyre degradation, pit optimizer,
              corner coaching, and FIA Sporting Regulations RAG.
            </p>
          </div>
        ) : (
          messages.map((msg) => {
            if (msg.role === 'user') {
              return (
                <div key={msg.id} className="pw-chat-bubble is-user">
                  <div className="pw-chat-bubble__meta">YOU</div>
                  <div className="pw-chat-bubble__text">{msg.message}</div>
                </div>
              );
            }

            const evidence = Array.isArray(msg.evidence_used) ? msg.evidence_used : [];
            const isOpen = Boolean(expandedEvidence[msg.id]);

            return (
              <div key={msg.id} className="pw-chat-bubble is-ai">
                <div className="pw-chat-bubble__header">
                  <div className="pw-radio-card__badges">
                    <span className="pw-chat-bubble__meta">RACE ENGINEER</span>
                    {msg.recommended_action && (
                      <span className="pw-action-pill">{msg.recommended_action}</span>
                    )}
                  </div>
                  <div className="pw-radio-card__badges">
                    {msg.confidence != null && (
                      <span className="pw-conf-text">{Math.round(msg.confidence * 100)}%</span>
                    )}
                    <span className={`pw-ai-badge ${msg.fallback ? 'is-fallback' : 'is-live'}`}>
                      {msg.fallback ? 'Fallback' : 'Live AI'}
                    </span>
                  </div>
                </div>

                <MarkdownText content={msg.message} />

                {evidence.length > 0 && (
                  <div className="pw-chat-bubble__footer">
                    <button
                      type="button"
                      className="pw-link-btn"
                      onClick={() => toggleEvidence(msg.id)}
                    >
                      {isOpen ? 'Hide evidence' : `Evidence (${evidence.length})`}
                    </button>
                    {isOpen && (
                      <div className="pw-evidence-chips">
                        {evidence.map((ev) => (
                          <span key={ev} className="pw-evidence-chip">{ev}</span>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })
        )}

        {loading && (
          <div className="pw-chat-bubble is-ai is-loading">
            <span className="pw-spinner" /> Querying telemetry, XGBoost &amp; FIA RAG…
          </div>
        )}
      </div>

      {error && <div className="launcher-error">{error}</div>}

      <form className="pw-chat__form" onSubmit={handleSubmit}>
        <input
          type="text"
          className="pw-chat__input"
          placeholder="Ask strategy, tyres, weather, or corner pace…"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={loading}
        />
        <button
          type="submit"
          className="ctrl-btn ctrl-btn--primary"
          disabled={loading || !input.trim()}
        >
          Send
        </button>
      </form>
    </div>
  );
}
