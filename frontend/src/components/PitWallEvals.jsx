import React, { useState, useEffect } from 'react';
import MarkdownText from './MarkdownText';

export default function PitWallEvals({
  cachedReplays,
  defaultReplayFile,
  defaultDriver,
  modelMetrics,
  evalRuns,
  evalsLoading,
  onRefreshEvals,
  validateResult,
  validating,
  validateError,
  onRunValidation,
  debriefResult,
  debriefing,
  debriefError,
  onRunDebrief,
  onSearchRag,
}) {
  const [replayFile, setReplayFile] = useState(
    defaultReplayFile || '2024_british_grand_prix_r.jsonl.gz'
  );
  const [driver, setDriver] = useState(defaultDriver || 44);
  const [startLap, setStartLap] = useState(5);
  const [endLap, setEndLap] = useState('');
  const [stepLaps, setStepLaps] = useState(2);

  const [ragQuery, setRagQuery] = useState('');
  const [ragResult, setRagResult] = useState(null);
  const [ragLoading, setRagLoading] = useState(false);
  const [ragError, setRagError] = useState(null);

  useEffect(() => {
    if (defaultReplayFile) setReplayFile(defaultReplayFile);
  }, [defaultReplayFile]);

  useEffect(() => {
    if (defaultDriver) setDriver(defaultDriver);
  }, [defaultDriver]);

  async function handleRagSearch(e) {
    e.preventDefault();
    if (!ragQuery.trim() || ragLoading) return;
    setRagLoading(true);
    setRagError(null);
    try {
      const data = await onSearchRag(ragQuery, 3);
      setRagResult(data);
    } catch (err) {
      setRagError(err.message || 'RAG search failed');
    } finally {
      setRagLoading(false);
    }
  }

  const stintLive = modelMetrics?.stint_group_cv?.live_xgb;
  const loroLive = modelMetrics?.loro_cv?.live_xgb;
  const qMetrics = modelMetrics?.quantile_metrics;
  const cliffMetrics = modelMetrics?.cliff_metrics;

  const debriefText =
    debriefResult?.debrief ||
    debriefResult?.summary ||
    debriefResult?.message ||
    (debriefResult ? JSON.stringify(debriefResult, null, 2) : null);

  return (
    <div className="pw-scroll-pane">
      {/* Promoted Cloud Model Scorecard */}
      <div className="pw-card">
        <div className="pw-row-between">
          <div>
            <div className="pw-card__eyebrow">PRODUCTION XGBOOST MODEL</div>
            <div className="pw-model-ver">{modelMetrics?.version || 'v_20261219_145842'}</div>
          </div>
          <span className="pw-rule-pill is-ok">
            {modelMetrics?.per_circuit_positive_r2_count ?? 26}/{modelMetrics?.per_circuit_total_count ?? 26} +R²
          </span>
        </div>

        <div className="pw-stat-grid-3">
          <div className="pw-stat-box">
            <span className="pw-stat-box__label">STINT CV</span>
            <span className="pw-stat-box__val">{stintLive?.mae_s != null ? `${stintLive.mae_s.toFixed(3)}s` : '—'}</span>
            <span className="pw-stat-box__sub">R² {stintLive?.r2?.toFixed(3) ?? '—'}</span>
          </div>
          <div className="pw-stat-box">
            <span className="pw-stat-box__label">LORO CV</span>
            <span className="pw-stat-box__val">{loroLive?.mae_s != null ? `${loroLive.mae_s.toFixed(3)}s` : '—'}</span>
            <span className="pw-stat-box__sub">R² {loroLive?.r2?.toFixed(3) ?? '—'}</span>
          </div>
          <div className="pw-stat-box">
            <span className="pw-stat-box__label">80% COV / AUC</span>
            <span className="pw-stat-box__val">
              {qMetrics?.interval_80_coverage != null ? `${(qMetrics.interval_80_coverage * 100).toFixed(1)}%` : '—'}
            </span>
            <span className="pw-stat-box__sub">AUC {cliffMetrics?.roc_auc?.toFixed(3) ?? '—'}</span>
          </div>
        </div>
      </div>

      {/* Causal Backtest & Debrief Controls */}
      <div className="pw-card">
        <div className="pw-card__eyebrow">CAUSAL BACKTEST &amp; POST-RACE DEBRIEF</div>

        <div className="pw-eval-form">
          <select
            className="pw-context-select"
            value={replayFile}
            onChange={(e) => setReplayFile(e.target.value)}
          >
            {(cachedReplays.length > 0
              ? cachedReplays
              : [{ file: replayFile, year: 2024, track: 'British Grand Prix' }]
            ).map((r) => (
              <option key={r.file} value={r.file}>
                {r.year} {r.track} ({r.file})
              </option>
            ))}
          </select>

          <div className="pw-eval-inputs">
            <label className="pw-context-mini">
              <span>DRV</span>
              <input
                type="number"
                min="1"
                max="99"
                value={driver}
                onChange={(e) => setDriver(Number(e.target.value) || 44)}
              />
            </label>
            <label className="pw-context-mini">
              <span>START</span>
              <input
                type="number"
                min="1"
                max="75"
                value={startLap}
                onChange={(e) => setStartLap(Number(e.target.value) || 5)}
              />
            </label>
            <label className="pw-context-mini">
              <span>END</span>
              <input
                type="number"
                min="1"
                max="78"
                placeholder="max"
                value={endLap}
                onChange={(e) => setEndLap(e.target.value)}
              />
            </label>
            <label className="pw-context-mini">
              <span>STEP</span>
              <input
                type="number"
                min="1"
                max="10"
                value={stepLaps}
                onChange={(e) => setStepLaps(Number(e.target.value) || 2)}
              />
            </label>
          </div>

          <div className="pw-eval-actions">
            <button
              type="button"
              className="ctrl-btn ctrl-btn--primary"
              disabled={validating || debriefing}
              onClick={() => onRunValidation({ replayFile, driver, startLap, endLap, stepLaps })}
            >
              {validating ? 'Running Backtest…' : '▶ Run Causal Backtest'}
            </button>
            <button
              type="button"
              className="ctrl-btn"
              disabled={validating || debriefing}
              onClick={() => onRunDebrief({ replayFile, driver })}
            >
              {debriefing ? 'Indexing Debrief…' : '📝 Generate Debrief → RAG'}
            </button>
          </div>
          {(validating || debriefing) && (
            <div className="pw-hint-text">
              <span className="pw-spinner" /> Running on Cloud Run CPU (~20–35s)…
            </div>
          )}
        </div>

        {validateError && <div className="launcher-error">{validateError}</div>}
        {debriefError && <div className="launcher-error">{debriefError}</div>}

        {validateResult && (
          <div className="pw-eval-result">
            <div className="pw-row-between">
              <span className="pw-card__eyebrow">BACKTEST RESULT ({validateResult.session_id || replayFile})</span>
              <span className="pw-meta-pill">{validateResult.laps_evaluated ?? '—'} laps</span>
            </div>
            <div className="pw-stat-grid-3">
              <div className="pw-stat-box">
                <span className="pw-stat-box__label">ML DEG MAE</span>
                <span className="pw-stat-box__val">
                  {validateResult.metrics?.ml_deg_mae_s != null ? `${validateResult.metrics.ml_deg_mae_s.toFixed(3)}s` : '—'}
                </span>
              </div>
              <div className="pw-stat-box">
                <span className="pw-stat-box__label">PIT MAE</span>
                <span className="pw-stat-box__val">
                  {validateResult.metrics?.pit_timing_mae_laps != null ? `${validateResult.metrics.pit_timing_mae_laps.toFixed(1)}L` : '—'}
                </span>
              </div>
              <div className="pw-stat-box">
                <span className="pw-stat-box__label">COMP MATCH</span>
                <span className="pw-stat-box__val">
                  {validateResult.metrics?.compound_match_rate != null ? `${Math.round(validateResult.metrics.compound_match_rate * 100)}%` : '—'}
                </span>
              </div>
            </div>
          </div>
        )}

        {debriefText && (
          <div className="pw-eval-result">
            <div className="pw-row-between">
              <span className="pw-card__eyebrow">POST-RACE DEBRIEF</span>
              {debriefResult?.indexed_to_rag !== false && (
                <span className="pw-rule-pill is-ok">Indexed to RAG</span>
              )}
            </div>
            <MarkdownText content={debriefText} />
          </div>
        )}
      </div>

      {/* Historical Evals from Firestore */}
      <div className="pw-card">
        <div className="pw-row-between">
          <span className="pw-card__eyebrow">HISTORICAL EVAL RUNS ({evalRuns.length})</span>
          <button type="button" className="pw-mini-btn" onClick={onRefreshEvals} disabled={evalsLoading}>
            {evalsLoading ? 'Loading…' : '↻ Refresh'}
          </button>
        </div>

        {evalRuns.length === 0 ? (
          <div className="pw-hint-text">No eval runs recorded yet.</div>
        ) : (
          <div className="pw-eval-history">
            {evalRuns.map((run) => (
              <div key={run.eval_id} className="pw-eval-row">
                <div className="pw-row-between">
                  <strong>{run.session_id} · #{run.driver}</strong>
                  <span className="pw-meta-pill">{run.model_version}</span>
                </div>
                <div className="pw-eval-row__metrics">
                  <span>Deg MAE: {run.metrics?.ml_deg_mae_s != null ? `${run.metrics.ml_deg_mae_s.toFixed(3)}s` : '—'}</span>
                  <span>Pit Err: {run.metrics?.pit_timing_mae_laps != null ? `${run.metrics.pit_timing_mae_laps.toFixed(1)}L` : '—'}</span>
                  <span>Laps: {run.laps_evaluated ?? '—'}</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Firestore Vector RAG Inspector */}
      <div className="pw-card">
        <div className="pw-card__eyebrow">FIRESTORE VECTOR RAG LOOKUP</div>
        <form className="pw-rag-form" onSubmit={handleRagSearch}>
          <input
            type="text"
            className="pw-chat__input"
            placeholder="e.g. two compound dry race rule"
            value={ragQuery}
            onChange={(e) => setRagQuery(e.target.value)}
          />
          <button type="submit" className="ctrl-btn" disabled={ragLoading || !ragQuery.trim()}>
            {ragLoading ? '…' : 'Search'}
          </button>
        </form>
        {ragError && <div className="launcher-error">{ragError}</div>}
        {ragResult?.results && (
          <div className="pw-rag-results">
            <div className="pw-hint-text">
              {ragResult.backend} · {ragResult.latency_ms}ms · {ragResult.results.length} hits
            </div>
            {ragResult.results.map((r, i) => (
              <div key={`${r.source}-${i}`} className="pw-rag-hit">
                <div className="pw-row-between">
                  <strong>{r.section || r.doc_title}</strong>
                  <span className="pw-meta-pill">{r.score?.toFixed(3)}</span>
                </div>
                <div className="pw-hint-text">{r.source}</div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
