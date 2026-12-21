import React, { useState, useMemo } from 'react';

function DegCurveChart({ curve, cliffLap, pitWindow, currentLap }) {
  if (!Array.isArray(curve) || curve.length < 2) {
    return <div className="pw-chart-empty">No forward degradation curve available.</div>;
  }

  const width = 340;
  const height = 136;
  const pad = { top: 14, right: 12, bottom: 24, left: 32 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const laps = curve.map((pt) => pt.lap);
  const minLap = Math.min(...laps);
  const maxLap = Math.max(...laps);
  const lapSpan = Math.max(1, maxLap - minLap);

  const vals = curve.flatMap((pt) => [pt.p10_s ?? 0, pt.p50_s ?? 0, pt.p90_s ?? 0]);
  const minVal = Math.min(0, ...vals);
  const maxVal = Math.max(1.5, ...vals) * 1.08;
  const valSpan = Math.max(0.5, maxVal - minVal);

  const xOf = (l) => pad.left + ((l - minLap) / lapSpan) * plotW;
  const yOf = (v) => pad.top + (1 - (v - minVal) / valSpan) * plotH;

  const p50Points = curve.map((pt) => `${xOf(pt.lap).toFixed(1)},${yOf(pt.p50_s ?? 0).toFixed(1)}`).join(' ');
  const bandPoints = [
    ...curve.map((pt) => `${xOf(pt.lap).toFixed(1)},${yOf(pt.p90_s ?? pt.p50_s ?? 0).toFixed(1)}`),
    ...curve.slice().reverse().map((pt) => `${xOf(pt.lap).toFixed(1)},${yOf(pt.p10_s ?? pt.p50_s ?? 0).toFixed(1)}`),
  ].join(' ');

  const winStart = Array.isArray(pitWindow) && pitWindow.length >= 3 ? pitWindow[0] : null;
  const winOpt = Array.isArray(pitWindow) && pitWindow.length >= 3 ? pitWindow[1] : null;
  const winEnd = Array.isArray(pitWindow) && pitWindow.length >= 3 ? pitWindow[2] : null;

  const winX1 = winStart != null ? Math.max(pad.left, Math.min(pad.left + plotW, xOf(winStart))) : null;
  const winX2 = winEnd != null ? Math.max(pad.left, Math.min(pad.left + plotW, xOf(winEnd))) : null;
  const cliffInRange = cliffLap != null && cliffLap >= minLap && cliffLap <= maxLap;

  return (
    <div className="pw-chart-wrap">
      <svg viewBox={`0 0 ${width} ${height}`} className="pw-deg-svg" role="img" aria-label="P10 P50 P90 tyre degradation curve">
        {/* Horizontal gridlines */}
        {[0, 0.5, 1].map((frac) => {
          const val = minVal + frac * valSpan;
          const y = yOf(val);
          return (
            <g key={frac}>
              <line x1={pad.left} y1={y} x2={pad.left + plotW} y2={y} stroke="rgba(255,255,255,0.07)" strokeWidth="1" />
              <text x={pad.left - 4} y={y + 3} textAnchor="end" fill="#8b949e" fontSize="8" fontFamily="var(--font-mono)">
                {val.toFixed(1)}s
              </text>
            </g>
          );
        })}

        {/* Pit Window Shaded Band */}
        {winX1 != null && winX2 != null && winX2 >= winX1 && (
          <rect
            x={winX1}
            y={pad.top}
            width={Math.max(4, winX2 - winX1)}
            height={plotH}
            fill="rgba(0, 230, 118, 0.12)"
            stroke="rgba(0, 230, 118, 0.35)"
            strokeDasharray="2 2"
            strokeWidth="1"
          />
        )}

        {/* P10-P90 uncertainty band */}
        <polygon points={bandPoints} fill="rgba(0, 212, 255, 0.16)" />

        {/* Optimal pit lap line */}
        {winOpt != null && winOpt >= minLap && winOpt <= maxLap && (
          <line
            x1={xOf(winOpt)}
            y1={pad.top}
            x2={xOf(winOpt)}
            y2={pad.top + plotH}
            stroke="#00e676"
            strokeWidth="1.2"
            strokeDasharray="3 2"
          />
        )}

        {/* Cliff lap marker */}
        {cliffInRange && (
          <g>
            <line
              x1={xOf(cliffLap)}
              y1={pad.top}
              x2={xOf(cliffLap)}
              y2={pad.top + plotH}
              stroke="#ff5252"
              strokeWidth="1.5"
              strokeDasharray="3 2"
            />
            <text
              x={Math.min(pad.left + plotW - 18, xOf(cliffLap) + 3)}
              y={pad.top + 9}
              fill="#ff6b6b"
              fontSize="8"
              fontWeight="700"
              fontFamily="var(--font-mono)"
            >
              CLIFF L{cliffLap}
            </text>
          </g>
        )}

        {/* P50 curve */}
        <polyline
          fill="none"
          stroke="#00d4ff"
          strokeWidth="2"
          strokeLinejoin="round"
          points={p50Points}
        />

        {/* Current lap dot */}
        {currentLap != null && curve[0] && (
          <circle
            cx={xOf(curve[0].lap)}
            cy={yOf(curve[0].p50_s ?? 0)}
            r="3.2"
            fill="#00d4ff"
            stroke="#0a0a0f"
            strokeWidth="1.2"
          />
        )}

        {/* X axis labels */}
        <text x={pad.left} y={height - 6} textAnchor="start" fill="#8b949e" fontSize="8" fontFamily="var(--font-mono)">
          L{minLap}
        </text>
        <text x={pad.left + plotW / 2} y={height - 6} textAnchor="middle" fill="#8b949e" fontSize="8" fontFamily="var(--font-mono)">
          L{Math.round((minLap + maxLap) / 2)}
        </text>
        <text x={pad.left + plotW} y={height - 6} textAnchor="end" fill="#8b949e" fontSize="8" fontFamily="var(--font-mono)">
          L{maxLap}
        </text>
      </svg>

      <div className="pw-chart-legend">
        <span><i style={{ background: '#00d4ff' }} /> P50 + P10/P90</span>
        <span><i style={{ background: '#00e676' }} /> Pit Window</span>
        <span><i style={{ background: '#ff5252' }} /> Cliff Est</span>
      </div>
    </div>
  );
}

export default function PitWallStrategy({ briefing, loading, error, onRefresh }) {
  const [selectedCompound, setSelectedCompound] = useState('ALL');
  const [selectedOptionIdx, setSelectedOptionIdx] = useState(0);

  const tyres = briefing?.tyres;
  const strategy = briefing?.strategy;
  const rawOptions = Array.isArray(strategy?.options_compared) ? strategy.options_compared : null;

  const options = useMemo(() => {
    const raw = rawOptions || [];
    if (selectedCompound === 'ALL') return raw;
    return raw.filter((o) => (o.compound || '').toUpperCase() === selectedCompound);
  }, [rawOptions, selectedCompound]);

  const availableCompounds = useMemo(() => {
    const raw = rawOptions || [];
    const set = new Set(raw.map((o) => (o.compound || '').toUpperCase()).filter(Boolean));
    return ['ALL', ...Array.from(set)];
  }, [rawOptions]);

  if (!briefing && loading) {
    return (
      <div className="pw-empty-state">
        <span className="pw-spinner" /> Loading ML tyre &amp; strategy briefing…
      </div>
    );
  }

  if (!briefing && error) {
    return (
      <div className="pw-section">
        <div className="launcher-error">{error}</div>
        <button type="button" className="ctrl-btn" onClick={onRefresh}>Retry</button>
      </div>
    );
  }

  if (!tyres && !strategy) {
    return (
      <div className="pw-empty-state">
        <div className="pw-empty-state__title">No Strategy Data Yet</div>
        <p>Select a driver or start a replay to compute XGBoost tyre degradation and pit windows.</p>
      </div>
    );
  }

  const healthPct = tyres?.tyre_health_pct ?? null;
  const healthColor =
    healthPct == null ? 'var(--cyan)' : healthPct < 30 ? '#ff5252' : healthPct < 55 ? 'var(--amber)' : 'var(--green)';
  const cliffProbPct = tyres?.cliff_probability_next_2l != null ? Math.round(tyres.cliff_probability_next_2l * 100) : null;

  const crossover = strategy?.crossover;
  const isWetCrossover = crossover?.signal && crossover.signal !== 'DRY_STABLE';
  const undercut = strategy?.undercut_opportunity;

  const pitWindow = Array.isArray(strategy?.pit_window) && strategy.pit_window.length >= 3
    ? strategy.pit_window
    : null;

  return (
    <div className="pw-scroll-pane">
      {/* Header action bar */}
      <div className="pw-row-between">
        <span className="pw-section-label">
          {briefing?.driver?.abbreviation || `#${briefing?.driver?.driver ?? '—'}`} · L{briefing?.current_lap ?? '—'}/{briefing?.total_laps || '—'}
        </span>
        <button type="button" className="pw-mini-btn" onClick={onRefresh} disabled={loading}>
          {loading ? 'Syncing…' : '↻ Refresh'}
        </button>
      </div>

      {error && <div className="launcher-error">{error}</div>}

      {/* Crossover Weather Banner */}
      {crossover && (
        <div className={`pw-banner ${isWetCrossover ? 'is-alert' : 'is-stable'}`}>
          <div className="pw-row-between">
            <span className="pw-banner__title">
              {isWetCrossover ? '🌧 ' : '☀ '}
              {crossover.signal}
            </span>
            {crossover.slowdown_vs_dry_s != null && (
              <span className="pw-meta-pill">
                {crossover.slowdown_vs_dry_s >= 0 ? '+' : ''}
                {crossover.slowdown_vs_dry_s.toFixed(1)}s vs dry
              </span>
            )}
          </div>
          {crossover.reason && <div className="pw-banner__sub">{crossover.reason}</div>}
          <div className="pw-banner__stats">
            <span>Slicks: {crossover.live_slick_cars ?? 0}</span>
            <span>Inters: {crossover.live_inter_cars ?? 0}</span>
            {crossover.recent_dry_median_s != null && <span>Dry Med: {crossover.recent_dry_median_s}s</span>}
            {crossover.recent_inter_median_s != null && <span>Inter Med: {crossover.recent_inter_median_s}s</span>}
          </div>
        </div>
      )}

      {/* Strategy Call Card */}
      {strategy && (
        <div className={`pw-card ${strategy.box_this_lap ? 'pw-card--urgent' : ''}`}>
          <div className="pw-row-between">
            <div>
              <div className="pw-card__eyebrow">RECOMMENDED CALL</div>
              <div className="pw-call-title">{strategy.recommended_action}</div>
            </div>
            <div className="pw-call-badges">
              {strategy.target_compound && (
                <span className="pw-action-pill">{strategy.target_compound}</span>
              )}
              <span className={`pw-rule-pill ${strategy.two_compound_rule_satisfied ? 'is-ok' : 'is-warn'}`}>
                {strategy.two_compound_rule_satisfied ? '2-Comp OK' : 'Need 2nd Comp'}
              </span>
            </div>
          </div>

          {strategy.reason && <p className="pw-card__desc">{strategy.reason}</p>}

          <div className="pw-stat-grid-3">
            <div className="pw-stat-box">
              <span className="pw-stat-box__label">PIT WINDOW</span>
              <span className="pw-stat-box__val">
                {pitWindow ? `L${pitWindow[0]}–L${pitWindow[2]}` : '—'}
              </span>
              {strategy.optimal_pit_lap != null && (
                <span className="pw-stat-box__sub">Opt L{strategy.optimal_pit_lap}</span>
              )}
            </div>
            <div className="pw-stat-box">
              <span className="pw-stat-box__label">REJOIN EST</span>
              <span className="pw-stat-box__val">
                {strategy.rejoin_position_est != null ? `P${strategy.rejoin_position_est}` : '—'}
              </span>
              {strategy.pit_loss_s != null && (
                <span className="pw-stat-box__sub">Loss {strategy.pit_loss_s}s</span>
              )}
            </div>
            <div className="pw-stat-box">
              <span className="pw-stat-box__label">TYRE HEALTH</span>
              <span className="pw-stat-box__val" style={{ color: healthColor }}>
                {healthPct != null ? `${healthPct.toFixed(0)}%` : '—'}
              </span>
              <span className="pw-stat-box__sub">
                {tyres?.compound || '—'} · Age {tyres?.tyre_life ?? '—'}
              </span>
            </div>
          </div>

          {pitWindow && (
            <div className="pw-window-bar">
              <span>Early L{pitWindow[0]}</span>
              <span className="pw-window-bar__opt">Optimal L{pitWindow[1]}</span>
              <span>Late L{pitWindow[2]}</span>
            </div>
          )}
        </div>
      )}

      {/* Undercut Opportunity */}
      {undercut && (
        <div className={`pw-card ${undercut.viable ? 'pw-card--undercut' : ''}`}>
          <div className="pw-row-between">
            <span className="pw-card__eyebrow">UNDERCUT OPPORTUNITY</span>
            <span className={`pw-rule-pill ${undercut.viable ? 'is-ok' : 'is-warn'}`}>
              {undercut.viable ? 'VIABLE' : 'MARGINAL'}
            </span>
          </div>
          <div className="pw-undercut-row">
            <span>Target: <strong>{undercut.target_driver}</strong></span>
            <span>Gap: {undercut.gap_ahead_s?.toFixed(2)}s</span>
            <span>Out-lap gain: <strong>+{undercut.est_outlap_gain_s?.toFixed(2)}s</strong></span>
          </div>
        </div>
      )}

      {/* Tyre Health & Forward Degradation Curve */}
      {tyres && (
        <div className="pw-card">
          <div className="pw-row-between">
            <div>
              <div className="pw-card__eyebrow">XGBOOST TYRE DEGRADATION ({tyres.model_version || 'live'})</div>
              <div className="pw-deg-readout">
                P50: <strong>+{tyres.deg_now_s?.p50?.toFixed(2) ?? '—'}s/L</strong>
                <span className="pw-deg-range">
                  (P10 {tyres.deg_now_s?.p10?.toFixed(2) ?? '—'}s – P90 {tyres.deg_now_s?.p90?.toFixed(2) ?? '—'}s)
                </span>
              </div>
            </div>
            {cliffProbPct != null && (
              <span className={`pw-cliff-pill ${cliffProbPct >= 45 ? 'is-high' : ''}`}>
                Cliff {cliffProbPct}%
              </span>
            )}
          </div>

          {healthPct != null && (
            <div className="pw-health-track">
              <div
                className="pw-health-fill"
                style={{ width: `${Math.max(0, Math.min(100, healthPct))}%`, background: healthColor }}
              />
            </div>
          )}

          {tyres.online_calibration && (
            <div className="pw-calib-row">
              <span>Obs: {tyres.online_calibration.observations}L</span>
              <span>Shift: {tyres.online_calibration.shift_s >= 0 ? '+' : ''}{tyres.online_calibration.shift_s?.toFixed(2)}s</span>
              <span>Slope: {tyres.online_calibration.observed_slope_s_per_lap?.toFixed(2)}s/L</span>
            </div>
          )}

          <DegCurveChart
            curve={tyres.forward_curve}
            cliffLap={tyres.cliff_lap_estimate}
            pitWindow={pitWindow}
            currentLap={briefing?.current_lap}
          />
        </div>
      )}

      {/* Compound / Pit Option Selector */}
      {Array.isArray(strategy?.options_compared) && strategy.options_compared.length > 0 && (
        <div className="pw-card">
          <div className="pw-row-between">
            <span className="pw-card__eyebrow">SIMULATED PIT OPTIONS</span>
            <div className="pw-compound-filter">
              {availableCompounds.map((comp) => (
                <button
                  key={comp}
                  type="button"
                  className={`pw-mini-btn ${selectedCompound === comp ? 'is-active' : ''}`}
                  onClick={() => {
                    setSelectedCompound(comp);
                    setSelectedOptionIdx(0);
                  }}
                >
                  {comp}
                </button>
              ))}
            </div>
          </div>

          <div className="pw-options-list">
            {options.map((opt, idx) => {
              const isSel = idx === selectedOptionIdx;
              const delta = opt.sim_delta_vs_stay_out_s;
              return (
                <button
                  key={`${opt.pit_lap}-${opt.compound}-${idx}`}
                  type="button"
                  className={`pw-option-row ${isSel ? 'is-selected' : ''}`}
                  onClick={() => setSelectedOptionIdx(idx)}
                >
                  <span>Pit <strong>L{opt.pit_lap}</strong> · {opt.compound}</span>
                  <span className={delta < 0 ? 'delta-faster' : 'delta-slower'}>
                    {delta >= 0 ? '+' : ''}{delta?.toFixed(2)}s vs stay
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
