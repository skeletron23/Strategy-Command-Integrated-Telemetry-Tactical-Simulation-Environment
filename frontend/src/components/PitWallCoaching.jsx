import React, { useState } from 'react';

export default function PitWallCoaching({
  coaching,
  loading,
  error,
  highlightedCorner,
  onSelectCorner,
  standings,
  referenceDriver,
  onChangeReferenceDriver,
  onRefresh,
}) {
  const [showAll, setShowAll] = useState(false);

  const corners = showAll
    ? coaching?.all_corners || []
    : coaching?.top_loss_corners || [];

  const totalDelta = coaching?.total_corner_delta_s;

  return (
    <div className="pw-scroll-pane">
      <div className="pw-row-between">
        <div className="pw-coaching-ref">
          <span className="pw-section-label">REF DRIVER</span>
          <select
            className="pw-ref-select"
            value={referenceDriver ?? ''}
            onChange={(e) => onChangeReferenceDriver(e.target.value)}
          >
            <option value="">Auto (Rival/Leader)</option>
            {(standings || []).map((s) => (
              <option key={s.driver} value={s.driver}>
                P{s.pos} #{s.driver} {s.abbreviation}
              </option>
            ))}
          </select>
        </div>

        <button type="button" className="pw-mini-btn" onClick={onRefresh} disabled={loading}>
          {loading ? 'Syncing…' : '↻ Sync'}
        </button>
      </div>

      {error && <div className="launcher-error">{error}</div>}

      {!coaching || coaching.available === false ? (
        <div className="pw-empty-state">
          <div className="pw-empty-state__title">Corner Coaching Pending</div>
          <p>
            {coaching?.reason || 'Completed lap corner telemetry is required to compare apex/exit speeds vs reference driver.'}
          </p>
        </div>
      ) : (
        <>
          <div className="pw-card">
            <div className="pw-row-between">
              <div>
                <div className="pw-card__eyebrow">
                  #{coaching.driver} {coaching.driver_abbrev} vs #{coaching.reference_driver} {coaching.reference_abbrev}
                </div>
                <div className="pw-coaching-summary">
                  Lap {coaching.driver_lap} · {coaching.compound || '—'} (Age {coaching.tyre_life ?? '—'})
                </div>
              </div>
              <div className={`pw-delta-badge ${totalDelta > 0 ? 'is-loss' : 'is-gain'}`}>
                {totalDelta != null ? `${totalDelta >= 0 ? '+' : ''}${totalDelta.toFixed(2)}s` : '—'}
              </div>
            </div>

            <div className="pw-row-between" style={{ marginTop: 6 }}>
              <span className="pw-hint-text">Click a corner card to highlight it on the Track Map</span>
              <button
                type="button"
                className="pw-link-btn"
                onClick={() => setShowAll((v) => !v)}
              >
                {showAll ? 'Top Losses' : `All Corners (${coaching.all_corners?.length || 0})`}
              </button>
            </div>
          </div>

          <div className="pw-corner-list">
            {corners.map((c) => {
              const isHighlighted = highlightedCorner === c.corner;
              const isLoss = (c.delta_s ?? 0) > 0.02;

              return (
                <button
                  key={c.corner}
                  type="button"
                  className={`pw-corner-card ${isHighlighted ? 'is-highlighted' : ''} ${isLoss ? 'is-loss' : 'is-gain'}`}
                  onClick={() => onSelectCorner(c.corner)}
                >
                  <div className="pw-row-between">
                    <div className="pw-radio-card__badges">
                      <span className="pw-corner-num">{c.label || `T${c.corner}`}</span>
                      {c.cause && <span className="pw-meta-pill">{c.cause}</span>}
                    </div>
                    <span className={`pw-corner-delta ${isLoss ? 'delta-slower' : 'delta-faster'}`}>
                      {c.delta_s >= 0 ? '+' : ''}{c.delta_s?.toFixed(2)}s
                    </span>
                  </div>

                  {c.advice && <div className="pw-corner-advice">{c.advice}</div>}

                  <div className="pw-corner-metrics">
                    <span>
                      Apex: <strong>{c.driver_apex_kmh ?? '—'}</strong> vs {c.ref_apex_kmh ?? '—'} km/h
                    </span>
                    <span>
                      Exit: <strong>{c.driver_exit_kmh ?? '—'}</strong> vs {c.ref_exit_kmh ?? '—'} km/h
                    </span>
                    {(c.driver_brake_onset_m != null || c.driver_throttle_pickup_m != null) && (
                      <span>
                        {c.driver_brake_onset_m != null ? `Brake ${Math.round(c.driver_brake_onset_m)}m` : ''}
                        {c.driver_brake_onset_m != null && c.driver_throttle_pickup_m != null ? ' · ' : ''}
                        {c.driver_throttle_pickup_m != null ? `Throttle ${Math.round(c.driver_throttle_pickup_m)}m` : ''}
                      </span>
                    )}
                  </div>
                </button>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}
