import React from 'react';

const COMPOUND_META = {
  SOFT: { letter: 'S', cls: 'compound-soft' },
  MEDIUM: { letter: 'M', cls: 'compound-medium' },
  HARD: { letter: 'H', cls: 'compound-hard' },
  INTERMEDIATE: { letter: 'I', cls: 'compound-inter' },
  WET: { letter: 'W', cls: 'compound-wet' },
};

function getTyreAlertBadge(alert, currentLap) {
  if (!alert) return null;
  if (alert.box_this_lap || String(alert.recommended_action || '').startsWith('BOX')) {
    return { label: 'BOX', cls: 'is-box' };
  }
  const cliffSoon =
    alert.cliff_lap_est != null &&
    currentLap != null &&
    alert.cliff_lap_est - currentLap <= 2;
  if (
    (alert.cliff_probability_next_2l != null && alert.cliff_probability_next_2l >= 0.45) ||
    cliffSoon ||
    (alert.tyre_health_pct != null && alert.tyre_health_pct < 30)
  ) {
    return { label: 'CLIFF', cls: 'is-cliff' };
  }
  if (
    Array.isArray(alert.pit_window) &&
    alert.pit_window.length >= 3 &&
    currentLap != null &&
    currentLap >= alert.pit_window[0] &&
    currentLap <= alert.pit_window[2]
  ) {
    return { label: 'WIN', cls: 'is-win' };
  }
  return null;
}

export default function TimingTower({ standings, selectedDriver, selectDriver, tyreAlerts }) {
  return (
    <div className="timing-tower glass-panel animate-fade-in">
      <div className="timing-tower__header-row">
        <span className="lap-table__title" style={{ marginBottom: 0 }}>
          ⏱ Race Standings ({standings.length})
        </span>
      </div>

      <div className="timing-tower__cols">
        <span>POS</span>
        <span>DRIVER</span>
        <span style={{ textAlign: 'right' }}>GAP</span>
        <span style={{ textAlign: 'right' }}>TYRE</span>
      </div>

      <div className="timing-tower__body">
        {standings.length === 0 ? (
          <div className="timing-tower__empty">Waiting for timing tower…</div>
        ) : (
          standings.map((row) => {
            const isSelected = selectedDriver === row.driver;
            const comp = row.compound ? COMPOUND_META[row.compound.toUpperCase()] : null;
            const alertBadge = getTyreAlertBadge(tyreAlerts?.[row.driver], row.lap);

            return (
              <button
                key={row.driver}
                type="button"
                className={`timing-tower__row ${isSelected ? 'is-selected' : ''}`}
                onClick={() => selectDriver(row.driver)}
              >
                <span className="timing-tower__pos">{row.pos}</span>
                <span className="timing-tower__driver">
                  <span className="timing-tower__swatch" style={{ background: row.colour || '#8b949e' }} />
                  <span className="timing-tower__abbr">{row.abbreviation}</span>
                  {row.in_pit && <span className="pit-pill">PIT</span>}
                </span>
                <span className="timing-tower__gap">{row.gap}</span>
                <span className="timing-tower__tyre">
                  {alertBadge && (
                    <span className={`pw-tower-badge ${alertBadge.cls}`}>{alertBadge.label}</span>
                  )}
                  {comp ? (
                    <span className={`tyre-pill ${comp.cls}`}>
                      {comp.letter}
                      {row.tyre_life != null ? row.tyre_life : ''}
                    </span>
                  ) : (
                    <span style={{ color: 'var(--text-muted)' }}>—</span>
                  )}
                </span>
              </button>
            );
          })
        )}
      </div>
    </div>
  );
}
