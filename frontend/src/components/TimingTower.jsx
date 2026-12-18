import React from 'react';

const COMPOUND_META = {
  SOFT: { letter: 'S', cls: 'compound-soft' },
  MEDIUM: { letter: 'M', cls: 'compound-medium' },
  HARD: { letter: 'H', cls: 'compound-hard' },
  INTERMEDIATE: { letter: 'I', cls: 'compound-inter' },
  WET: { letter: 'W', cls: 'compound-wet' },
};

export default function TimingTower({ standings, selectedDriver, selectDriver }) {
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
