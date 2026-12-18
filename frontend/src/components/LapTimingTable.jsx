import React, { useRef, useEffect } from 'react';

function formatLapTime(sec) {
  if (sec == null) return '—';
  const mins = Math.floor(sec / 60);
  const rem = sec - mins * 60;
  return mins > 0 ? `${mins}:${rem.toFixed(3).padStart(6, '0')}` : `${rem.toFixed(3)}s`;
}

export default function LapTimingTable({ lapTimes, driverLabel }) {
  const bodyRef = useRef(null);

  useEffect(() => {
    if (bodyRef.current) {
      bodyRef.current.scrollTop = bodyRef.current.scrollHeight;
    }
  }, [lapTimes]);

  if (!lapTimes || lapTimes.length === 0) {
    return (
      <div className="lap-table glass-panel animate-fade-in">
        <div className="lap-table__title">
          🏁 Lap History {driverLabel ? `· ${driverLabel}` : ''}
        </div>
        <div className="timing-tower__empty">Waiting for completed laps…</div>
      </div>
    );
  }

  const rows = lapTimes.map((entry, idx) => {
    const delta = idx > 0 ? entry.time - lapTimes[idx - 1].time : null;
    return { ...entry, delta };
  });

  const fastestTime = Math.min(...lapTimes.map((l) => l.time));

  return (
    <div className="lap-table glass-panel animate-fade-in">
      <div className="lap-table__title">
        🏁 Lap History {driverLabel ? `· ${driverLabel}` : ''}
      </div>

      <div className="lap-table__header">
        <span>LAP</span>
        <span>TIME</span>
        <span style={{ textAlign: 'right' }}>DELTA</span>
      </div>

      <div className="lap-table__body" ref={bodyRef}>
        {rows.map((row) => {
          const isFastest = row.time === fastestTime;
          let deltaCls = 'delta-neutral';
          let deltaText = '—';

          if (row.delta !== null) {
            if (row.delta < -0.01) {
              deltaCls = 'delta-faster';
              deltaText = `−${Math.abs(row.delta).toFixed(3)}`;
            } else if (row.delta > 0.01) {
              deltaCls = 'delta-slower';
              deltaText = `+${row.delta.toFixed(3)}`;
            } else {
              deltaText = `±${Math.abs(row.delta).toFixed(3)}`;
            }
          }

          return (
            <div
              key={`${driverLabel || 'drv'}-${row.lap}`}
              className="lap-table__row"
              style={isFastest ? { background: 'rgba(179, 136, 255, 0.08)' } : undefined}
            >
              <span className="lap-table__lap-num">L{row.lap}</span>
              <span className="lap-table__time" style={isFastest ? { color: '#b388ff' } : undefined}>
                {formatLapTime(row.time)}
              </span>
              <span className={`lap-table__delta ${deltaCls}`}>{deltaText}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
