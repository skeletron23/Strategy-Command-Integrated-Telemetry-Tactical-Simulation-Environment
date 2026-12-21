import React from 'react';

const FLAG_STYLES = {
  GREEN: { label: 'GREEN FLAG', cls: 'flag-green' },
  YELLOW: { label: 'YELLOW FLAG', cls: 'flag-yellow' },
  SC: { label: 'SAFETY CAR', cls: 'flag-sc' },
  VSC: { label: 'VSC', cls: 'flag-sc' },
  VSC_ENDING: { label: 'VSC ENDING', cls: 'flag-yellow' },
  RED: { label: 'RED FLAG', cls: 'flag-red' },
};

export default function StatusBar({
  connected,
  mode,
  sessionInfo,
  trackStatus,
  streamState,
  lap,
  onOpenLauncher,
  activePlan,
  pitwallConnected,
  hasBackend,
}) {
  const flag = FLAG_STYLES[trackStatus?.label || 'GREEN'] || FLAG_STYLES.GREEN;

  let modeLabel = 'NO RACE ACTIVE';
  let dotCls = 'status-dot--idle';
  if (mode === 'live') {
    modeLabel = 'OPENF1 LIVE';
    dotCls = 'status-dot--online';
  } else if (mode === 'replay') {
    modeLabel = streamState?.state === 'paused' ? 'REPLAY PAUSED' : 'FASTF1 REPLAY';
    dotCls = 'status-dot--online';
  } else if (mode === 'loading') {
    modeLabel = 'LOADING SESSION…';
    dotCls = 'status-dot--loading';
  } else if (mode === 'connecting') {
    modeLabel = 'CONNECTING…';
    dotCls = 'status-dot--loading';
  } else if (mode === 'offline' || !connected) {
    modeLabel = 'BACKEND OFFLINE';
    dotCls = 'status-dot--offline';
  } else if (mode === 'idle' && connected) {
    modeLabel = 'SELECT A RACE';
    dotCls = 'status-dot--idle';
  }

  const totalLaps = sessionInfo?.total_laps;
  const needsRaceSelection = mode === 'idle' || mode === 'connecting' || mode === 'offline';

  return (
    <div className="status-bar">
      <div className="status-bar__brand">
        <svg width="26" height="26" viewBox="0 0 28 28" fill="none">
          <rect x="2" y="2" width="24" height="24" rx="4" stroke="#e10600" strokeWidth="2" fill="none" />
          <path d="M8 8h12v4H8zM8 16h8v4H8z" fill="#e10600" opacity="0.8" />
          <circle cx="21" cy="20" r="3" fill="#00d4ff" opacity="0.9" />
        </svg>
        <span className="status-bar__title">S.C.I.T.T.S.E.</span>
        <span className="status-bar__event">
          {sessionInfo?.year ? `${sessionInfo.year} ` : ''}
          {sessionInfo?.track || 'Telemetry Command'}
        </span>
      </div>

      <div className="status-bar__indicators">
        <span className={`flag-pill ${flag.cls}`}>{flag.label}</span>

        {activePlan && (
          <span className="plan-pill" title="Active Pit Wall Strategy Plan">
            {activePlan}
          </span>
        )}

        {hasBackend && (
          <div className="status-indicator" title="AI Pit Wall WebSocket">
            <span className={`status-dot ${pitwallConnected ? 'status-dot--online' : 'status-dot--loading'}`} />
            <span>PIT WALL</span>
          </div>
        )}

        <div className="status-indicator">
          <span className={`status-dot ${dotCls}`} />
          <span>{modeLabel}</span>
        </div>

        <div className="status-bar__lap">
          <span>LAP</span>
          <span className="status-bar__lap-num">
            {lap || '—'}
            {totalLaps ? <span className="status-bar__lap-total">/{totalLaps}</span> : null}
          </span>
        </div>

        <button
          type="button"
          className={`launch-btn ${needsRaceSelection ? 'is-attention' : ''}`}
          onClick={onOpenLauncher}
        >
          ⚙ Select / Start Race
        </button>
      </div>
    </div>
  );
}
