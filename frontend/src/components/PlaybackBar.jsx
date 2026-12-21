import React, { useState } from 'react';

const SPEEDS = [0.5, 1, 2, 4, 10];

export default function PlaybackBar({
  mode,
  streamState,
  sessionInfo,
  onTogglePause,
  onSetSpeed,
  onSeekLap,
  onStop,
  onOpenLauncher,
}) {
  const [lapInput, setLapInput] = useState('1');
  const isPaused = streamState?.state === 'paused';
  const currentSpeed = streamState?.speed || 1;
  const isLiveFeed = mode === 'live';
  const isStreaming = mode === 'replay' || mode === 'live' || mode === 'loading';

  function handleSeekSubmit(e) {
    e.preventDefault();
    const parsed = parseInt(lapInput, 10);
    if (!Number.isNaN(parsed) && parsed >= 1) {
      onSeekLap(parsed);
    }
  }

  if (!isStreaming) {
    return (
      <div className="playback-bar glass-panel">
        <span className="playback-bar__idle-text">
          No telemetry stream active. Select a Grand Prix replay or live feed to start.
        </span>
        <button type="button" className="ctrl-btn ctrl-btn--primary" onClick={onOpenLauncher}>
          ▶ Select / Start Race
        </button>
      </div>
    );
  }

  return (
    <div className="playback-bar glass-panel">
      <div className="playback-bar__group">
        {!isLiveFeed && (
          <button
            type="button"
            className="ctrl-btn ctrl-btn--primary"
            disabled={mode === 'loading'}
            onClick={onTogglePause}
          >
            {isPaused ? '▶ Resume' : '⏸ Pause'}
          </button>
        )}

        {!isLiveFeed && (
          <div className="speed-pills">
            {SPEEDS.map((spd) => (
              <button
                key={spd}
                type="button"
                disabled={mode === 'loading'}
                className={`speed-pill ${Math.abs(currentSpeed - spd) < 0.05 ? 'is-active' : ''}`}
                onClick={() => onSetSpeed(spd)}
              >
                {spd}×
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="playback-bar__group">
        {!isLiveFeed && (
          <form className="seek-form" onSubmit={handleSeekSubmit}>
            <label className="seek-label" htmlFor="seek-lap-input">Lap</label>
            <input
              id="seek-lap-input"
              type="number"
              min="1"
              max={sessionInfo?.total_laps || 80}
              value={lapInput}
              onChange={(e) => setLapInput(e.target.value)}
              className="seek-input"
              disabled={mode === 'loading'}
            />
            <button type="submit" className="ctrl-btn" disabled={mode === 'loading'}>Go</button>
          </form>
        )}

        <button type="button" className="ctrl-btn ctrl-btn--danger" onClick={onStop}>
          ■ Stop
        </button>
      </div>
    </div>
  );
}
