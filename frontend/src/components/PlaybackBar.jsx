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
}) {
  const [lapInput, setLapInput] = useState('1');
  const isPaused = streamState?.state === 'paused';
  const currentSpeed = streamState?.speed || 1;
  const isLiveFeed = mode === 'live';

  function handleSeekSubmit(e) {
    e.preventDefault();
    const parsed = parseInt(lapInput, 10);
    if (!Number.isNaN(parsed) && parsed >= 1) {
      onSeekLap(parsed);
    }
  }

  return (
    <div className="playback-bar glass-panel">
      <div className="playback-bar__group">
        {!isLiveFeed && (
          <button type="button" className="ctrl-btn ctrl-btn--primary" onClick={onTogglePause}>
            {isPaused ? '▶ Resume' : '⏸ Pause'}
          </button>
        )}

        {!isLiveFeed && (
          <div className="speed-pills">
            {SPEEDS.map((spd) => (
              <button
                key={spd}
                type="button"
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
            />
            <button type="submit" className="ctrl-btn">Go</button>
          </form>
        )}

        <button type="button" className="ctrl-btn ctrl-btn--danger" onClick={onStop}>
          ■ Stop
        </button>
      </div>
    </div>
  );
}
