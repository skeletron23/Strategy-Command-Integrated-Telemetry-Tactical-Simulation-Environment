import React, { useState, useEffect, useCallback } from 'react';
import { API_BASE_URL } from '../config';
import { DEMO_DRIVERS } from '../hooks/useTelemetry';

const YEARS = [2026, 2025, 2024, 2023, 2022, 2021];

export default function RaceLauncherModal({
  isOpen,
  onClose,
  backendConnected,
  onStartBackend,
  onStartDemo,
}) {
  const [sourceTab, setSourceTab] = useState(backendConnected ? 'fastf1' : 'demo');
  const [cachedSessions, setCachedSessions] = useState([]);
  const [scheduleEvents, setScheduleEvents] = useState([]);
  const [year, setYear] = useState(2024);
  const [track, setTrack] = useState('British Grand Prix');
  const [sessionType, setSessionType] = useState('R');
  const [availableSessions, setAvailableSessions] = useState(['FP1', 'FP2', 'FP3', 'Q', 'R']);

  const [roster, setRoster] = useState([]);
  const [selectedDrivers, setSelectedDrivers] = useState('all'); // 'all' | number[]
  const [speed, setSpeed] = useState(1);
  const [startLap, setStartLap] = useState(1);

  const [loadingRoster, setLoadingRoster] = useState(false);
  const [launching, setLaunching] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!isOpen) return;
    setSourceTab(backendConnected ? 'fastf1' : 'demo');
  }, [isOpen, backendConnected]);

  // Load cached sessions once when modal opens and backend is available
  useEffect(() => {
    if (!isOpen || !API_BASE_URL || !backendConnected) return;
    fetch(`${API_BASE_URL}/api/sessions/cached`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data?.sessions) setCachedSessions(data.sessions);
      })
      .catch(() => {});
  }, [isOpen, backendConnected]);

  // Load event schedule whenever year changes in FastF1 tab
  useEffect(() => {
    if (!isOpen || sourceTab !== 'fastf1' || !API_BASE_URL || !backendConnected) return;
    setError(null);
    fetch(`${API_BASE_URL}/api/sessions/schedule?year=${year}`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error('Schedule unavailable'))))
      .then((data) => {
        const evs = data?.events || [];
        setScheduleEvents(evs);
        if (evs.length > 0 && !evs.some((e) => e.track === track)) {
          setTrack(evs[0].track);
          setAvailableSessions(evs[0].sessions || ['R']);
        }
      })
      .catch((err) => {
        setScheduleEvents([]);
        setError(err.message);
      });
  }, [isOpen, sourceTab, year, backendConnected, track]);

  const fetchRoster = useCallback(async (yr, trk, sess) => {
    if (!API_BASE_URL || !backendConnected) return;
    setLoadingRoster(true);
    setError(null);
    try {
      const params = new URLSearchParams({ year: String(yr), track: trk, session: sess });
      const res = await fetch(`${API_BASE_URL}/api/sessions/drivers?${params}`);
      if (!res.ok) {
        const msg = await res.text();
        throw new Error(msg || 'Failed to load driver roster');
      }
      const data = await res.json();
      setRoster(data.drivers || []);
      setSelectedDrivers('all');
    } catch (err) {
      setRoster([]);
      setError(err.message);
    } finally {
      setLoadingRoster(false);
    }
  }, [backendConnected]);

  // Populate demo roster when in Demo tab
  useEffect(() => {
    if (!isOpen) return;
    if (sourceTab === 'demo') {
      setRoster(DEMO_DRIVERS);
      setSelectedDrivers('all');
      setError(null);
    } else if (sourceTab === 'fastf1' && backendConnected) {
      fetchRoster(year, track, sessionType);
    }
  }, [isOpen, sourceTab, backendConnected, year, track, sessionType, fetchRoster]);

  if (!isOpen) return null;

  function handleSelectCached(cs) {
    setYear(cs.year);
    setTrack(cs.track);
    setSessionType(cs.session);
    fetchRoster(cs.year, cs.track, cs.session);
  }

  function handleSelectEvent(newTrack) {
    setTrack(newTrack);
    const ev = scheduleEvents.find((e) => e.track === newTrack);
    if (ev?.sessions) {
      setAvailableSessions(ev.sessions);
      if (!ev.sessions.includes(sessionType)) {
        setSessionType(ev.sessions.includes('R') ? 'R' : ev.sessions[0]);
      }
    }
  }

  function toggleDriver(driverNum) {
    if (selectedDrivers === 'all') {
      // Switching from "all" to single deselection
      const allIds = roster.map((d) => d.driver).filter((id) => id !== driverNum);
      setSelectedDrivers(allIds);
      return;
    }
    if (selectedDrivers.includes(driverNum)) {
      setSelectedDrivers(selectedDrivers.filter((id) => id !== driverNum));
    } else {
      const next = [...selectedDrivers, driverNum];
      setSelectedDrivers(next.length === roster.length ? 'all' : next);
    }
  }

  function isDriverChecked(driverNum) {
    return selectedDrivers === 'all' || selectedDrivers.includes(driverNum);
  }

  const selectedCount = selectedDrivers === 'all' ? roster.length : selectedDrivers.length;

  async function handleLaunch() {
    setLaunching(true);
    setError(null);
    try {
      if (sourceTab === 'demo') {
        onStartDemo(selectedDrivers, speed);
        onClose();
        return;
      }

      if (!backendConnected) {
        throw new Error('Backend gateway is not connected.');
      }

      await onStartBackend({
        source: sourceTab,
        year: Number(year),
        track,
        session: sessionType,
        drivers: selectedDrivers,
        speed: Number(speed),
        start_lap: Number(startLap) || 1,
      });
      onClose();
    } catch (err) {
      setError(err.message);
    } finally {
      setLaunching(false);
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="launcher-modal glass-panel-active" onClick={(e) => e.stopPropagation()}>
        <div className="launcher-modal__header">
          <div>
            <h2>Race Control &amp; Stream Launcher</h2>
            <p className="launcher-modal__sub">
              Select telemetry source, Grand Prix session, and grid drivers before starting the stream.
            </p>
          </div>
          <button type="button" className="modal-close-btn" onClick={onClose}>✕</button>
        </div>

        {/* Source Tabs */}
        <div className="launcher-tabs">
          <button
            type="button"
            className={`launcher-tab ${sourceTab === 'fastf1' ? 'is-active' : ''}`}
            disabled={!backendConnected}
            onClick={() => setSourceTab('fastf1')}
          >
            FastF1 Historical Replay {!backendConnected ? '(Backend Offline)' : ''}
          </button>
          <button
            type="button"
            className={`launcher-tab ${sourceTab === 'openf1' ? 'is-active' : ''}`}
            disabled={!backendConnected}
            onClick={() => setSourceTab('openf1')}
          >
            OpenF1 Live Feed
          </button>
          <button
            type="button"
            className={`launcher-tab ${sourceTab === 'demo' ? 'is-active' : ''}`}
            onClick={() => setSourceTab('demo')}
          >
            Standalone Demo (Silverstone)
          </button>
        </div>

        <div className="launcher-modal__body">
          {sourceTab === 'fastf1' && (
            <>
              {cachedSessions.length > 0 && (
                <div className="launcher-section">
                  <div className="launcher-label">Instant Cached Sessions</div>
                  <div className="cached-chips">
                    {cachedSessions.map((cs) => {
                      const active = cs.year === year && cs.track === track && cs.session === sessionType;
                      return (
                        <button
                          key={`${cs.year}-${cs.track}-${cs.session}`}
                          type="button"
                          className={`cached-chip ${active ? 'is-active' : ''}`}
                          onClick={() => handleSelectCached(cs)}
                        >
                          <span>{cs.year} {cs.track}</span>
                          <span className="cached-chip__tag">{cs.session}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="launcher-grid-3">
                <label className="launcher-field">
                  <span className="launcher-label">Season</span>
                  <select value={year} onChange={(e) => setYear(Number(e.target.value))}>
                    {YEARS.map((y) => (
                      <option key={y} value={y}>{y}</option>
                    ))}
                  </select>
                </label>

                <label className="launcher-field">
                  <span className="launcher-label">Grand Prix</span>
                  {scheduleEvents.length > 0 ? (
                    <select value={track} onChange={(e) => handleSelectEvent(e.target.value)}>
                      {scheduleEvents.map((ev) => (
                        <option key={ev.round} value={ev.track}>
                          R{ev.round}: {ev.track}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      type="text"
                      value={track}
                      onChange={(e) => setTrack(e.target.value)}
                      placeholder="e.g. Silverstone"
                    />
                  )}
                </label>

                <label className="launcher-field">
                  <span className="launcher-label">Session</span>
                  <select value={sessionType} onChange={(e) => setSessionType(e.target.value)}>
                    {availableSessions.map((s) => (
                      <option key={s} value={s}>{s}</option>
                    ))}
                  </select>
                </label>
              </div>
            </>
          )}

          {sourceTab === 'openf1' && (
            <div className="launcher-notice">
              Connects to <code>wss://api.openf1.org/v1/ws</code> during a live Formula 1 session.
              All active drivers stream automatically unless filtered below.
            </div>
          )}

          {sourceTab === 'demo' && (
            <div className="launcher-notice">
              Runs completely in-browser with no backend required — ideal for previewing on Netlify.
              Choose which drivers and speed to simulate around Silverstone.
            </div>
          )}

          {/* Playback Options */}
          {sourceTab !== 'openf1' && (
            <div className="launcher-grid-2">
              <label className="launcher-field">
                <span className="launcher-label">Initial Speed</span>
                <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
                  <option value={0.5}>0.5× (Slow Motion)</option>
                  <option value={1}>1× (Real-Time)</option>
                  <option value={2}>2×</option>
                  <option value={4}>4×</option>
                  <option value={10}>10×</option>
                </select>
              </label>

              {sourceTab === 'fastf1' && (
                <label className="launcher-field">
                  <span className="launcher-label">Start From Lap</span>
                  <input
                    type="number"
                    min="1"
                    max="80"
                    value={startLap}
                    onChange={(e) => setStartLap(Number(e.target.value))}
                  />
                </label>
              )}
            </div>
          )}

          {/* Driver Grid Selector */}
          {sourceTab !== 'openf1' && (
            <div className="launcher-section">
              <div className="launcher-drivers-bar">
                <span className="launcher-label" style={{ marginBottom: 0 }}>
                  Driver Grid ({selectedCount} / {roster.length} selected)
                </span>
                <div className="launcher-quick-btns">
                  <button type="button" className="ctrl-btn" onClick={() => setSelectedDrivers('all')}>
                    All
                  </button>
                  <button
                    type="button"
                    className="ctrl-btn"
                    onClick={() => setSelectedDrivers(roster.slice(0, 5).map((d) => d.driver))}
                  >
                    Top 5
                  </button>
                  <button type="button" className="ctrl-btn" onClick={() => setSelectedDrivers([])}>
                    Clear
                  </button>
                </div>
              </div>

              {loadingRoster ? (
                <div className="launcher-loading">Loading session driver roster…</div>
              ) : (
                <div className="driver-grid">
                  {roster.map((drv) => {
                    const checked = isDriverChecked(drv.driver);
                    return (
                      <button
                        key={drv.driver}
                        type="button"
                        className={`driver-chip ${checked ? 'is-selected' : ''}`}
                        onClick={() => toggleDriver(drv.driver)}
                      >
                        <span className="driver-chip__bar" style={{ background: drv.colour }} />
                        <span className="driver-chip__num">#{drv.driver}</span>
                        <span className="driver-chip__abbr">{drv.abbreviation}</span>
                        <span className="driver-chip__team">{drv.team}</span>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {error && <div className="launcher-error">{error}</div>}
        </div>

        <div className="launcher-modal__footer">
          <button type="button" className="ctrl-btn" onClick={onClose}>Cancel</button>
          <button
            type="button"
            className="ctrl-btn ctrl-btn--primary"
            disabled={launching || (sourceTab !== 'openf1' && selectedCount === 0)}
            onClick={handleLaunch}
          >
            {launching ? 'Starting Stream…' : '▶ Launch Race Stream'}
          </button>
        </div>
      </div>
    </div>
  );
}
