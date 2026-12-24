import React, { useState, useEffect, useCallback, useMemo } from 'react';
import { API_BASE_URL } from '../config';

const DEFAULT_YEARS = [2026, 2025, 2024, 2023, 2022];

const SESSION_LABELS = {
  FP1: 'FP1 · Practice 1',
  FP2: 'FP2 · Practice 2',
  FP3: 'FP3 · Practice 3',
  SQ: 'SQ · Sprint Qualifying',
  SS: 'SS · Sprint Shootout',
  S: 'S · Sprint',
  Q: 'Q · Qualifying',
  R: 'R · Race',
};

function formatSessionOption(code) {
  return SESSION_LABELS[code] || code;
}

export default function RaceLauncherModal({
  isOpen,
  onClose,
  backendConnected,
  onStartBackend,
  promptBanner = null,
}) {
  const [cachedSessions, setCachedSessions] = useState([]);
  const [fastf1Enabled, setFastf1Enabled] = useState(true);
  const [scheduleEvents, setScheduleEvents] = useState([]);
  const [loadingSchedule, setLoadingSchedule] = useState(false);

  // Multi-step cascading selection: Year -> Race -> Session
  const [year, setYear] = useState('');
  const [track, setTrack] = useState('');
  const [sessionType, setSessionType] = useState('');
  const [replayFile, setReplayFile] = useState(null);

  const [roster, setRoster] = useState([]);
  const [selectedDrivers, setSelectedDrivers] = useState('all'); // 'all' | number[]
  const [speed, setSpeed] = useState(1);
  const [startLap, setStartLap] = useState(1);

  const [loadingRoster, setLoadingRoster] = useState(false);
  const [launching, setLaunching] = useState(false);
  const [error, setError] = useState(null);

  // Close on Escape key
  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, onClose]);

  // Load cached/cloud sessions when modal opens and backend is available
  useEffect(() => {
    if (!isOpen || !API_BASE_URL || !backendConnected) return;
    let cancelled = false;
    fetch(`${API_BASE_URL}/api/sessions/cached`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (cancelled || !data) return;
        setCachedSessions(data.sessions || []);
        setFastf1Enabled(data.fastf1_enabled !== false);
      })
      .catch(() => { });
    return () => {
      cancelled = true;
    };
  }, [isOpen, backendConnected]);

  // Step 1 options: Years
  const yearOptions = useMemo(() => {
    const cachedYears = cachedSessions.map((s) => Number(s.year)).filter(Boolean);
    const merged = fastf1Enabled
      ? new Set([...DEFAULT_YEARS, ...cachedYears])
      : new Set(cachedYears);
    return Array.from(merged).sort((a, b) => b - a);
  }, [cachedSessions, fastf1Enabled]);

  // Load event schedule whenever a year is picked (only when FastF1 is enabled)
  useEffect(() => {
    if (!isOpen || !year || !fastf1Enabled || !API_BASE_URL || !backendConnected) {
      setScheduleEvents([]);
      return;
    }
    let cancelled = false;
    setLoadingSchedule(true);
    setError(null);
    fetch(`${API_BASE_URL}/api/sessions/schedule?year=${year}`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error('Schedule unavailable'))))
      .then((data) => {
        if (cancelled) return;
        if (data?.fastf1_enabled === false) {
          setFastf1Enabled(false);
          setScheduleEvents([]);
          return;
        }
        setScheduleEvents(data?.events || []);
      })
      .catch((err) => {
        if (cancelled) return;
        setScheduleEvents([]);
        setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoadingSchedule(false);
      });
    return () => {
      cancelled = true;
    };
  }, [isOpen, year, backendConnected, fastf1Enabled]);

  // Step 2 options: Races for selected year
  const raceOptions = useMemo(() => {
    if (!year) return [];
    const numericYear = Number(year);
    const byTrack = new Map();

    if (fastf1Enabled && scheduleEvents.length > 0) {
      for (const ev of scheduleEvents) {
        if (ev?.track) {
          byTrack.set(ev.track, {
            track: ev.track,
            label: ev.round != null ? `R${ev.round}: ${ev.track}` : ev.track,
            sessions: ev.sessions || [],
          });
        }
      }
    }

    for (const cs of cachedSessions) {
      if (Number(cs.year) !== numericYear || !cs.track) continue;
      if (!byTrack.has(cs.track)) {
        byTrack.set(cs.track, {
          track: cs.track,
          label: cs.track,
          sessions: [],
        });
      }
    }

    return Array.from(byTrack.values());
  }, [year, fastf1Enabled, scheduleEvents, cachedSessions]);

  // Step 3 options: Sessions for selected year + race
  const sessionOptions = useMemo(() => {
    if (!year || !track) return [];
    const numericYear = Number(year);
    const set = new Set();

    const matchedRace = raceOptions.find((r) => r.track === track);
    if (matchedRace?.sessions?.length) {
      for (const s of matchedRace.sessions) set.add(s);
    }

    for (const cs of cachedSessions) {
      if (Number(cs.year) === numericYear && cs.track === track && cs.session) {
        set.add(cs.session);
      }
    }

    return Array.from(set);
  }, [year, track, raceOptions, cachedSessions]);

  const fetchRoster = useCallback(async (yr, trk, sess, file = null) => {
    if (!API_BASE_URL || !backendConnected) return;
    setLoadingRoster(true);
    setError(null);
    try {
      const params = new URLSearchParams({ year: String(yr), track: trk, session: sess });
      if (file) params.set('file', file);
      const res = await fetch(`${API_BASE_URL}/api/sessions/drivers?${params}`);
      if (!res.ok) {
        const msg = await res.text();
        throw new Error(msg || 'Failed to load driver roster');
      }
      const data = await res.json();
      setRoster(data.drivers || []);
      if (data.file) setReplayFile(data.file);
      setSelectedDrivers('all');
    } catch (err) {
      setRoster([]);
      setError(err.message);
    } finally {
      setLoadingRoster(false);
    }
  }, [backendConnected]);

  // Populate roster once all 3 steps are chosen
  useEffect(() => {
    if (!isOpen || !backendConnected || !year || !track || !sessionType) {
      return;
    }
    const cachedMatch = cachedSessions.find(
      (cs) =>
        Number(cs.year) === Number(year) &&
        cs.track === track &&
        cs.session === sessionType
    );
    const matchedFile = cachedMatch?.file || null;
    setReplayFile(matchedFile);
    fetchRoster(year, track, sessionType, matchedFile);
  }, [isOpen, backendConnected, year, track, sessionType, cachedSessions, fetchRoster]);

  if (!isOpen) return null;

  function handleSelectYear(nextYear) {
    setYear(nextYear);
    setTrack('');
    setSessionType('');
    setReplayFile(null);
    setRoster([]);
    setSelectedDrivers('all');
    setError(null);
  }

  function handleSelectRace(nextTrack) {
    setTrack(nextTrack);
    setSessionType('');
    setReplayFile(null);
    setRoster([]);
    setSelectedDrivers('all');
    setError(null);
  }

  function handleSelectSession(nextSession) {
    setSessionType(nextSession);
    setReplayFile(null);
    setRoster([]);
    setSelectedDrivers('all');
    setError(null);
  }

  function toggleDriver(driverNum) {
    if (selectedDrivers === 'all') {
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

  const selectionComplete = Boolean(year && track && sessionType);
  const selectedCount = selectedDrivers === 'all' ? roster.length : selectedDrivers.length;

  async function handleLaunch() {
    if (!selectionComplete) return;
    setLaunching(true);
    setError(null);
    try {
      if (!backendConnected) {
        throw new Error('Backend gateway is not connected yet.');
      }

      await onStartBackend({
        source: replayFile ? 'compact' : 'fastf1',
        year: Number(year),
        track,
        session: sessionType,
        drivers: selectedDrivers,
        speed: Number(speed),
        start_lap: Number(startLap) || 1,
        replay_file: replayFile,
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
              Select the season year, Grand Prix, and session to begin streaming telemetry.
            </p>
          </div>
          <button type="button" className="modal-close-btn" onClick={onClose}>✕</button>
        </div>

        {promptBanner && (
          <div className="launcher-prompt-banner">
            {promptBanner}
          </div>
        )}

        <div className="launcher-modal__body">
          {!backendConnected && (
            <div className="launcher-notice">
              Connecting to telemetry backend… Available Grand Prix sessions will appear as soon as the gateway responds.
            </div>
          )}

          {backendConnected && (
            <div className="launcher-section">
              <div className="launcher-grid-3">
                <label className="launcher-field">
                  <span className="launcher-label">
                    <span className={`launcher-step ${year ? 'is-done' : 'is-active'}`}>1</span>
                    Year
                  </span>
                  <select
                    value={year}
                    onChange={(e) => handleSelectYear(e.target.value)}
                    disabled={yearOptions.length === 0}
                  >
                    <option value="">
                      {yearOptions.length === 0 ? 'Loading years…' : 'Select year…'}
                    </option>
                    {yearOptions.map((y) => (
                      <option key={y} value={y}>{y}</option>
                    ))}
                  </select>
                </label>

                <label className="launcher-field">
                  <span className="launcher-label">
                    <span className={`launcher-step ${track ? 'is-done' : year ? 'is-active' : ''}`}>2</span>
                    Race
                  </span>
                  <select
                    value={track}
                    onChange={(e) => handleSelectRace(e.target.value)}
                    disabled={!year || loadingSchedule || raceOptions.length === 0}
                  >
                    <option value="">
                      {!year
                        ? 'Select year first…'
                        : loadingSchedule
                          ? 'Loading races…'
                          : raceOptions.length === 0
                            ? 'No races available'
                            : 'Select race…'}
                    </option>
                    {raceOptions.map((r) => (
                      <option key={r.track} value={r.track}>{r.label}</option>
                    ))}
                  </select>
                </label>

                <label className="launcher-field">
                  <span className="launcher-label">
                    <span className={`launcher-step ${sessionType ? 'is-done' : track ? 'is-active' : ''}`}>3</span>
                    Session
                  </span>
                  <select
                    value={sessionType}
                    onChange={(e) => handleSelectSession(e.target.value)}
                    disabled={!track || sessionOptions.length === 0}
                  >
                    <option value="">
                      {!track
                        ? 'Select race first…'
                        : sessionOptions.length === 0
                          ? 'No sessions available'
                          : 'Select session…'}
                    </option>
                    {sessionOptions.map((s) => (
                      <option key={s} value={s}>{formatSessionOption(s)}</option>
                    ))}
                  </select>
                </label>
              </div>
            </div>
          )}

          {/* Playback Options */}
          {backendConnected && selectionComplete && (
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
            </div>
          )}

          {/* Driver Grid Selector */}
          {backendConnected && selectionComplete && (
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
            disabled={!backendConnected || launching || !selectionComplete || selectedCount === 0}
            onClick={handleLaunch}
          >
            {launching ? 'Starting Stream…' : '▶ Launch Race Stream'}
          </button>
        </div>
      </div>
    </div>
  );
}
