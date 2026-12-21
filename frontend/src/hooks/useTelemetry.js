import { useState, useEffect, useRef, useCallback } from 'react';
import { API_BASE_URL, TELEMETRY_WS_URL, HAS_BACKEND } from '../config';

const RECONNECT_MS = 3000;
const TRAIL_MAX = 220;
const STANDINGS_INTERVAL_MS = 250;

export default function useTelemetry() {
  // ── High-frequency data → refs (zero React re-renders) ──
  const driversRef = useRef({});
  const trackPathsRef = useRef({});
  const sessionMetaRef = useRef(null);

  // Per-driver lap history: { [driverNum]: [{ lap, time, s1, s2, s3, compound, is_pb }] }
  const lapHistoryRef = useRef({});
  const driverLapTimestampsRef = useRef({});

  // ── Low-frequency reactive UI state ──
  const [selectedDriver, setSelectedDriver] = useState(null);
  const [connected, setConnected] = useState(false);
  const [mode, setMode] = useState(HAS_BACKEND ? 'connecting' : 'offline'); // 'live' | 'replay' | 'loading' | 'idle' | 'connecting' | 'offline'
  const [sessionVersion, setSessionVersion] = useState(0);
  const [sessionInfo, setSessionInfo] = useState(null);
  const [trackStatus, setTrackStatus] = useState({ status: '1', label: 'GREEN' });
  const [streamState, setStreamState] = useState({
    state: 'idle',
    speed: 1.0,
    current_lap: 0,
    frame_count: 0,
    error: null,
  });
  const [standings, setStandings] = useState([]);
  const [lapTimes, setLapTimes] = useState([]);
  const [lap, setLap] = useState(0);
  const [activeReplayFile, setActiveReplayFile] = useState(null);

  // ── Internal mutable refs ──
  const wsRef = useRef(null);
  const reconnectTimer = useRef(null);
  const standingsTimer = useRef(null);
  const selectedDriverRef = useRef(null);
  const modeRef = useRef(mode);
  const renderListenersRef = useRef(new Set());

  const subscribeRender = useCallback((fn) => {
    renderListenersRef.current.add(fn);
    return () => {
      renderListenersRef.current.delete(fn);
    };
  }, []);

  const notifyRenderListeners = useCallback(() => {
    renderListenersRef.current.forEach((fn) => {
      try {
        fn();
      } catch {
        // ignore listener errors
      }
    });
  }, []);

  useEffect(() => {
    selectedDriverRef.current = selectedDriver;
    if (
      selectedDriver != null &&
      API_BASE_URL &&
      (modeRef.current === 'replay' || modeRef.current === 'live')
    ) {
      fetch(`${API_BASE_URL}/api/pitwall/driver`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ driver: selectedDriver }),
      }).catch(() => {});
    }
  }, [selectedDriver]);

  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);

  const selectDriver = useCallback((driverNum) => {
    setSelectedDriver((prev) => {
      const next = prev === driverNum ? null : driverNum;
      selectedDriverRef.current = next;
      const targetDriver = next ?? standings[0]?.driver;
      if (targetDriver != null) {
        setLapTimes(lapHistoryRef.current[targetDriver] || []);
      }
      return next;
    });
  }, [standings]);

  const resetSessionState = useCallback((nextSessionMeta = null) => {
    driversRef.current = {};
    trackPathsRef.current = {};
    lapHistoryRef.current = {};
    driverLapTimestampsRef.current = {};
    setSelectedDriver(null);
    selectedDriverRef.current = null;
    setLapTimes([]);
    setStandings([]);
    setLap(nextSessionMeta?.start_lap || 0);
    setTrackStatus({ status: '1', label: 'GREEN' });

    sessionMetaRef.current = nextSessionMeta;
    if (nextSessionMeta) {
      setSessionInfo({
        id: nextSessionMeta.id,
        year: nextSessionMeta.year,
        track: nextSessionMeta.track,
        session_type: nextSessionMeta.session_type,
        session_name: nextSessionMeta.session_name,
        total_laps: nextSessionMeta.total_laps || 0,
      });
    } else {
      setSessionInfo(null);
    }
    setSessionVersion((v) => v + 1);
    notifyRenderListeners();
  }, [notifyRenderListeners]);

  const refreshLapTimesForUI = useCallback((activeStandings) => {
    const target = selectedDriverRef.current ?? activeStandings?.[0]?.driver;
    if (target != null && lapHistoryRef.current[target]) {
      setLapTimes([...lapHistoryRef.current[target]]);
    } else {
      setLapTimes([]);
    }
  }, []);

  const computeStandings = useCallback(() => {
    const drivers = driversRef.current;
    const entries = Object.values(drivers).filter(Boolean);
    if (entries.length === 0) return;

    // Sort by official position if available, else progress (lap + distance)
    entries.sort((a, b) => {
      const lapDiff = (b.lap || 0) - (a.lap || 0);
      if (lapDiff !== 0) return lapDiff;
      const distDiff = (b.distance || 0) - (a.distance || 0);
      if (Math.abs(distDiff) > 5) return distDiff;
      if (a.position > 0 && b.position > 0) return a.position - b.position;
      return (a.driver || 0) - (b.driver || 0);
    });

    const leader = entries[0];
    const leaderProgress = (leader.lap || 1) * 6000 + (leader.distance || 0);
    const maxLap = Math.max(...entries.map((d) => d.lap || 1));
    setLap(maxLap);

    const rows = entries.map((d, idx) => {
      const prog = (d.lap || 1) * 6000 + (d.distance || 0);
      const metersBehindLeader = Math.max(0, leaderProgress - prog);
      const avgSpeedMs = Math.max(45, (d.speed || 200) / 3.6);
      const gapS = idx === 0 ? 0 : metersBehindLeader / avgSpeedMs;
      return {
        pos: idx + 1,
        driver: d.driver,
        abbreviation: d.abbreviation,
        colour: d.colour,
        lap: d.lap,
        speed: d.speed,
        compound: d.compound,
        tyre_life: d.tyre_life,
        in_pit: Boolean(d.in_pit),
        gap: idx === 0 ? 'LEADER' : `+${gapS.toFixed(1)}s`,
      };
    });

    setStandings(rows);
    refreshLapTimesForUI(rows);
  }, [refreshLapTimesForUI]);

  const recordLapFromDelta = useCallback((driverNum, newLap, frameTimestamp, compound) => {
    const prev = driverLapTimestampsRef.current[driverNum];
    if (!prev) {
      driverLapTimestampsRef.current[driverNum] = { lap: newLap, timestamp: frameTimestamp };
      return;
    }

    if (newLap > prev.lap) {
      const dt = frameTimestamp - prev.timestamp;
      if (dt >= 15 && dt <= 300) {
        const list = lapHistoryRef.current[driverNum] || [];
        if (!list.some((item) => item.lap === prev.lap)) {
          const nextList = [
            ...list,
            {
              lap: prev.lap,
              time: parseFloat(dt.toFixed(3)),
              s1: null,
              s2: null,
              s3: null,
              compound: compound || null,
              is_pb: false,
            },
          ].slice(-40);
          lapHistoryRef.current[driverNum] = nextList;
        }
      }
      driverLapTimestampsRef.current[driverNum] = { lap: newLap, timestamp: frameTimestamp };
    }
  }, []);

  const processTelemetryFrame = useCallback((data) => {
    const driverNum = data.driver;
    if (driverNum == null) return;

    driversRef.current[driverNum] = data;

    if (!trackPathsRef.current[driverNum]) {
      trackPathsRef.current[driverNum] = [];
    }
    const path = trackPathsRef.current[driverNum];
    path.push({ x: data.x, y: data.y });
    if (path.length > TRAIL_MAX) {
      path.splice(0, path.length - TRAIL_MAX);
    }

    if (data.lap != null && data.timestamp != null) {
      recordLapFromDelta(driverNum, data.lap, data.timestamp, data.compound);
    }
  }, [recordLapFromDelta]);

  const handleControlEnvelope = useCallback((msg) => {
    const msgType = msg.type;
    if (msgType === 'session_init' && msg.session) {
      setMode(msg.session.source === 'openf1' ? 'live' : 'replay');
      resetSessionState(msg.session);
      return true;
    }

    if (msgType === 'track_status') {
      setTrackStatus({ status: msg.status || '1', label: msg.label || 'GREEN' });
      return true;
    }

    if (msgType === 'lap_complete') {
      const dnum = msg.driver;
      if (dnum != null) {
        const list = lapHistoryRef.current[dnum] || [];
        const filtered = list.filter((item) => item.lap !== msg.lap);
        filtered.push({
          lap: msg.lap,
          time: msg.time,
          s1: msg.s1 ?? null,
          s2: msg.s2 ?? null,
          s3: msg.s3 ?? null,
          compound: msg.compound ?? null,
          is_pb: Boolean(msg.is_pb),
        });
        filtered.sort((a, b) => a.lap - b.lap);
        lapHistoryRef.current[dnum] = filtered.slice(-40);
      }
      return true;
    }

    if (msgType === 'stream_state') {
      setStreamState({
        state: msg.state || 'idle',
        speed: msg.speed ?? 1.0,
        current_lap: msg.current_lap ?? 0,
        frame_count: msg.frame_count ?? 0,
        error: msg.error ?? null,
      });
      if (msg.state === 'loading') {
        setMode('loading');
      } else if (msg.state === 'idle') {
        if (Object.keys(driversRef.current).length === 0) {
          setMode('idle');
        }
      } else if (msg.state === 'running' || msg.state === 'paused') {
        if (modeRef.current === 'idle' || modeRef.current === 'loading' || modeRef.current === 'connecting') {
          setMode(sessionMetaRef.current?.source === 'openf1' ? 'live' : 'replay');
        }
      }
      return true;
    }

    return false;
  }, [resetSessionState]);

  // ── Playback & Stream Controls ──
  const togglePause = useCallback(async () => {
    if (!API_BASE_URL) return;
    const endpoint = streamState.state === 'paused' ? 'resume' : 'pause';
    await fetch(`${API_BASE_URL}/api/stream/${endpoint}`, { method: 'POST' });
  }, [streamState.state]);

  const setPlaybackSpeed = useCallback(async (newSpeed) => {
    if (!API_BASE_URL) return;
    await fetch(`${API_BASE_URL}/api/stream/speed`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ speed: newSpeed }),
    });
  }, []);

  const seekLap = useCallback(async (targetLap) => {
    if (!API_BASE_URL) return;
    await fetch(`${API_BASE_URL}/api/stream/seek`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ lap: targetLap }),
    });
  }, []);

  const stopStream = useCallback(async () => {
    if (API_BASE_URL) {
      await fetch(`${API_BASE_URL}/api/stream/stop`, { method: 'POST' });
    }
    resetSessionState(null);
    setActiveReplayFile(null);
    setStreamState({
      state: 'idle',
      speed: 1.0,
      current_lap: 0,
      frame_count: 0,
      error: null,
    });
    setMode(HAS_BACKEND ? 'idle' : 'offline');
  }, [resetSessionState]);

  const startBackendStream = useCallback(async (payload) => {
    if (!API_BASE_URL) {
      throw new Error('Backend URL is not configured.');
    }
    resetSessionState(null);
    setActiveReplayFile(payload.replay_file || null);
    setMode('loading');
    setStreamState({
      state: 'loading',
      speed: payload.speed || 1.0,
      current_lap: payload.start_lap || 1,
      frame_count: 0,
      error: null,
    });
    const res = await fetch(`${API_BASE_URL}/api/stream/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const errText = await res.text();
      setMode('idle');
      setStreamState((prev) => ({ ...prev, state: 'error', error: errText }));
      throw new Error(errText || 'Failed to start telemetry stream');
    }
  }, [resetSessionState]);

  // ── Standings refresh timer (throttled ~4 Hz) ──
  useEffect(() => {
    standingsTimer.current = setInterval(computeStandings, STANDINGS_INTERVAL_MS);
    return () => {
      if (standingsTimer.current) clearInterval(standingsTimer.current);
    };
  }, [computeStandings]);

  // ── WebSocket Lifecycle ──
  useEffect(() => {
    if (!HAS_BACKEND || !TELEMETRY_WS_URL) {
      return;
    }

    let cancelled = false;

    function connect() {
      if (cancelled) return;
      if (reconnectTimer.current) {
        clearTimeout(reconnectTimer.current);
        reconnectTimer.current = null;
      }

      try {
        const ws = new WebSocket(TELEMETRY_WS_URL);
        wsRef.current = ws;

        ws.onopen = () => {
          setConnected(true);
          if (modeRef.current === 'connecting' || modeRef.current === 'offline') {
            setMode('idle');
          }
        };

        ws.onmessage = (event) => {
          if (typeof event.data !== 'string') return;
          let payload;
          try {
            payload = JSON.parse(event.data);
          } catch {
            return;
          }
          if (!payload) return;

          const items = payload.type === 'batch' && Array.isArray(payload.items)
            ? payload.items
            : [payload];

          let updated = false;
          for (const data of items) {
            if (!data) continue;
            if (handleControlEnvelope(data)) {
              continue;
            }
            if (modeRef.current === 'idle' || modeRef.current === 'loading' || modeRef.current === 'connecting') {
              setMode(sessionMetaRef.current?.source === 'openf1' ? 'live' : 'replay');
            }
            processTelemetryFrame(data);
            updated = true;
          }
          if (updated) {
            notifyRenderListeners();
          }
        };

        ws.onclose = () => {
          setConnected(false);
          if (modeRef.current === 'connecting') {
            setMode('idle');
          }
          if (!cancelled) {
            reconnectTimer.current = setTimeout(connect, RECONNECT_MS);
          }
        };

        ws.onerror = () => {
          ws.close();
        };
      } catch {
        setConnected(false);
        if (!cancelled) {
          reconnectTimer.current = setTimeout(connect, RECONNECT_MS);
        }
      }
    }

    connect();

    return () => {
      cancelled = true;
      if (reconnectTimer.current) clearTimeout(reconnectTimer.current);
      if (wsRef.current) wsRef.current.close();
    };
  }, [handleControlEnvelope, notifyRenderListeners, processTelemetryFrame]);

  return {
    driversRef,
    trackPathsRef,
    sessionMetaRef,
    sessionVersion,
    subscribeRender,
    selectedDriver,
    selectDriver,
    connected,
    mode,
    sessionInfo,
    trackStatus,
    streamState,
    standings,
    lapTimes,
    lap,
    activeReplayFile,
    startBackendStream,
    stopStream,
    togglePause,
    setPlaybackSpeed,
    seekLap,
  };
}
