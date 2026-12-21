import { useState, useEffect, useRef, useCallback } from 'react';
import { API_BASE_URL, TELEMETRY_WS_URL, HAS_BACKEND } from '../config';

const RECONNECT_MS = 3000;
const TRAIL_MAX = 220;
const STANDINGS_INTERVAL_MS = 250;

// ─── Silverstone GP Circuit (approximated normalized coordinates) ───
const SILVERSTONE_WAYPOINTS = [
  [0.52, 0.18, 310, 8, 'Straight'], [0.50, 0.17, 315, 8, 'Straight'],
  [0.48, 0.16, 318, 8, 'Straight'], [0.46, 0.155, 310, 8, 'Straight'],
  [0.44, 0.15, 290, 7, '1'], [0.42, 0.148, 250, 6, '1'],
  [0.40, 0.15, 220, 5, '1'], [0.38, 0.155, 195, 4, '1'],
  [0.36, 0.165, 180, 4, '2'], [0.34, 0.18, 170, 3, '2'],
  [0.325, 0.195, 165, 3, '2'],
  [0.31, 0.215, 175, 4, '3'], [0.30, 0.235, 190, 4, '3'],
  [0.295, 0.26, 205, 5, 'Straight'], [0.29, 0.28, 220, 5, 'Straight'],
  [0.285, 0.30, 240, 6, 'Straight'],
  [0.28, 0.32, 230, 5, '4'], [0.275, 0.34, 195, 4, '4'],
  [0.27, 0.36, 160, 3, '5'], [0.275, 0.38, 145, 3, '5'],
  [0.285, 0.395, 140, 3, '5'],
  [0.30, 0.41, 155, 4, '6'], [0.32, 0.42, 175, 4, '6'],
  [0.34, 0.425, 200, 5, 'Straight'], [0.36, 0.43, 225, 5, 'Straight'],
  [0.38, 0.44, 250, 6, 'Straight'], [0.40, 0.45, 270, 7, 'Straight'],
  [0.42, 0.46, 285, 7, 'Straight'],
  [0.44, 0.47, 270, 6, '7'], [0.46, 0.485, 230, 5, '7'],
  [0.475, 0.50, 195, 4, '7'],
  [0.49, 0.515, 170, 3, '8'], [0.50, 0.535, 150, 3, '8'],
  [0.505, 0.555, 140, 3, '9'], [0.51, 0.575, 135, 3, '9'],
  [0.52, 0.59, 140, 3, '9'],
  [0.535, 0.60, 165, 4, 'Straight'], [0.55, 0.605, 195, 5, 'Straight'],
  [0.57, 0.61, 225, 6, 'Straight'], [0.59, 0.605, 255, 6, 'Straight'],
  [0.61, 0.595, 275, 7, 'Straight'], [0.63, 0.58, 290, 7, 'Straight'],
  [0.65, 0.565, 300, 8, 'Straight'],
  [0.67, 0.545, 290, 7, '10'], [0.685, 0.525, 275, 7, '10'],
  [0.695, 0.505, 265, 6, '10'],
  [0.70, 0.48, 280, 7, 'Straight'], [0.705, 0.46, 290, 7, 'Straight'],
  [0.71, 0.44, 265, 6, '11'], [0.72, 0.42, 235, 5, '11'],
  [0.735, 0.405, 210, 5, '12'], [0.745, 0.39, 225, 5, '12'],
  [0.755, 0.375, 245, 6, '13'], [0.76, 0.355, 220, 5, '13'],
  [0.765, 0.335, 235, 5, '14'], [0.77, 0.315, 250, 6, '14'],
  [0.775, 0.295, 270, 7, '15'], [0.775, 0.275, 285, 7, '15'],
  [0.77, 0.255, 295, 7, 'Straight'], [0.765, 0.235, 310, 8, 'Straight'],
  [0.755, 0.22, 318, 8, 'Straight'], [0.74, 0.21, 322, 8, 'Straight'],
  [0.72, 0.205, 325, 8, 'Straight'], [0.70, 0.20, 328, 8, 'Straight'],
  [0.68, 0.195, 330, 8, 'Straight'], [0.66, 0.19, 332, 8, 'Straight'],
  [0.64, 0.185, 320, 8, '16'], [0.62, 0.18, 290, 7, '16'],
  [0.605, 0.175, 260, 6, '16'],
  [0.59, 0.17, 230, 5, '17'], [0.58, 0.165, 195, 4, '17'],
  [0.57, 0.16, 160, 3, '17'], [0.565, 0.155, 140, 3, '18'],
  [0.56, 0.16, 130, 3, '18'], [0.555, 0.165, 135, 3, '18'],
  [0.55, 0.17, 155, 4, 'Straight'], [0.54, 0.175, 200, 5, 'Straight'],
  [0.53, 0.178, 260, 6, 'Straight'], [0.52, 0.18, 295, 7, 'Straight'],
];

export const DEMO_DRIVERS = [
  { driver: 1, abbreviation: 'VER', full_name: 'Max Verstappen', team: 'Red Bull Racing', colour: '#3671c6', compound: 'MEDIUM' },
  { driver: 4, abbreviation: 'NOR', full_name: 'Lando Norris', team: 'McLaren', colour: '#ff8700', compound: 'MEDIUM' },
  { driver: 81, abbreviation: 'PIA', full_name: 'Oscar Piastri', team: 'McLaren', colour: '#ff8700', compound: 'MEDIUM' },
  { driver: 16, abbreviation: 'LEC', full_name: 'Charles Leclerc', team: 'Ferrari', colour: '#e8002d', compound: 'SOFT' },
  { driver: 44, abbreviation: 'HAM', full_name: 'Lewis Hamilton', team: 'Mercedes', colour: '#27f4d2', compound: 'MEDIUM' },
  { driver: 63, abbreviation: 'RUS', full_name: 'George Russell', team: 'Mercedes', colour: '#27f4d2', compound: 'MEDIUM' },
  { driver: 55, abbreviation: 'SAI', full_name: 'Carlos Sainz', team: 'Ferrari', colour: '#e8002d', compound: 'SOFT' },
  { driver: 11, abbreviation: 'PER', full_name: 'Sergio Perez', team: 'Red Bull Racing', colour: '#3671c6', compound: 'HARD' },
  { driver: 14, abbreviation: 'ALO', full_name: 'Fernando Alonso', team: 'Aston Martin', colour: '#229971', compound: 'MEDIUM' },
  { driver: 18, abbreviation: 'STR', full_name: 'Lance Stroll', team: 'Aston Martin', colour: '#229971', compound: 'MEDIUM' },
  { driver: 10, abbreviation: 'GAS', full_name: 'Pierre Gasly', team: 'Alpine', colour: '#0993cc', compound: 'SOFT' },
  { driver: 31, abbreviation: 'OCO', full_name: 'Esteban Ocon', team: 'Alpine', colour: '#0993cc', compound: 'HARD' },
  { driver: 23, abbreviation: 'ALB', full_name: 'Alexander Albon', team: 'Williams', colour: '#00a3e0', compound: 'MEDIUM' },
  { driver: 2, abbreviation: 'SAR', full_name: 'Logan Sargeant', team: 'Williams', colour: '#00a3e0', compound: 'HARD' },
  { driver: 22, abbreviation: 'TSU', full_name: 'Yuki Tsunoda', team: 'Racing Bulls', colour: '#6692ff', compound: 'SOFT' },
  { driver: 3, abbreviation: 'RIC', full_name: 'Daniel Ricciardo', team: 'Racing Bulls', colour: '#6692ff', compound: 'MEDIUM' },
  { driver: 27, abbreviation: 'HUL', full_name: 'Nico Hulkenberg', team: 'Haas F1 Team', colour: '#b6babd', compound: 'MEDIUM' },
  { driver: 20, abbreviation: 'MAG', full_name: 'Kevin Magnussen', team: 'Haas F1 Team', colour: '#b6babd', compound: 'HARD' },
  { driver: 77, abbreviation: 'BOT', full_name: 'Valtteri Bottas', team: 'Kick Sauber', colour: '#52e252', compound: 'HARD' },
  { driver: 24, abbreviation: 'ZHO', full_name: 'Zhou Guanyu', team: 'Kick Sauber', colour: '#52e252', compound: 'SOFT' },
];

function interpolateWaypoints(waypoints, totalPoints) {
  const result = [];
  const n = waypoints.length;
  for (let i = 0; i < totalPoints; i++) {
    const t = (i / totalPoints) * n;
    const idx = Math.floor(t) % n;
    const next = (idx + 1) % n;
    const frac = t - Math.floor(t);
    const [x1, y1, s1, g1, turn1] = waypoints[idx];
    const [x2, y2, s2, g2] = waypoints[next];
    result.push({
      x: x1 + (x2 - x1) * frac,
      y: y1 + (y2 - y1) * frac,
      speed: Math.round(s1 + (s2 - s1) * frac),
      gear: frac < 0.5 ? g1 : g2,
      turn: turn1,
    });
  }
  return result;
}

const DEMO_FRAMES_PER_LAP = 600;
const DEMO_LAP = interpolateWaypoints(SILVERSTONE_WAYPOINTS, DEMO_FRAMES_PER_LAP);
const DEMO_LAP_DURATION_S = 90;
const DEMO_UPDATE_INTERVAL_MS = 50;

const DEMO_OUTLINE = SILVERSTONE_WAYPOINTS.map(([x, y]) => ({ x, y }));
const DEMO_CORNERS = (() => {
  const seen = new Set();
  const list = [];
  SILVERSTONE_WAYPOINTS.forEach(([x, y, , , turn], idx) => {
    if (turn !== 'Straight' && !seen.has(turn)) {
      seen.add(turn);
      list.push({
        number: parseInt(turn, 10),
        x,
        y,
        distance: Math.round((idx / SILVERSTONE_WAYPOINTS.length) * 5891),
      });
    }
  });
  return list;
})();

function generateDemoFrame(driverMeta, rankIndex, totalSelected, elapsedSeconds) {
  // Spread cars roughly 1.8s apart so positions reflect natural race order
  const gapS = rankIndex * 1.4;
  const driverElapsed = Math.max(0, elapsedSeconds + (totalSelected * 1.4) - gapS);
  const totalLapFraction = driverElapsed / DEMO_LAP_DURATION_S;
  const lap = Math.floor(totalLapFraction) + 1;
  const withinLapFraction = totalLapFraction - Math.floor(totalLapFraction);
  const exactIdx = withinLapFraction * DEMO_LAP.length;
  const frameIdx = Math.floor(exactIdx) % DEMO_LAP.length;
  const nextIdx = (frameIdx + 1) % DEMO_LAP.length;
  const subFrac = exactIdx - Math.floor(exactIdx);

  const f1 = DEMO_LAP[frameIdx];
  const f2 = DEMO_LAP[nextIdx];

  const x = f1.x + (f2.x - f1.x) * subFrac;
  const y = f1.y + (f2.y - f1.y) * subFrac;
  const speed = Math.round(f1.speed + (f2.speed - f1.speed) * subFrac);

  const rpm = Math.round(5500 + (speed / 335) * 9500);
  const throttle = speed > 200
    ? Math.min(100, Math.round((speed - 100) / 2.35))
    : Math.round(speed / 3.5);

  const prevIdx = (frameIdx - 1 + DEMO_LAP.length) % DEMO_LAP.length;
  const speedDrop = DEMO_LAP[prevIdx].speed - speed;
  const brake = speedDrop > 5 ? Math.min(100, Math.round(speedDrop * 3.5)) : 0;

  const speedDelta = speed - DEMO_LAP[prevIdx].speed;
  const gForce = parseFloat((speedDelta / 15).toFixed(2));
  const drs = f1.turn === 'Straight' && speed > 280 ? 2 : 0;

  return {
    type: 'telemetry',
    driver: driverMeta.driver,
    colour: driverMeta.colour,
    abbreviation: driverMeta.abbreviation,
    speed,
    rpm,
    gear: subFrac < 0.5 ? f1.gear : f2.gear,
    throttle,
    brake,
    drs,
    g_force: gForce,
    x,
    y,
    lap,
    turn: f1.turn,
    distance: Math.round(withinLapFraction * 5891),
    position: rankIndex + 1,
    compound: driverMeta.compound,
    tyre_life: lap,
    in_pit: false,
    track_status: '1',
    timestamp: driverElapsed,
  };
}

export default function useTelemetry() {
  // ── High-frequency data → refs (zero React re-renders) ──
  const driversRef = useRef({});
  const trackPathsRef = useRef({});
  const sessionMetaRef = useRef({
    id: 'demo-silverstone',
    source: 'demo',
    year: 2024,
    track: 'British Grand Prix (Demo)',
    session_type: 'R',
    session_name: 'Race Simulation',
    total_laps: 52,
    track_outline: DEMO_OUTLINE,
    corners: DEMO_CORNERS,
    drivers: DEMO_DRIVERS,
  });

  // Per-driver lap history: { [driverNum]: [{ lap, time, s1, s2, s3, compound, is_pb }] }
  const lapHistoryRef = useRef({});
  const driverLapTimestampsRef = useRef({});

  // ── Low-frequency reactive UI state ──
  const [selectedDriver, setSelectedDriver] = useState(null);
  const [connected, setConnected] = useState(false);
  const [mode, setMode] = useState(HAS_BACKEND ? 'connecting' : 'demo'); // 'live' | 'replay' | 'demo' | 'loading' | 'idle'
  const [sessionVersion, setSessionVersion] = useState(0);
  const [sessionInfo, setSessionInfo] = useState({
    id: 'demo-silverstone',
    year: 2024,
    track: 'British Grand Prix (Demo)',
    session_type: 'R',
    session_name: 'Race Simulation',
    total_laps: 52,
  });
  const [trackStatus, setTrackStatus] = useState({ status: '1', label: 'GREEN' });
  const [streamState, setStreamState] = useState({
    state: HAS_BACKEND ? 'idle' : 'running',
    speed: 1.0,
    current_lap: 1,
    frame_count: 0,
    error: null,
  });
  const [standings, setStandings] = useState([]);
  const [lapTimes, setLapTimes] = useState([]);
  const [lap, setLap] = useState(1);
  const [activeReplayFile, setActiveReplayFile] = useState(null);

  // ── Internal mutable refs ──
  const wsRef = useRef(null);
  const reconnectTimer = useRef(null);
  const demoTimer = useRef(null);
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
      modeRef.current !== 'demo' &&
      modeRef.current !== 'idle' &&
      modeRef.current !== 'connecting'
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

  // Demo simulation clock
  const demoStateRef = useRef({
    active: false,
    paused: false,
    speed: 1.0,
    simElapsedS: 0,
    lastTickMs: 0,
    drivers: DEMO_DRIVERS,
  });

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
    setLap(nextSessionMeta?.start_lap || 1);
    setTrackStatus({ status: '1', label: 'GREEN' });

    if (nextSessionMeta) {
      sessionMetaRef.current = nextSessionMeta;
      setSessionInfo({
        id: nextSessionMeta.id,
        year: nextSessionMeta.year,
        track: nextSessionMeta.track,
        session_type: nextSessionMeta.session_type,
        session_name: nextSessionMeta.session_name,
        total_laps: nextSessionMeta.total_laps || 0,
      });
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
      demoStateRef.current.active = false;
      if (demoTimer.current) {
        clearInterval(demoTimer.current);
        demoTimer.current = null;
      }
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
        current_lap: msg.current_lap ?? 1,
        frame_count: msg.frame_count ?? 0,
        error: msg.error ?? null,
      });
      if (msg.state === 'loading') {
        setMode('loading');
      } else if (msg.state === 'running' || msg.state === 'paused') {
        if (modeRef.current === 'demo' || modeRef.current === 'loading' || modeRef.current === 'connecting') {
          setMode(sessionMetaRef.current?.source === 'openf1' ? 'live' : 'replay');
        }
      }
      return true;
    }

    return false;
  }, [resetSessionState]);

  const stopDemoTimer = useCallback(() => {
    demoStateRef.current.active = false;
    if (demoTimer.current) {
      clearInterval(demoTimer.current);
      demoTimer.current = null;
    }
  }, []);

  const startDemoTimerLoop = useCallback((activeList = DEMO_DRIVERS, speed = 1.0) => {
    stopDemoTimer();
    demoStateRef.current = {
      active: true,
      paused: false,
      speed,
      simElapsedS: 0,
      lastTickMs: performance.now(),
      drivers: activeList,
    };

    demoTimer.current = setInterval(() => {
      const ds = demoStateRef.current;
      const now = performance.now();
      const dt = Math.min((now - ds.lastTickMs) / 1000, 0.25);
      ds.lastTickMs = now;
      if (ds.paused) return;

      ds.simElapsedS += dt * ds.speed;
      ds.drivers.forEach((driverMeta, idx) => {
        const frame = generateDemoFrame(driverMeta, idx, ds.drivers.length, ds.simElapsedS);
        processTelemetryFrame(frame);
      });
      notifyRenderListeners();
    }, DEMO_UPDATE_INTERVAL_MS);
  }, [notifyRenderListeners, processTelemetryFrame, stopDemoTimer]);

  const startDemoMode = useCallback((driverIds = 'all', speed = 1.0) => {
    stopDemoTimer();
    const selected =
      driverIds === 'all' || !Array.isArray(driverIds) || driverIds.length === 0
        ? DEMO_DRIVERS
        : DEMO_DRIVERS.filter((d) => driverIds.includes(d.driver));

    const activeList = selected.length > 0 ? selected : DEMO_DRIVERS;
    const demoMeta = {
      id: `demo-silverstone-${Date.now()}`,
      source: 'demo',
      year: 2024,
      track: 'British Grand Prix (Demo)',
      session_type: 'R',
      session_name: 'Race Simulation',
      total_laps: 52,
      track_outline: DEMO_OUTLINE,
      corners: DEMO_CORNERS,
      drivers: activeList,
    };

    resetSessionState(demoMeta);
    setActiveReplayFile(null);
    setMode('demo');
    setStreamState({ state: 'running', speed, current_lap: 1, frame_count: 0, error: null });
    startDemoTimerLoop(activeList, speed);
  }, [resetSessionState, startDemoTimerLoop, stopDemoTimer]);

  // ── Playback & Stream Controls (unified across Backend & Demo) ──
  const togglePause = useCallback(async () => {
    if (modeRef.current === 'demo') {
      demoStateRef.current.paused = !demoStateRef.current.paused;
      demoStateRef.current.lastTickMs = performance.now();
      setStreamState((prev) => ({
        ...prev,
        state: demoStateRef.current.paused ? 'paused' : 'running',
      }));
      return;
    }
    if (!API_BASE_URL) return;
    const endpoint = streamState.state === 'paused' ? 'resume' : 'pause';
    await fetch(`${API_BASE_URL}/api/stream/${endpoint}`, { method: 'POST' });
  }, [streamState.state]);

  const setPlaybackSpeed = useCallback(async (newSpeed) => {
    if (modeRef.current === 'demo') {
      demoStateRef.current.speed = newSpeed;
      setStreamState((prev) => ({ ...prev, speed: newSpeed }));
      return;
    }
    if (!API_BASE_URL) return;
    await fetch(`${API_BASE_URL}/api/stream/speed`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ speed: newSpeed }),
    });
  }, []);

  const seekLap = useCallback(async (targetLap) => {
    if (modeRef.current === 'demo') {
      demoStateRef.current.simElapsedS = Math.max(0, (targetLap - 1) * DEMO_LAP_DURATION_S);
      demoStateRef.current.lastTickMs = performance.now();
      return;
    }
    if (!API_BASE_URL) return;
    await fetch(`${API_BASE_URL}/api/stream/seek`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ lap: targetLap }),
    });
  }, []);

  const stopStream = useCallback(async () => {
    if (modeRef.current === 'demo') {
      stopDemoTimer();
      setStreamState((prev) => ({ ...prev, state: 'idle' }));
      return;
    }
    if (!API_BASE_URL) return;
    await fetch(`${API_BASE_URL}/api/stream/stop`, { method: 'POST' });
    setActiveReplayFile(null);
    setMode('idle');
  }, [stopDemoTimer]);

  const startBackendStream = useCallback(async (payload) => {
    if (!API_BASE_URL) {
      startDemoMode(payload.drivers, payload.speed || 1.0);
      return;
    }
    stopDemoTimer();
    resetSessionState();
    setActiveReplayFile(payload.replay_file || null);
    setMode('loading');
    setStreamState({ state: 'loading', speed: payload.speed || 1.0, current_lap: payload.start_lap || 1, frame_count: 0, error: null });
    const res = await fetch(`${API_BASE_URL}/api/stream/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const errText = await res.text();
      setStreamState((prev) => ({ ...prev, state: 'error', error: errText }));
    }
  }, [resetSessionState, startDemoMode, stopDemoTimer]);

  // ── Standings refresh timer (throttled ~4 Hz) ──
  useEffect(() => {
    standingsTimer.current = setInterval(computeStandings, STANDINGS_INTERVAL_MS);
    return () => {
      if (standingsTimer.current) clearInterval(standingsTimer.current);
    };
  }, [computeStandings]);

  // ── WebSocket + Demo Lifecycle ──
  useEffect(() => {
    if (!HAS_BACKEND || !TELEMETRY_WS_URL) {
      startDemoTimerLoop(DEMO_DRIVERS, 1.0);
      return () => stopDemoTimer();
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
              if (
                data.type === 'stream_state' &&
                data.state === 'idle' &&
                !demoStateRef.current.active &&
                Object.keys(driversRef.current).length === 0
              ) {
                startDemoMode('all', 1.0);
              }
              continue;
            }
            if (demoStateRef.current.active) {
              stopDemoTimer();
              resetSessionState();
              setMode('replay');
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
          if (!demoStateRef.current.active && !cancelled) {
            startDemoMode('all', 1.0);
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
        if (!demoStateRef.current.active) {
          startDemoMode('all', 1.0);
        }
        if (!cancelled) {
          reconnectTimer.current = setTimeout(connect, RECONNECT_MS);
        }
      }
    }

    connect();

    return () => {
      cancelled = true;
      stopDemoTimer();
      if (reconnectTimer.current) clearTimeout(reconnectTimer.current);
      if (wsRef.current) wsRef.current.close();
    };
  }, [handleControlEnvelope, notifyRenderListeners, processTelemetryFrame, resetSessionState, startDemoMode, startDemoTimerLoop, stopDemoTimer]);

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
    startDemoMode,
    stopStream,
    togglePause,
    setPlaybackSpeed,
    seekLap,
  };
}
