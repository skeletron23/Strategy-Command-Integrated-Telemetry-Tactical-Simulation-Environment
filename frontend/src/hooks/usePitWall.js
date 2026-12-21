import { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import { API_BASE_URL, PITWALL_WS_URL, HAS_BACKEND } from '../config';

const BASE_RECONNECT_MS = 3000;
const MAX_RECONNECT_MS = 15000;
const RADIO_LIMIT = 80;

const DEFAULT_REPLAY_LAPS = {
  '2023_dutch_grand_prix_r.jsonl.gz': 35,
  '2024_british_grand_prix_r.jsonl.gz': 27,
  '2025_british_grand_prix_r.jsonl.gz': 25,
  '2026_australian_grand_prix_r.jsonl.gz': 20,
  '2026_british_grand_prix_r.jsonl.gz': 25,
};

function makeRadioKey(entry) {
  if (entry?.id) return String(entry.id);
  return `${entry?.driver ?? 'x'}-${entry?.lap ?? 0}-${entry?.trigger_type ?? 'msg'}-${entry?.timestamp ?? ''}-${(entry?.message || '').slice(0, 24)}`;
}

async function parseJsonOrError(res) {
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  if (!res.ok) {
    if (res.status === 429) {
      throw new Error('Backend concurrency limit reached (429). Wait a few seconds and try again.');
    }
    const detail = data?.detail;
    const msg =
      typeof detail === 'string'
        ? detail
        : detail?.error || data?.error || text || `Request failed (${res.status})`;
    throw new Error(msg);
  }
  return data;
}

export default function usePitWall({
  selectedDriver,
  mode,
  sessionInfo,
  lap,
  standings,
  activeReplayFile,
}) {
  const isStreamActive = mode === 'replay' || mode === 'live';

  const [pitwallConnected, setPitwallConnected] = useState(false);
  const [pitwallStatus, setPitwallStatus] = useState(null);
  const [cachedReplays, setCachedReplays] = useState([]);
  const [activePlan, setActivePlan] = useState('PLAN A');
  const [referenceDriver, setReferenceDriver] = useState(null);

  const [radioLog, setRadioLog] = useState([]);
  const [latestUpdate, setLatestUpdate] = useState(null);
  const [tyreAlerts, setTyreAlerts] = useState({});

  // Point-in-time replay selector used when no live stream is active
  const [inspectReplayFile, setInspectReplayFile] = useState('2024_british_grand_prix_r.jsonl.gz');
  const [inspectLap, setInspectLap] = useState(27);
  const [inspectDriver, setInspectDriver] = useState(44);

  // Briefing (tyres + strategy + coaching + ops)
  const [briefing, setBriefing] = useState(null);
  const [briefingLoading, setBriefingLoading] = useState(false);
  const [briefingError, setBriefingError] = useState(null);

  // Chat state per thread key
  const [chatThreads, setChatThreads] = useState({});
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState(null);

  // Track map corner highlight
  const [highlightedCorner, setHighlightedCorner] = useState(null);

  // Evals, debrief, model metrics, RAG
  const [modelMetrics, setModelMetrics] = useState(null);
  const [evalRuns, setEvalRuns] = useState([]);
  const [evalsLoading, setEvalsLoading] = useState(false);
  const [validateResult, setValidateResult] = useState(null);
  const [validating, setValidating] = useState(false);
  const [validateError, setValidateError] = useState(null);
  const [debriefResult, setDebriefResult] = useState(null);
  const [debriefing, setDebriefing] = useState(false);
  const [debriefError, setDebriefError] = useState(null);

  const wsRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const reconnectAttemptRef = useRef(0);
  const briefingAbortRef = useRef(null);
  const effectiveDriverRef = useRef(null);

  const effectiveDriver = useMemo(() => {
    if (isStreamActive) {
      return selectedDriver ?? standings?.[0]?.driver ?? pitwallStatus?.active_driver ?? null;
    }
    return selectedDriver ?? inspectDriver ?? 44;
  }, [isStreamActive, selectedDriver, standings, pitwallStatus, inspectDriver]);

  useEffect(() => {
    effectiveDriverRef.current = effectiveDriver;
  }, [effectiveDriver]);

  const threadKey = useMemo(() => {
    const sessKey = isStreamActive
      ? sessionInfo?.id || activeReplayFile || 'live'
      : inspectReplayFile || 'pit';
    return `${sessKey}:${effectiveDriver ?? 'none'}`;
  }, [isStreamActive, sessionInfo?.id, activeReplayFile, inspectReplayFile, effectiveDriver]);

  const chatMessages = chatThreads[threadKey] || [];

  const appendRadioEntry = useCallback((entry) => {
    if (!entry) return;
    const key = makeRadioKey(entry);
    setRadioLog((prev) => {
      if (prev.some((item) => makeRadioKey(item) === key)) {
        return prev;
      }
      return [entry, ...prev].slice(0, RADIO_LIMIT);
    });
  }, []);

  // Boot: load status, cached replays, model metrics, evals when HAS_BACKEND is true
  useEffect(() => {
    if (!HAS_BACKEND || !API_BASE_URL) return;
    let cancelled = false;

    fetch(`${API_BASE_URL}/api/pitwall/status`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (cancelled || !data) return;
        setPitwallStatus(data);
        if (data.active_plan) setActivePlan(data.active_plan);
        if (data.reference_driver != null) setReferenceDriver(data.reference_driver);
      })
      .catch(() => {});

    fetch(`${API_BASE_URL}/api/sessions/cached`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (cancelled || !data?.sessions) return;
        setCachedReplays(data.sessions);
        if (data.sessions.length > 0) {
          const preferred =
            data.sessions.find((s) => s.file === '2024_british_grand_prix_r.jsonl.gz') ||
            data.sessions[0];
          if (preferred?.file) {
            setInspectReplayFile((prev) => prev || preferred.file);
          }
        }
      })
      .catch(() => {});

    fetch(`${API_BASE_URL}/api/pitwall/model/metrics`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!cancelled && data) setModelMetrics(data);
      })
      .catch(() => {});

    fetch(`${API_BASE_URL}/api/pitwall/evals?limit=20`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!cancelled && data?.eval_runs) setEvalRuns(data.eval_runs);
      })
      .catch(() => {});

    return () => {
      cancelled = true;
    };
  }, []);

  // Fetch initial radio log when backend stream starts
  useEffect(() => {
    if (!HAS_BACKEND || !API_BASE_URL || !isStreamActive) return;
    let cancelled = false;
    fetch(`${API_BASE_URL}/api/pitwall/radio?limit=30`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (cancelled || !data) return;
        const items = Array.isArray(data) ? data : data.radio || data.items || [];
        if (items.length > 0) {
          setRadioLog(items.slice().reverse().slice(0, RADIO_LIMIT));
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [isStreamActive, sessionInfo?.id]);

  // Clear highlight when session changes
  useEffect(() => {
    setHighlightedCorner(null);
  }, [sessionInfo?.id, effectiveDriver]);

  // Refresh briefing (tyres + strategy + coaching + ops)
  const refreshBriefing = useCallback(async () => {
    if (!HAS_BACKEND || !API_BASE_URL || effectiveDriver == null) return;

    if (briefingAbortRef.current) {
      briefingAbortRef.current.abort();
    }
    const controller = new AbortController();
    briefingAbortRef.current = controller;

    setBriefingLoading(true);
    setBriefingError(null);

    try {
      const params = new URLSearchParams({ driver: String(effectiveDriver) });
      if (referenceDriver != null) {
        params.set('reference_driver', String(referenceDriver));
      }
      if (!isStreamActive) {
        if (!inspectReplayFile) {
          setBriefingLoading(false);
          return;
        }
        params.set('replay_file', inspectReplayFile);
        params.set('lap', String(inspectLap || 27));
      }

      const res = await fetch(`${API_BASE_URL}/api/pitwall/briefing?${params}`, {
        signal: controller.signal,
      });
      const data = await parseJsonOrError(res);
      if (controller.signal.aborted) return;

      setBriefing(data);
      if (data?.active_plan) setActivePlan(data.active_plan);

      if (data?.driver?.driver != null) {
        const dNum = data.driver.driver;
        setTyreAlerts((prev) => ({
          ...prev,
          [dNum]: {
            recommended_action: data?.strategy?.recommended_action,
            box_this_lap: Boolean(data?.strategy?.box_this_lap),
            cliff_probability_next_2l: data?.tyres?.cliff_probability_next_2l,
            cliff_lap_est: data?.tyres?.cliff_lap_estimate,
            tyre_health_pct: data?.tyres?.tyre_health_pct,
            pit_window: data?.strategy?.pit_window,
            lap: data?.current_lap,
          },
        }));
      }
    } catch (err) {
      if (err?.name === 'AbortError') return;
      setBriefingError(err.message || 'Failed to load Pit Wall briefing');
    } finally {
      if (!controller.signal.aborted) {
        setBriefingLoading(false);
      }
    }
  }, [
    effectiveDriver,
    referenceDriver,
    isStreamActive,
    inspectReplayFile,
    inspectLap,
  ]);

  const streamLap = isStreamActive ? lap : null;

  // Auto-refresh briefing on driver/lap/replay changes when backend is available
  useEffect(() => {
    if (!HAS_BACKEND || !API_BASE_URL || effectiveDriver == null) return;
    refreshBriefing();
    return () => {
      if (briefingAbortRef.current) {
        briefingAbortRef.current.abort();
      }
    };
  }, [
    effectiveDriver,
    referenceDriver,
    isStreamActive,
    inspectReplayFile,
    inspectLap,
    streamLap,
    refreshBriefing,
  ]);

  // WebSocket /ws/pitwall lifecycle (only when HAS_BACKEND is true)
  useEffect(() => {
    if (!HAS_BACKEND || !PITWALL_WS_URL) return;

    let cancelled = false;

    function connect() {
      if (cancelled) return;
      if (reconnectTimerRef.current) {
        clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }

      try {
        const ws = new WebSocket(PITWALL_WS_URL);
        wsRef.current = ws;

        ws.onopen = () => {
          reconnectAttemptRef.current = 0;
          setPitwallConnected(true);
        };

        ws.onmessage = (event) => {
          if (typeof event.data !== 'string') return;
          let msg;
          try {
            msg = JSON.parse(event.data);
          } catch {
            return;
          }
          if (!msg?.type) return;

          if (msg.type === 'pitwall_status') {
            setPitwallStatus(msg);
            if (msg.active_plan) setActivePlan(msg.active_plan);
            if (msg.reference_driver !== undefined) setReferenceDriver(msg.reference_driver);
            return;
          }

          if (msg.type === 'pitwall_radio') {
            appendRadioEntry(msg);
            if (msg.active_plan) setActivePlan(msg.active_plan);
            return;
          }

          if (msg.type === 'pitwall_plan_change') {
            if (msg.active_plan) setActivePlan(msg.active_plan);
            return;
          }

          if (msg.type === 'pitwall_update') {
            setLatestUpdate(msg);
            if (msg.active_plan) setActivePlan(msg.active_plan);
            if (msg.driver != null) {
              setTyreAlerts((prev) => ({
                ...prev,
                [msg.driver]: {
                  recommended_action: msg.recommended_action,
                  box_this_lap: String(msg.recommended_action || '').startsWith('BOX'),
                  cliff_lap_est: msg.cliff_lap_est,
                  tyre_health_pct: msg.tyre_health_pct,
                  pit_window: msg.pit_window,
                  lap: msg.lap,
                },
              }));
            }
            if (msg.driver === effectiveDriverRef.current) {
              refreshBriefing();
            }
          }
        };

        ws.onclose = () => {
          setPitwallConnected(false);
          if (!cancelled) {
            const delay = Math.min(
              MAX_RECONNECT_MS,
              BASE_RECONNECT_MS * Math.pow(1.5, reconnectAttemptRef.current)
            );
            reconnectAttemptRef.current += 1;
            reconnectTimerRef.current = setTimeout(connect, delay);
          }
        };

        ws.onerror = () => {
          ws.close();
        };
      } catch {
        setPitwallConnected(false);
      }
    }

    connect();

    return () => {
      cancelled = true;
      if (reconnectTimerRef.current) clearTimeout(reconnectTimerRef.current);
      if (wsRef.current) wsRef.current.close();
    };
  }, [appendRadioEntry, refreshBriefing]);

  const updateReferenceDriver = useCallback(async (nextRefDriver) => {
    const parsed = nextRefDriver === '' || nextRefDriver == null ? null : Number(nextRefDriver);
    setReferenceDriver(parsed);
    if (!HAS_BACKEND || !API_BASE_URL || !isStreamActive || effectiveDriver == null) return;
    try {
      await fetch(`${API_BASE_URL}/api/pitwall/driver`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          driver: effectiveDriver,
          reference_driver: parsed,
        }),
      });
    } catch {
      // best-effort sync
    }
  }, [isStreamActive, effectiveDriver]);

  const sendChat = useCallback(async (question) => {
    const trimmed = (question || '').trim();
    if (!trimmed || !HAS_BACKEND || !API_BASE_URL) return;

    const userMsg = {
      id: `user-${Date.now()}`,
      role: 'user',
      message: trimmed,
      timestamp: new Date().toISOString(),
    };

    const currentThreadKey = threadKey;
    setChatThreads((prev) => ({
      ...prev,
      [currentThreadKey]: [...(prev[currentThreadKey] || []), userMsg],
    }));
    setChatLoading(true);
    setChatError(null);

    try {
      const payload = {
        question: trimmed,
        driver: effectiveDriver ?? undefined,
      };
      if (referenceDriver != null) {
        payload.reference_driver = referenceDriver;
      }
      // Omit replay_file & lap during an active replay stream so backend uses live RaceState
      if (!isStreamActive) {
        payload.replay_file = inspectReplayFile;
        payload.lap = Number(inspectLap) || 27;
      }

      const res = await fetch(`${API_BASE_URL}/api/pitwall/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await parseJsonOrError(res);

      if (data?.active_plan) setActivePlan(data.active_plan);

      const assistantMsg = {
        id: `ai-${Date.now()}`,
        role: 'assistant',
        ...data,
        timestamp: new Date().toISOString(),
      };
      setChatThreads((prev) => ({
        ...prev,
        [currentThreadKey]: [...(prev[currentThreadKey] || []), assistantMsg],
      }));
    } catch (err) {
      setChatError(err.message || 'Race engineer chat failed');
    } finally {
      setChatLoading(false);
    }
  }, [threadKey, effectiveDriver, referenceDriver, isStreamActive, inspectReplayFile, inspectLap]);

  const refreshEvals = useCallback(async () => {
    if (!HAS_BACKEND || !API_BASE_URL) return;
    setEvalsLoading(true);
    try {
      const [evalRes, metricsRes] = await Promise.all([
        fetch(`${API_BASE_URL}/api/pitwall/evals?limit=20`),
        fetch(`${API_BASE_URL}/api/pitwall/model/metrics`),
      ]);
      if (evalRes.ok) {
        const evalData = await evalRes.json();
        setEvalRuns(evalData?.eval_runs || []);
      }
      if (metricsRes.ok) {
        const metricsData = await metricsRes.json();
        setModelMetrics(metricsData);
      }
    } catch {
      // ignore background refresh failures
    } finally {
      setEvalsLoading(false);
    }
  }, []);

  const runValidation = useCallback(async ({
    replayFile,
    driver,
    startLap = 5,
    endLap = null,
    stepLaps = 2,
  }) => {
    if (!HAS_BACKEND || !API_BASE_URL) return;
    setValidating(true);
    setValidateError(null);
    try {
      const body = {
        replay_file: replayFile,
        driver: Number(driver),
        start_lap: Number(startLap) || 5,
        step_laps: Number(stepLaps) || 2,
        persist_firestore: true,
      };
      if (endLap != null && endLap !== '') body.end_lap = Number(endLap);
      if (referenceDriver != null) body.reference_driver = referenceDriver;

      const res = await fetch(`${API_BASE_URL}/api/pitwall/validate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await parseJsonOrError(res);
      setValidateResult(data);
      refreshEvals();
    } catch (err) {
      setValidateError(err.message || 'Causal backtest failed');
    } finally {
      setValidating(false);
    }
  }, [referenceDriver, refreshEvals]);

  const runDebrief = useCallback(async ({ replayFile, driver }) => {
    if (!HAS_BACKEND || !API_BASE_URL) return;
    setDebriefing(true);
    setDebriefError(null);
    try {
      const body = {
        replay_file: replayFile,
        driver: Number(driver),
        index_to_rag: true,
        persist_firestore: true,
      };
      if (referenceDriver != null) body.reference_driver = referenceDriver;

      const res = await fetch(`${API_BASE_URL}/api/pitwall/debrief`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await parseJsonOrError(res);
      setDebriefResult(data);
    } catch (err) {
      setDebriefError(err.message || 'Debrief generation failed');
    } finally {
      setDebriefing(false);
    }
  }, [referenceDriver]);

  const searchRag = useCallback(async (query, k = 3) => {
    if (!HAS_BACKEND || !API_BASE_URL || !query.trim()) return null;
    const params = new URLSearchParams({ q: query.trim(), k: String(k) });
    const res = await fetch(`${API_BASE_URL}/api/pitwall/rag?${params}`);
    return parseJsonOrError(res);
  }, []);

  const handleSelectInspectReplay = useCallback((file) => {
    setInspectReplayFile(file);
    if (DEFAULT_REPLAY_LAPS[file]) {
      setInspectLap(DEFAULT_REPLAY_LAPS[file]);
    }
  }, []);

  const cornerDeltas = useMemo(() => {
    if (briefing?.coaching?.all_corners?.length) return briefing.coaching.all_corners;
    if (briefing?.coaching?.top_loss_corners?.length) return briefing.coaching.top_loss_corners;
    if (latestUpdate?.top_loss_corners?.length) return latestUpdate.top_loss_corners;
    return [];
  }, [briefing, latestUpdate]);

  return {
    hasBackend: HAS_BACKEND && Boolean(API_BASE_URL),
    isStreamActive,
    pitwallConnected,
    pitwallStatus,
    cachedReplays,
    activePlan,
    effectiveDriver,
    referenceDriver,
    updateReferenceDriver,
    radioLog,
    latestUpdate,
    tyreAlerts,
    briefing,
    briefingLoading,
    briefingError,
    refreshBriefing,
    chatMessages,
    chatLoading,
    chatError,
    sendChat,
    highlightedCorner,
    setHighlightedCorner,
    cornerDeltas,
    modelMetrics,
    evalRuns,
    evalsLoading,
    refreshEvals,
    validateResult,
    validating,
    validateError,
    runValidation,
    debriefResult,
    debriefing,
    debriefError,
    runDebrief,
    searchRag,
    inspectReplayFile,
    setInspectReplayFile: handleSelectInspectReplay,
    inspectLap,
    setInspectLap,
    inspectDriver,
    setInspectDriver,
  };
}
