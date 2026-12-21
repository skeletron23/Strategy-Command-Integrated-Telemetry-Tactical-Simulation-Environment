import React, { useRef, useEffect, useState } from 'react';

const DOT_RADIUS = 5.5;
const GLOW_RADIUS = 11;
const SELECTED_GLOW = 17;
const CLICK_THRESHOLD_PX = 22;

export default function TrackMap({
  driversRef,
  trackPathsRef,
  sessionMetaRef,
  sessionVersion,
  subscribeRender,
  trackName,
  selectedDriver,
  selectDriver,
  mode,
  trackStatus,
  highlightedCorner = null,
  cornerDeltas = null,
  onOpenLauncher,
}) {
  const trackCanvasRef = useRef(null);
  const carCanvasRef = useRef(null);
  const wrapperRef = useRef(null);
  const locationRef = useRef(null);

  const [showCorners, setShowCorners] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showTrail, setShowTrail] = useState(true);

  const selectedRef = useRef(selectedDriver);
  const selectRef = useRef(selectDriver);
  const modeRef = useRef(mode);
  const statusRef = useRef(trackStatus);
  const flagsRef = useRef({ showCorners, showLabels, showTrail });
  const highlightedCornerRef = useRef(highlightedCorner);
  const cornerDeltasRef = useRef(cornerDeltas);

  const redrawTrackRef = useRef(() => {});
  const redrawCarsRef = useRef(() => {});
  const lastLocTextRef = useRef('');

  useEffect(() => {
    selectedRef.current = selectedDriver;
    redrawCarsRef.current();
  }, [selectedDriver]);

  useEffect(() => {
    selectRef.current = selectDriver;
  }, [selectDriver]);

  useEffect(() => {
    modeRef.current = mode;
    redrawCarsRef.current();
  }, [mode]);

  useEffect(() => {
    statusRef.current = trackStatus;
    redrawTrackRef.current();
  }, [trackStatus]);

  useEffect(() => {
    flagsRef.current = { showCorners, showLabels, showTrail };
    redrawTrackRef.current();
    redrawCarsRef.current();
  }, [showCorners, showLabels, showTrail]);

  useEffect(() => {
    highlightedCornerRef.current = highlightedCorner;
    cornerDeltasRef.current = cornerDeltas;
    redrawTrackRef.current();
  }, [highlightedCorner, cornerDeltas]);

  useEffect(() => {
    redrawTrackRef.current();
    redrawCarsRef.current();
  }, [sessionVersion]);

  useEffect(() => {
    const trackCanvas = trackCanvasRef.current;
    const carCanvas = carCanvasRef.current;
    const wrapper = wrapperRef.current;
    if (!trackCanvas || !carCanvas || !wrapper) return;

    const trackCtx = trackCanvas.getContext('2d');
    const carCtx = carCanvas.getContext('2d');

    let cssW = 0;
    let cssH = 0;
    let maxDrawArea = 0;
    let offsetX = 0;
    let offsetY = 0;
    let openf1OutlineCounter = 0;
    const PADDING = 34;

    function recomputeMapping() {
      const usableWidth = Math.max(40, cssW - PADDING * 2);
      const usableHeight = Math.max(40, cssH - PADDING * 2);
      maxDrawArea = Math.min(usableWidth, usableHeight);
      offsetX = (cssW - maxDrawArea) / 2;
      offsetY = (cssH - maxDrawArea) / 2;
    }

    function toScreen(pt) {
      return {
        x: offsetX + pt.x * maxDrawArea,
        y: offsetY + (1.0 - pt.y) * maxDrawArea,
      };
    }

    function drawStaticTrack() {
      if (cssW === 0 || cssH === 0) return;
      trackCtx.clearRect(0, 0, cssW, cssH);

      const meta = sessionMetaRef.current;
      let outline = meta?.track_outline;

      if (!outline || outline.length < 10) {
        const tp = trackPathsRef.current;
        let best = null;
        if (tp) {
          for (const p of Object.values(tp)) {
            if (!best || p.length > best.length) best = p;
          }
        }
        outline = best;
      }

      if (!outline || outline.length < 2) return;

      const statusCode = statusRef.current?.status || '1';
      let ribbonColor = '#2a323d';
      if (statusCode === '4' || statusCode === '2' || statusCode === '6') {
        ribbonColor = 'rgba(255, 193, 7, 0.35)';
      } else if (statusCode === '5') {
        ribbonColor = 'rgba(225, 6, 0, 0.4)';
      }

      const isClosedLoop = Boolean(meta?.track_outline && meta.track_outline.length >= 10);

      trackCtx.beginPath();
      const first = toScreen(outline[0]);
      trackCtx.moveTo(first.x, first.y);
      for (let i = 1; i < outline.length; i++) {
        const p = toScreen(outline[i]);
        trackCtx.lineTo(p.x, p.y);
      }
      if (isClosedLoop) trackCtx.closePath();
      trackCtx.strokeStyle = ribbonColor;
      trackCtx.lineWidth = 8;
      trackCtx.lineCap = 'round';
      trackCtx.lineJoin = 'round';
      trackCtx.stroke();

      trackCtx.beginPath();
      trackCtx.moveTo(first.x, first.y);
      for (let i = 1; i < outline.length; i++) {
        const p = toScreen(outline[i]);
        trackCtx.lineTo(p.x, p.y);
      }
      if (isClosedLoop) trackCtx.closePath();
      trackCtx.strokeStyle = '#151b23';
      trackCtx.lineWidth = 4;
      trackCtx.stroke();

      if (isClosedLoop && outline.length > 2) {
        const p0 = toScreen(outline[0]);
        const p1 = toScreen(outline[1]);
        const angle = Math.atan2(p1.y - p0.y, p1.x - p0.x) + Math.PI / 2;
        trackCtx.save();
        trackCtx.translate(p0.x, p0.y);
        trackCtx.rotate(angle);
        trackCtx.strokeStyle = '#ffffff';
        trackCtx.lineWidth = 2.5;
        trackCtx.beginPath();
        trackCtx.moveTo(-7, 0);
        trackCtx.lineTo(7, 0);
        trackCtx.stroke();
        trackCtx.restore();
      }

      const corners = meta?.corners;
      const deltasByCorner = new Map();
      if (Array.isArray(cornerDeltasRef.current)) {
        for (const item of cornerDeltasRef.current) {
          if (item?.corner != null) deltasByCorner.set(Number(item.corner), item);
        }
      }
      const activeHighlight = highlightedCornerRef.current;

      if (Array.isArray(corners) && corners.length > 0) {
        trackCtx.font = '600 9px "JetBrains Mono", monospace';
        trackCtx.textAlign = 'center';
        trackCtx.textBaseline = 'middle';
        for (const c of corners) {
          if (c.x == null || c.y == null) continue;
          const cornerNum = Number(c.number);
          const isHighlighted = activeHighlight != null && cornerNum === Number(activeHighlight);
          const cDelta = deltasByCorner.get(cornerNum);
          const isLoss = cDelta && cDelta.delta_s > 0.15;

          if (!flagsRef.current.showCorners && !isHighlighted) continue;

          const cp = toScreen(c);

          if (isHighlighted) {
            trackCtx.beginPath();
            trackCtx.arc(cp.x, cp.y, 16, 0, Math.PI * 2);
            trackCtx.fillStyle = 'rgba(255, 140, 0, 0.28)';
            trackCtx.fill();

            trackCtx.beginPath();
            trackCtx.arc(cp.x, cp.y, 10, 0, Math.PI * 2);
            trackCtx.fillStyle = 'rgba(255, 82, 82, 0.9)';
            trackCtx.fill();
            trackCtx.strokeStyle = '#ffd43b';
            trackCtx.lineWidth = 2;
            trackCtx.stroke();

            trackCtx.fillStyle = '#ffffff';
            trackCtx.font = '700 9px "JetBrains Mono", monospace';
            trackCtx.fillText(String(c.number), cp.x, cp.y + 0.5);

            if (cDelta?.delta_s != null) {
              const badgeText = `T${c.number} ${cDelta.delta_s >= 0 ? '+' : ''}${cDelta.delta_s.toFixed(2)}s`;
              trackCtx.font = '700 10px "JetBrains Mono", monospace';
              trackCtx.fillStyle = '#ffd43b';
              trackCtx.textAlign = 'left';
              trackCtx.fillText(badgeText, cp.x + 14, cp.y + 1);
              trackCtx.textAlign = 'center';
            }
          } else {
            trackCtx.beginPath();
            trackCtx.arc(cp.x, cp.y, 7, 0, Math.PI * 2);
            trackCtx.fillStyle = isLoss ? 'rgba(255, 140, 0, 0.24)' : 'rgba(10, 14, 20, 0.85)';
            trackCtx.fill();
            trackCtx.strokeStyle = isLoss ? 'rgba(255, 140, 0, 0.7)' : 'rgba(255, 255, 255, 0.16)';
            trackCtx.lineWidth = 1;
            trackCtx.stroke();

            trackCtx.font = '600 9px "JetBrains Mono", monospace';
            trackCtx.fillStyle = isLoss ? '#ffb74d' : '#8b949e';
            trackCtx.fillText(String(c.number), cp.x, cp.y + 0.5);
          }
        }
      }
    }

    function drawCars() {
      if (cssW === 0 || cssH === 0) return;

      const drivers = driversRef.current;
      const hasDrivers = drivers && Object.keys(drivers).length > 0;

      if (!sessionMetaRef.current?.track_outline || sessionMetaRef.current.track_outline.length < 10) {
        openf1OutlineCounter += 1;
        if (openf1OutlineCounter % 10 === 0) {
          drawStaticTrack();
        }
      }

      carCtx.clearRect(0, 0, cssW, cssH);

      if (!hasDrivers) {
        if (modeRef.current === 'loading') {
          carCtx.fillStyle = '#8b949e';
          carCtx.font = '13px "JetBrains Mono", monospace';
          carCtx.textAlign = 'center';
          carCtx.textBaseline = 'middle';
          carCtx.fillText('LOADING SESSION TELEMETRY…', cssW / 2, cssH / 2);
        }
        return;
      }

      const selNum = selectedRef.current;
      if (flagsRef.current.showTrail && selNum != null && trackPathsRef.current[selNum]?.length > 2) {
        const trail = trackPathsRef.current[selNum];
        const selData = drivers[selNum];
        const trailCol = selData?.colour || '#00d4ff';
        carCtx.beginPath();
        const t0 = toScreen(trail[0]);
        carCtx.moveTo(t0.x, t0.y);
        for (let i = 1; i < trail.length; i++) {
          const tp = toScreen(trail[i]);
          carCtx.lineTo(tp.x, tp.y);
        }
        carCtx.strokeStyle = `${trailCol}66`;
        carCtx.lineWidth = 2.5;
        carCtx.lineCap = 'round';
        carCtx.lineJoin = 'round';
        carCtx.stroke();
      }

      const entries = Object.entries(drivers).sort(([a], [b]) => {
        if (parseInt(a, 10) === selNum) return 1;
        if (parseInt(b, 10) === selNum) return -1;
        return 0;
      });

      for (const [dnum, data] of entries) {
        if (!data) continue;
        const driverNum = parseInt(dnum, 10);
        const isSelected = selNum === driverNum;
        const colour = data.colour || '#ff0000';
        const abbrev = data.abbreviation || String(driverNum);

        // Plot exact latest coordinates directly — no interpolation lag
        const pos = toScreen(data);

        if (isSelected) {
          carCtx.beginPath();
          carCtx.arc(pos.x, pos.y, SELECTED_GLOW, 0, Math.PI * 2);
          carCtx.fillStyle = 'rgba(0, 212, 255, 0.25)';
          carCtx.fill();

          carCtx.beginPath();
          carCtx.arc(pos.x, pos.y, DOT_RADIUS + 4, 0, Math.PI * 2);
          carCtx.strokeStyle = '#00d4ff';
          carCtx.lineWidth = 2;
          carCtx.stroke();
        }

        carCtx.beginPath();
        carCtx.arc(pos.x, pos.y, GLOW_RADIUS, 0, Math.PI * 2);
        carCtx.fillStyle = colour + '4D';
        carCtx.fill();

        if (data.in_pit) {
          carCtx.beginPath();
          carCtx.arc(pos.x, pos.y, DOT_RADIUS + 2.5, 0, Math.PI * 2);
          carCtx.strokeStyle = '#ff8c00';
          carCtx.lineWidth = 1.5;
          carCtx.stroke();
        }

        carCtx.beginPath();
        carCtx.arc(pos.x, pos.y, isSelected ? DOT_RADIUS + 1 : DOT_RADIUS, 0, Math.PI * 2);
        carCtx.fillStyle = colour;
        carCtx.fill();

        if (flagsRef.current.showLabels || isSelected) {
          carCtx.fillStyle = isSelected ? '#00d4ff' : '#f0f2f5';
          carCtx.font = `${isSelected ? '700 ' : ''}10px "JetBrains Mono", monospace`;
          carCtx.textAlign = 'center';
          carCtx.textBaseline = 'bottom';
          carCtx.fillText(abbrev, pos.x, pos.y - DOT_RADIUS - 4);
        }
      }

      if (locationRef.current) {
        const selData = selNum != null ? drivers[selNum] : null;
        let nextText;
        if (selData) {
          const turnText =
            selData.turn == null ? '—' : selData.turn === 'Straight' ? 'Straight' : `Turn ${selData.turn}`;
          nextText = `${selData.abbreviation} · ${turnText}${selData.in_pit ? ' (PIT)' : ''}`;
        } else {
          const tName = sessionMetaRef.current?.track || 'Circuit Map';
          nextText = `${tName} · Click a car to inspect`;
        }
        if (nextText !== lastLocTextRef.current) {
          lastLocTextRef.current = nextText;
          locationRef.current.textContent = nextText;
        }
      }
    }

    redrawTrackRef.current = drawStaticTrack;
    redrawCarsRef.current = drawCars;

    function resizeCanvas() {
      const dpr = window.devicePixelRatio || 1;
      cssW = wrapper.clientWidth;
      cssH = wrapper.clientHeight;
      if (cssW === 0 || cssH === 0) return;

      trackCanvas.width = cssW * dpr;
      trackCanvas.height = cssH * dpr;
      trackCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

      carCanvas.width = cssW * dpr;
      carCanvas.height = cssH * dpr;
      carCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

      recomputeMapping();
      drawStaticTrack();
      drawCars();
    }

    function handleClick(e) {
      const rect = carCanvas.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;

      const drivers = driversRef.current;
      let closestDriver = null;
      let closestDistPx = Infinity;

      for (const [dnum, data] of Object.entries(drivers)) {
        if (!data) continue;
        const driverNum = parseInt(dnum, 10);
        const screenPt = toScreen(data);
        const dx = screenPt.x - sx;
        const dy = screenPt.y - sy;
        const distPx = Math.sqrt(dx * dx + dy * dy);
        if (distPx <= CLICK_THRESHOLD_PX && distPx < closestDistPx) {
          closestDistPx = distPx;
          closestDriver = driverNum;
        }
      }

      if (closestDriver !== null && selectRef.current) {
        selectRef.current(closestDriver);
      }
    }

    resizeCanvas();
    const ro = new ResizeObserver(() => resizeCanvas());
    ro.observe(wrapper);
    carCanvas.addEventListener('click', handleClick);

    const unsubscribe = subscribeRender ? subscribeRender(drawCars) : () => {};

    return () => {
      unsubscribe();
      ro.disconnect();
      carCanvas.removeEventListener('click', handleClick);
    };
  }, [driversRef, sessionMetaRef, subscribeRender, trackPathsRef]);

  const showIdleOverlay = mode !== 'replay' && mode !== 'live' && mode !== 'loading';

  return (
    <div className="track-map-panel">
      <div className="track-map-toolbar">
        <span className="track-map-panel__label">
          {trackName || 'Circuit Map'}
        </span>
        <div className="track-map-toggles">
          <button
            type="button"
            className={`map-toggle-btn ${showCorners ? 'is-active' : ''}`}
            onClick={() => setShowCorners((v) => !v)}
          >
            Turns
          </button>
          <button
            type="button"
            className={`map-toggle-btn ${showLabels ? 'is-active' : ''}`}
            onClick={() => setShowLabels((v) => !v)}
          >
            Labels
          </button>
          <button
            type="button"
            className={`map-toggle-btn ${showTrail ? 'is-active' : ''}`}
            onClick={() => setShowTrail((v) => !v)}
          >
            Trail
          </button>
        </div>
      </div>

      <div className="track-map-canvas-wrapper" ref={wrapperRef}>
        <canvas ref={trackCanvasRef} />
        <canvas ref={carCanvasRef} style={{ cursor: 'pointer' }} />

        {showIdleOverlay && (
          <div className="track-map-idle-overlay">
            <div className="track-map-idle-card glass-panel-active">
              <div className="track-map-idle-card__eyebrow">RACE CONTROL STANDBY</div>
              <h3 className="track-map-idle-card__title">No Race Session Streaming</h3>
              <p className="track-map-idle-card__desc">
                {mode === 'offline'
                  ? 'Backend gateway is offline or unconfigured. Connect a backend to stream telemetry.'
                  : 'Select a Grand Prix replay or live OpenF1 session to begin 20 Hz telemetry and AI Pit Wall radio.'}
              </p>
              {onOpenLauncher && (
                <button
                  type="button"
                  className="ctrl-btn ctrl-btn--primary"
                  onClick={onOpenLauncher}
                >
                  ▶ Select / Start Race
                </button>
              )}
            </div>
          </div>
        )}
      </div>

      <span className="track-map-panel__location" ref={locationRef}>
        {showIdleOverlay ? 'Standby · Select a race to start streaming' : 'Click a car to inspect'}
      </span>
    </div>
  );
}
