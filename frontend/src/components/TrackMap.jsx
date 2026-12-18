import React, { useRef, useEffect, useState } from 'react';

const LERP_SPEED = 14;
const DOT_RADIUS = 5.5;
const GLOW_RADIUS = 11;
const SELECTED_GLOW = 17;
const CLICK_THRESHOLD_PX = 22;

function lerp(current, target, dt) {
  const t = 1 - Math.exp(-LERP_SPEED * dt);
  return current + (target - current) * t;
}

export default function TrackMap({
  driversRef,
  trackPathsRef,
  sessionMetaRef,
  sessionVersion,
  trackName,
  selectedDriver,
  selectDriver,
  mode,
  trackStatus,
}) {
  const trackCanvasRef = useRef(null);
  const carCanvasRef = useRef(null);
  const wrapperRef = useRef(null);
  const rafRef = useRef(null);
  const locationRef = useRef(null);

  const [showCorners, setShowCorners] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showTrail, setShowTrail] = useState(true);

  const selectedRef = useRef(selectedDriver);
  const selectRef = useRef(selectDriver);
  const modeRef = useRef(mode);
  const statusRef = useRef(trackStatus);
  const flagsRef = useRef({ showCorners, showLabels, showTrail });

  useEffect(() => {
    selectedRef.current = selectedDriver;
  }, [selectedDriver]);

  useEffect(() => {
    selectRef.current = selectDriver;
  }, [selectDriver]);

  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);

  useEffect(() => {
    statusRef.current = trackStatus;
  }, [trackStatus]);

  useEffect(() => {
    flagsRef.current = { showCorners, showLabels, showTrail };
  }, [showCorners, showLabels, showTrail]);

  const displayRef = useRef({});
  const redrawTrackRef = useRef(() => {});

  // Clear smoothed positions whenever session changes
  useEffect(() => {
    displayRef.current = {};
    redrawTrackRef.current();
  }, [sessionVersion]);

  // Redraw static layer if corner toggle or track status changes
  useEffect(() => {
    redrawTrackRef.current();
  }, [showCorners, trackStatus]);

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

      // Fallback for sources without precomputed outline (e.g. OpenF1 live): use longest trail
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

      // Outer track edge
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

      // Inner racing surface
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

      // Start/Finish marker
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

      // Corner markers
      const corners = meta?.corners;
      if (flagsRef.current.showCorners && Array.isArray(corners) && corners.length > 0) {
        trackCtx.font = '600 9px "JetBrains Mono", monospace';
        trackCtx.textAlign = 'center';
        trackCtx.textBaseline = 'middle';
        for (const c of corners) {
          if (c.x == null || c.y == null) continue;
          const cp = toScreen(c);
          trackCtx.beginPath();
          trackCtx.arc(cp.x, cp.y, 7, 0, Math.PI * 2);
          trackCtx.fillStyle = 'rgba(10, 14, 20, 0.85)';
          trackCtx.fill();
          trackCtx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
          trackCtx.lineWidth = 1;
          trackCtx.stroke();

          trackCtx.fillStyle = '#8b949e';
          trackCtx.fillText(String(c.number), cp.x, cp.y + 0.5);
        }
      }
    }

    redrawTrackRef.current = drawStaticTrack;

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
    }

    // Screen-space hit testing using rendered lerped positions
    function handleClick(e) {
      const rect = carCanvas.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;

      const drivers = driversRef.current;
      const disp = displayRef.current;
      let closestDriver = null;
      let closestDistPx = Infinity;

      for (const [dnum, data] of Object.entries(drivers)) {
        if (!data) continue;
        const driverNum = parseInt(dnum, 10);
        const pt = disp[driverNum] || data;
        const screenPt = toScreen(pt);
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

    const disp = displayRef.current;
    let lastTime = performance.now();
    let frameTick = 0;

    function draw(now) {
      if (cssW === 0 || cssH === 0) {
        rafRef.current = requestAnimationFrame(draw);
        return;
      }

      const dt = Math.min((now - lastTime) / 1000, 0.1);
      lastTime = now;
      frameTick += 1;

      const drivers = driversRef.current;
      const hasDrivers = drivers && Object.keys(drivers).length > 0;

      // In OpenF1 mode without precomputed outline, refresh static canvas periodically
      if (
        frameTick % 20 === 0 &&
        (!sessionMetaRef.current?.track_outline || sessionMetaRef.current.track_outline.length < 10)
      ) {
        drawStaticTrack();
      }

      carCtx.clearRect(0, 0, cssW, cssH);

      if (!hasDrivers) {
        carCtx.fillStyle = '#8b949e';
        carCtx.font = '13px "JetBrains Mono", monospace';
        carCtx.textAlign = 'center';
        carCtx.textBaseline = 'middle';
        const msg =
          modeRef.current === 'loading'
            ? 'LOADING FASTF1 SESSION TELEMETRY…'
            : 'AWAITING TRACK TELEMETRY…';
        carCtx.fillText(msg, cssW / 2, cssH / 2);
        rafRef.current = requestAnimationFrame(draw);
        return;
      }

      // Optional selected-driver trail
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

      // Sort so selected driver draws on top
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

        if (!disp[driverNum]) {
          disp[driverNum] = { x: data.x, y: data.y };
        } else {
          disp[driverNum].x = lerp(disp[driverNum].x, data.x, dt);
          disp[driverNum].y = lerp(disp[driverNum].y, data.y, dt);
        }

        const pos = toScreen(disp[driverNum]);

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

        // Glow
        carCtx.beginPath();
        carCtx.arc(pos.x, pos.y, GLOW_RADIUS, 0, Math.PI * 2);
        carCtx.fillStyle = colour + '4D';
        carCtx.fill();

        // Pit indicator ring
        if (data.in_pit) {
          carCtx.beginPath();
          carCtx.arc(pos.x, pos.y, DOT_RADIUS + 2.5, 0, Math.PI * 2);
          carCtx.strokeStyle = '#ff8c00';
          carCtx.lineWidth = 1.5;
          carCtx.stroke();
        }

        // Car dot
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
        if (selData) {
          const turnText =
            selData.turn == null ? '—' : selData.turn === 'Straight' ? 'Straight' : `Turn ${selData.turn}`;
          locationRef.current.textContent = `${selData.abbreviation} · ${turnText}${selData.in_pit ? ' (PIT)' : ''}`;
        } else {
          const trackName = sessionMetaRef.current?.track || 'Circuit Map';
          locationRef.current.textContent = `${trackName} · Click a car to inspect`;
        }
      }

      rafRef.current = requestAnimationFrame(draw);
    }

    rafRef.current = requestAnimationFrame(draw);

    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      ro.disconnect();
      carCanvas.removeEventListener('click', handleClick);
    };
  }, [driversRef, sessionMetaRef, trackPathsRef]);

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
      </div>

      <span className="track-map-panel__location" ref={locationRef}>
        Click a car to inspect
      </span>
    </div>
  );
}
