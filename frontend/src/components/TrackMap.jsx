import React, { useRef, useEffect, useCallback } from 'react';

const LERP_SPEED = 14;
const DOT_RADIUS = 5;
const GLOW_RADIUS = 10;
const SELECTED_GLOW = 16;
const CLICK_THRESHOLD = 20; // px — how close a click must be to select a driver

function lerp(current, target, dt) {
  const t = 1 - Math.exp(-LERP_SPEED * dt);
  return current + (target - current) * t;
}

export default function TrackMap({ driversRef, trackPathsRef, selectedDriver, selectDriver }) {
  const trackCanvasRef = useRef(null);
  const carCanvasRef = useRef(null);
  const wrapperRef = useRef(null);
  const rafRef = useRef(null);
  const locationRef = useRef(null);
  const pathDriverRef = useRef(null);

  // Keep props in sync for the stale-closure-safe rAF loop
  const selectedRef = useRef(selectedDriver);
  const selectRef = useRef(selectDriver);
  selectedRef.current = selectedDriver;
  selectRef.current = selectDriver;

  // ── Refs for mutable animation state ──
  const displayRef = useRef({}); // { driverNum: { x, y, initialized } }

  const getPrimaryPath = useCallback(() => {
    const tp = trackPathsRef.current;
    if (!tp) return null;
    // Prefer the current path driver if it still has data
    if (pathDriverRef.current && tp[pathDriverRef.current] && tp[pathDriverRef.current].length > 0) {
      return { driver: pathDriverRef.current, path: tp[pathDriverRef.current] };
    }
    // Otherwise pick the driver with the longest path
    let bestDriver = null;
    let bestLen = 0;
    for (const [d, p] of Object.entries(tp)) {
      if (p.length > bestLen) {
        bestLen = p.length;
        bestDriver = d;
      }
    }
    if (bestDriver) {
      pathDriverRef.current = bestDriver;
      return { driver: bestDriver, path: tp[bestDriver] };
    }
    return null;
  }, [trackPathsRef]);

  useEffect(() => {
    const trackCanvas = trackCanvasRef.current;
    const carCanvas = carCanvasRef.current;
    const wrapper = wrapperRef.current;
    if (!trackCanvas || !carCanvas || !wrapper) return;

    const trackCtx = trackCanvas.getContext('2d');
    const carCtx = carCanvas.getContext('2d');

    let cssW = 0;
    let cssH = 0;
    let drawnTrackLen = 0;
    let drawnTrackDriver = null;
    let maxDrawArea = 0;
    let offsetX = 0;
    let offsetY = 0;
    const PADDING = 30;

    function recomputeMapping() {
      const usableWidth = cssW - PADDING * 2;
      const usableHeight = cssH - PADDING * 2;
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

    function toNormalized(screenX, screenY) {
      return {
        x: (screenX - offsetX) / maxDrawArea,
        y: 1.0 - (screenY - offsetY) / maxDrawArea,
      };
    }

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
      drawnTrackLen = 0;
      drawnTrackDriver = null;
      drawTrack();
    }

    // ── Static track outline (drawn on trackCanvas) ──
    function drawTrack() {
      const primary = getPrimaryPath();
      if (!primary || primary.path.length === 0) return;
      if (cssW === 0 || cssH === 0) return;

      const path = primary.path;
      const currentLen = path.length;

      // Only redraw if the path changed
      if (currentLen === drawnTrackLen && primary.driver === drawnTrackDriver) return;

      trackCtx.clearRect(0, 0, cssW, cssH);

      const step = currentLen > 2000 ? Math.floor(currentLen / 1000) : 1;
      const first = toScreen(path[0]);

      trackCtx.beginPath();
      trackCtx.moveTo(first.x, first.y);
      for (let i = step; i < currentLen; i += step) {
        const p = toScreen(path[i]);
        trackCtx.lineTo(p.x, p.y);
      }
      if (step > 1) {
        const last = toScreen(path[currentLen - 1]);
        trackCtx.lineTo(last.x, last.y);
      }

      trackCtx.strokeStyle = '#333333';
      trackCtx.lineWidth = 6;
      trackCtx.lineCap = 'round';
      trackCtx.lineJoin = 'round';
      trackCtx.stroke();

      drawnTrackLen = currentLen;
      drawnTrackDriver = primary.driver;
    }

    // ── Click handler for driver selection ──
    function handleClick(e) {
      const rect = carCanvas.getBoundingClientRect();
      const scaleX = cssW / rect.width;
      const scaleY = cssH / rect.height;
      const sx = (e.clientX - rect.left) * scaleX;
      const sy = (e.clientY - rect.top) * scaleY;
      const norm = toNormalized(sx, sy);

      const drivers = driversRef.current;
      let closestDriver = null;
      let closestDist = Infinity;

      for (const [dnum, data] of Object.entries(drivers)) {
        if (!data) continue;
        const dx = data.x - norm.x;
        const dy = data.y - norm.y;
        // Scale threshold to normalized units
        const dist = Math.sqrt(dx * dx + dy * dy);
        const thresholdNorm = CLICK_THRESHOLD / maxDrawArea;
        if (dist < thresholdNorm && dist < closestDist) {
          closestDist = dist;
          closestDriver = parseInt(dnum, 10);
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

    // ── Per-driver display state ──
    const disp = displayRef.current;
    let lastTime = performance.now();

    // ── Animation loop ──
    function draw(now) {
      if (cssW === 0 || cssH === 0) {
        rafRef.current = requestAnimationFrame(draw);
        return;
      }

      const dt = Math.min((now - lastTime) / 1000, 0.1);
      lastTime = now;

      const drivers = driversRef.current;
      const hasDrivers = drivers && Object.keys(drivers).length > 0;

      drawTrack();

      // Clear car canvas
      carCtx.clearRect(0, 0, cssW, cssH);

      if (!hasDrivers) {
        carCtx.fillStyle = '#484f58';
        carCtx.font = '14px "JetBrains Mono", monospace';
        carCtx.textAlign = 'center';
        carCtx.textBaseline = 'middle';
        carCtx.fillText('AWAITING TRACK DATA…', cssW / 2, cssH / 2);
        rafRef.current = requestAnimationFrame(draw);
        return;
      }

      // ── Draw each driver dot ──
      for (const [dnum, data] of Object.entries(drivers)) {
        if (!data) continue;
        const driverNum = parseInt(dnum, 10);
        const isSelected = selectedRef.current === driverNum;
        const colour = data.colour || '#ff0000';
        const abbrev = data.abbreviation || String(driverNum);

        // Init or update display state
        if (!disp[driverNum]) {
          disp[driverNum] = { x: data.x, y: data.y, initialized: true };
        }

        const d = disp[driverNum];
        if (!d.initialized) {
          d.x = data.x;
          d.y = data.y;
          d.initialized = true;
        } else {
          d.x = lerp(d.x, data.x, dt);
          d.y = lerp(d.y, data.y, dt);
        }

        const pos = toScreen(d);

        // Selection ring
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
        carCtx.fillStyle = colour + '4D'; // ~30% opacity
        carCtx.fill();

        // Dot
        carCtx.beginPath();
        carCtx.arc(pos.x, pos.y, DOT_RADIUS, 0, Math.PI * 2);
        carCtx.fillStyle = colour;
        carCtx.fill();

        // Label
        carCtx.fillStyle = '#f0f2f5';
        carCtx.font = '10px "JetBrains Mono", monospace';
        carCtx.textAlign = 'center';
        carCtx.textBaseline = 'bottom';
        carCtx.fillText(abbrev, pos.x, pos.y - DOT_RADIUS - 3);
      }

      // Location label
      if (locationRef.current) {
        const selData = selectedRef.current ? drivers[selectedRef.current] : null;
        const turn = selData?.turn;
        const text = turn == null ? '—' : turn === 'Straight' ? 'Straight' : `Turn ${turn}`;
        const prefix = selectedRef.current
          ? `${selData?.abbreviation || 'D' + selectedRef.current} `
          : '';
        locationRef.current.textContent = prefix + text;
      }

      rafRef.current = requestAnimationFrame(draw);
    }

    rafRef.current = requestAnimationFrame(draw);

    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      ro.disconnect();
      carCanvas.removeEventListener('click', handleClick);
    };
  }, []); // stable refs — runs for component lifetime

  return (
    <div className="track-map-panel">
      <span className="track-map-panel__label">Circuit Map — Live</span>
      <div className="track-map-canvas-wrapper" ref={wrapperRef}>
        <canvas ref={trackCanvasRef} style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%' }} />
        <canvas ref={carCanvasRef} style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', cursor: 'pointer' }} />
      </div>
      <span className="track-map-panel__location" ref={locationRef}>—</span>
    </div>
  );
}