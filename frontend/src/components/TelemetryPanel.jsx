import React, { useRef, useEffect } from 'react';

const TRACE_LEN = 120;

export default function TelemetryPanel({
  driversRef,
  selectedDriver,
  sessionMetaRef,
  sessionVersion,
  subscribeRender,
  isPaused = false,
}) {
  const selectedRef = useRef(selectedDriver);
  const prevDriverRef = useRef(selectedDriver);
  const isPausedRef = useRef(isPaused);
  const lastSampleTsRef = useRef(null);
  const lastRenderedTsRef = useRef(null);
  const renderRef = useRef(() => {});

  const emptyRef = useRef(null);
  const contentRef = useRef(null);
  const headerBadgeRef = useRef(null);
  const headerMetaRef = useRef(null);
  const headerLapRef = useRef(null);
  const headerTurnRef = useRef(null);
  const speedTextRef = useRef(null);
  const speedArcRef = useRef(null);
  const drsRef = useRef(null);
  const rpmTextRef = useRef(null);
  const rpmBarRef = useRef(null);
  const gearTextRef = useRef(null);
  const gearDotsRef = useRef([]);
  const throttleTextRef = useRef(null);
  const throttleBarRef = useRef(null);
  const brakeTextRef = useRef(null);
  const brakeBarRef = useRef(null);
  const gForceTextRef = useRef(null);
  const traceCanvasRef = useRef(null);

  const traceBufferRef = useRef([]);

  useEffect(() => {
    isPausedRef.current = isPaused;
  }, [isPaused]);

  useEffect(() => {
    traceBufferRef.current = [];
    lastSampleTsRef.current = null;
    lastRenderedTsRef.current = null;
    renderRef.current();
  }, [sessionVersion]);

  useEffect(() => {
    selectedRef.current = selectedDriver;
    if (prevDriverRef.current !== selectedDriver) {
      prevDriverRef.current = selectedDriver;
      traceBufferRef.current = [];
      lastSampleTsRef.current = null;
      lastRenderedTsRef.current = null;
    }
    renderRef.current();
  }, [selectedDriver]);

  useEffect(() => {
    function drawTrace(buffer) {
      const canvas = traceCanvasRef.current;
      if (!canvas) return;
      const parent = canvas.parentElement;
      if (!parent || parent.clientWidth === 0) return;

      const dpr = window.devicePixelRatio || 1;
      const w = parent.clientWidth;
      const h = 76;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
        canvas.style.width = `${w}px`;
        canvas.style.height = `${h}px`;
      }

      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
      ctx.lineWidth = 1;
      for (const yRatio of [0.25, 0.5, 0.75]) {
        const gy = h * yRatio;
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(w, gy);
        ctx.stroke();
      }

      if (buffer.length < 2) return;

      const plotLine = (selector, color, maxVal) => {
        ctx.beginPath();
        for (let i = 0; i < buffer.length; i++) {
          const x = (i / (TRACE_LEN - 1)) * w;
          const v = Math.max(0, Math.min(1, selector(buffer[i]) / maxVal));
          const y = h - 4 - v * (h - 8);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.6;
        ctx.lineJoin = 'round';
        ctx.stroke();
      };

      plotLine((p) => p.speed, '#00d4ff', 360);
      plotLine((p) => p.throttle, '#00e676', 100);
      plotLine((p) => p.brake, '#e10600', 100);
    }

    function renderDriver() {
      const sel = selectedRef.current;
      const data = sel != null ? driversRef.current?.[sel] : null;

      if (!data) {
        lastRenderedTsRef.current = null;
        if (emptyRef.current) emptyRef.current.style.display = 'flex';
        if (contentRef.current) contentRef.current.style.display = 'none';
        return;
      }

      // Skip redundant DOM & trace redraws when other drivers update
      if (data.timestamp != null && data.timestamp === lastRenderedTsRef.current) {
        return;
      }
      lastRenderedTsRef.current = data.timestamp ?? null;

      if (emptyRef.current) emptyRef.current.style.display = 'none';
      if (contentRef.current) contentRef.current.style.display = 'flex';

      const rosterDriver = sessionMetaRef.current?.drivers?.find((r) => r.driver === sel);
      if (headerBadgeRef.current) {
        headerBadgeRef.current.textContent = `#${sel} ${data.abbreviation || ''}`;
        headerBadgeRef.current.style.color = data.colour || '#00d4ff';
      }
      if (headerMetaRef.current) {
        headerMetaRef.current.textContent = rosterDriver?.team || '';
      }
      if (headerLapRef.current) {
        headerLapRef.current.textContent = `LAP ${data.lap || 1}`;
      }
      if (headerTurnRef.current) {
        const rawTurn = data.turn;
        const isStraight = !rawTurn || rawTurn === 'Straight';
        headerTurnRef.current.textContent = isStraight ? 'STRAIGHT' : `TURN ${rawTurn}`;
        headerTurnRef.current.className = `turn-badge ${
          isStraight ? 'turn-badge--straight' : 'turn-badge--corner'
        }`;
      }

      const speedVal = Math.round(data.speed || 0);
      const speedPct = Math.min(1, speedVal / 370);
      if (speedTextRef.current) speedTextRef.current.textContent = String(speedVal);
      if (speedArcRef.current) {
        const arcLen = 131.95;
        speedArcRef.current.style.strokeDashoffset = String(arcLen * (1 - speedPct));
        speedArcRef.current.style.stroke =
          speedPct > 0.75 ? '#e10600' : speedPct > 0.55 ? '#ff8c00' : speedPct > 0.3 ? '#00d4ff' : '#00e676';
      }

      if (drsRef.current) {
        const drsVal = data.drs || 0;
        if (drsVal >= 2) {
          drsRef.current.textContent = 'DRS OPEN';
          drsRef.current.className = 'drs-badge drs-badge--active';
        } else if (drsVal === 1) {
          drsRef.current.textContent = 'DRS AVAIL';
          drsRef.current.className = 'drs-badge drs-badge--avail';
        } else {
          drsRef.current.textContent = 'DRS OFF';
          drsRef.current.className = 'drs-badge drs-badge--off';
        }
      }

      const rpmVal = Math.round(data.rpm || 0);
      const rpmPct = Math.min(100, Math.max(0, (rpmVal / 15000) * 100));
      if (rpmTextRef.current) rpmTextRef.current.textContent = rpmVal.toLocaleString();
      if (rpmBarRef.current) {
        rpmBarRef.current.style.width = `${rpmPct}%`;
        rpmBarRef.current.style.background =
          rpmPct > 85
            ? 'linear-gradient(90deg, #ff8c00, #e10600)'
            : rpmPct > 70
              ? 'linear-gradient(90deg, #00d4ff, #ff8c00)'
              : 'linear-gradient(90deg, #00d4ff, #00e676)';
      }

      const gearVal = data.gear || 0;
      if (gearTextRef.current) {
        gearTextRef.current.textContent = gearVal === 0 ? 'N' : String(gearVal);
      }
      gearDotsRef.current.forEach((dot, idx) => {
        if (!dot) return;
        if (idx < gearVal) dot.classList.add('gear-dot--active');
        else dot.classList.remove('gear-dot--active');
      });

      const thrVal = Math.round(data.throttle || 0);
      if (throttleTextRef.current) throttleTextRef.current.textContent = String(thrVal);
      if (throttleBarRef.current) throttleBarRef.current.style.width = `${Math.min(100, Math.max(0, thrVal))}%`;

      const brkVal = Math.round(data.brake || 0);
      if (brakeTextRef.current) {
        brakeTextRef.current.textContent = String(brkVal);
        brakeTextRef.current.style.color = brkVal > 0 ? '#e10600' : '#f0f2f5';
      }
      if (brakeBarRef.current) brakeBarRef.current.style.width = `${Math.min(100, Math.max(0, brkVal))}%`;

      if (gForceTextRef.current) {
        const gf = Number(data.g_force || 0);
        gForceTextRef.current.textContent = `${gf > 0 ? '+' : ''}${gf.toFixed(2)}`;
        gForceTextRef.current.className = `telem-card__value gforce-value ${
          gf > 0.3 ? 'gforce-positive' : gf < -0.3 ? 'gforce-negative' : 'gforce-neutral'
        }`;
      }

      const ts = data.timestamp;
      const hasNewSample =
        !isPausedRef.current &&
        (ts != null ? ts !== lastSampleTsRef.current : true);

      if (hasNewSample) {
        if (ts != null) lastSampleTsRef.current = ts;
        traceBufferRef.current.push({
          speed: speedVal,
          throttle: thrVal,
          brake: brkVal,
        });
        if (traceBufferRef.current.length > TRACE_LEN) {
          traceBufferRef.current.shift();
        }
      }
      drawTrace(traceBufferRef.current);
    }

    renderRef.current = renderDriver;
    renderDriver();

    const unsubscribe = subscribeRender ? subscribeRender(renderDriver) : () => {};
    return () => {
      unsubscribe();
    };
  }, [driversRef, sessionMetaRef, subscribeRender]);

  return (
    <div className="telemetry-panel">
      <div ref={emptyRef} className="telemetry-empty">
        <div>CLICK A DRIVER ON THE TRACK MAP OR TIMING TOWER</div>
      </div>

      <div ref={contentRef} className="telemetry-stack" style={{ display: 'none' }}>
        <div className="telem-driver-header glass-panel-active">
          <div className="telem-driver-header__top">
            <span ref={headerBadgeRef} className="telem-driver-header__name">—</span>
            <span ref={headerMetaRef} className="telem-driver-header__meta">—</span>
          </div>
          <div className="telem-driver-header__sub">
            <span ref={headerLapRef} className="lap-pill">LAP 1</span>
            <span ref={headerTurnRef} className="turn-badge turn-badge--straight">STRAIGHT</span>
          </div>
        </div>

        <div className="telem-card glass-panel">
          <div className="telem-card__header">
            <span className="telem-card__label">SPEED</span>
            <span ref={drsRef} className="drs-badge drs-badge--off">DRS OFF</span>
          </div>
          <div className="speed-ring-container">
            <div className="speed-ring">
              <svg width="72" height="72" viewBox="0 0 72 72">
                <circle
                  className="speed-ring__bg"
                  cx="36"
                  cy="36"
                  r="28"
                  strokeDasharray="131.95 175.93"
                />
                <circle
                  ref={speedArcRef}
                  className="speed-ring__fill"
                  cx="36"
                  cy="36"
                  r="28"
                  strokeDasharray="131.95 175.93"
                  strokeDashoffset="131.95"
                />
              </svg>
              <div ref={speedTextRef} className="speed-ring__value">0</div>
            </div>
            <div>
              <span className="telem-card__unit">km/h</span>
            </div>
          </div>
        </div>

        <div className="telem-row-2col">
          <div className="telem-card glass-panel">
            <div className="telem-card__header">
              <span className="telem-card__label">GEAR</span>
            </div>
            <div className="gear-display">
              <span ref={gearTextRef} className="gear-number">N</span>
              <div className="gear-dots">
                {Array.from({ length: 8 }).map((_, idx) => (
                  <span
                    key={idx}
                    ref={(el) => {
                      gearDotsRef.current[idx] = el;
                    }}
                    className="gear-dot"
                  />
                ))}
              </div>
            </div>
          </div>

          <div className="telem-card glass-panel">
            <div className="telem-card__header">
              <span className="telem-card__label">LONG. G</span>
            </div>
            <div>
              <span ref={gForceTextRef} className="telem-card__value gforce-value" style={{ fontSize: '26px' }}>
                0.00
              </span>
              <span className="telem-card__unit">G</span>
            </div>
          </div>
        </div>

        <div className="telem-card glass-panel">
          <div className="telem-card__header">
            <span className="telem-card__label">RPM</span>
          </div>
          <div className="telem-card__value" style={{ fontSize: '26px' }}>
            <span ref={rpmTextRef}>0</span>
          </div>
          <div className="telem-card__bar-track">
            <div ref={rpmBarRef} className="telem-card__bar-fill" style={{ width: '0%' }} />
          </div>
        </div>

        <div className="telem-row-2col">
          <div className="telem-card glass-panel">
            <div className="telem-card__header">
              <span className="telem-card__label">THROTTLE</span>
            </div>
            <div className="telem-card__value" style={{ fontSize: '24px' }}>
              <span ref={throttleTextRef}>0</span>
              <span className="telem-card__unit">%</span>
            </div>
            <div className="telem-card__bar-track">
              <div
                ref={throttleBarRef}
                className="telem-card__bar-fill"
                style={{ width: '0%', background: 'linear-gradient(90deg, #00e676, #00d4ff)' }}
              />
            </div>
          </div>

          <div className="telem-card glass-panel">
            <div className="telem-card__header">
              <span className="telem-card__label">BRAKE</span>
            </div>
            <div className="telem-card__value" style={{ fontSize: '24px' }}>
              <span ref={brakeTextRef}>0</span>
              <span className="telem-card__unit">%</span>
            </div>
            <div className="telem-card__bar-track">
              <div
                ref={brakeBarRef}
                className="telem-card__bar-fill"
                style={{ width: '0%', background: 'linear-gradient(90deg, #ff8c00, #e10600)' }}
              />
            </div>
          </div>
        </div>

        <div className="telem-card glass-panel">
          <div className="telem-card__header">
            <span className="telem-card__label">LIVE TRACE</span>
            <span className="trace-legend">
              <span style={{ color: '#00d4ff' }}>SPD</span>
              <span style={{ color: '#00e676' }}>THR</span>
              <span style={{ color: '#e10600' }}>BRK</span>
            </span>
          </div>
          <div className="trace-canvas-box">
            <canvas ref={traceCanvasRef} />
          </div>
        </div>
      </div>
    </div>
  );
}
