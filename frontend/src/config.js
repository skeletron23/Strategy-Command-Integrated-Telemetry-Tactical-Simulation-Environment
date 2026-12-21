// Runtime configuration for API & WebSocket endpoints.
// In local development, defaults to http://127.0.0.1:8000.
// In production (e.g. Netlify) without VITE_API_BASE_URL set, runs in standalone Demo Mode
// without attempting doomed localhost WebSocket connections.

const rawApiBase = (import.meta.env.VITE_API_BASE_URL || '').trim().replace(/\/+$/, '');
const rawWsUrl = (import.meta.env.VITE_TELEMETRY_WS_URL || '').trim();
const rawPitWallWsUrl = (import.meta.env.VITE_PITWALL_WS_URL || '').trim();

const isLocalHost =
  typeof window !== 'undefined' &&
  (window.location.hostname === 'localhost' ||
    window.location.hostname === '127.0.0.1' ||
    window.location.hostname === '[::1]');

export const API_BASE_URL = rawApiBase || (isLocalHost ? 'http://127.0.0.1:8000' : '');

function deriveWsUrl(httpBase, path) {
  if (!httpBase) return '';
  const wsBase = httpBase.replace(/^https:\/\//i, 'wss://').replace(/^http:\/\//i, 'ws://');
  return `${wsBase}${path}`;
}

export const TELEMETRY_WS_URL = rawWsUrl || deriveWsUrl(API_BASE_URL, '/ws/telemetry');
export const PITWALL_WS_URL = rawPitWallWsUrl || deriveWsUrl(API_BASE_URL, '/ws/pitwall');
export const HAS_BACKEND = Boolean(API_BASE_URL || TELEMETRY_WS_URL || PITWALL_WS_URL);
