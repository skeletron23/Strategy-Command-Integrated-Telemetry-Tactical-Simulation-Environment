import asyncio
import os
import threading
import time
from typing import Any

import msgpack
import redis

from backend.sources import FastF1ReplaySource, OpenF1LiveSource


class StreamManager:
    """Manages lifecycle, playback controls, and WebSocket fan-out for telemetry streams."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._clients: set[asyncio.Queue] = set()

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()

        self.state: str = "idle"  # idle | loading | running | paused | finished | error
        self.error: str | None = None
        self.speed: float = 1.0
        self.source_config: dict[str, Any] | None = None
        self.session_init: dict[str, Any] | None = None
        self.track_status: dict[str, Any] | None = None
        self.current_lap: int = 0
        self.frame_count: int = 0

        self._redis_client: redis.Redis | None = None
        self._init_redis()

    def _init_redis(self) -> None:
        redis_host = os.getenv("REDIS_HOST", "localhost")
        redis_port = int(os.getenv("REDIS_PORT", "6379"))
        try:
            client = redis.Redis(host=redis_host, port=redis_port, db=0, socket_connect_timeout=0.5)
            client.ping()
            self._redis_client = client
        except Exception:
            self._redis_client = None

    @property
    def redis_available(self) -> bool:
        if self._redis_client is None:
            return False
        try:
            self._redis_client.ping()
            return True
        except Exception:
            return False

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=1024)
        self._clients.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._clients.discard(q)

    def _broadcast_async(self, payload: dict[str, Any]) -> None:
        for q in list(self._clients):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def broadcast_from_thread(self, payload: dict[str, Any]) -> None:
        loop = self._loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self._broadcast_async, payload)

    def broadcast_state(self) -> None:
        self.broadcast_from_thread({
            "type": "stream_state",
            "state": self.state,
            "speed": self.speed,
            "current_lap": self.current_lap,
            "frame_count": self.frame_count,
            "error": self.error,
        })

    def get_status(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "speed": self.speed,
            "current_lap": self.current_lap,
            "frame_count": self.frame_count,
            "error": self.error,
            "source_config": self.source_config,
            "session": self.session_init.get("session") if self.session_init else None,
            "track_status": self.track_status,
            "redis_available": self.redis_available,
            "connected_clients": len(self._clients),
        }

    def start(
        self,
        source_type: str = "fastf1",
        year: int = 2024,
        track: str = "Silverstone",
        session_type: str = "R",
        drivers: list[int] | str = "all",
        speed: float = 1.0,
        start_lap: int = 1,
    ) -> dict[str, Any]:
        self.stop()

        with self._lock:
            self._stop_event = threading.Event()
            self._pause_event = threading.Event()
            self.speed = max(0.25, min(16.0, float(speed)))
            self.state = "loading"
            self.error = None
            self.session_init = None
            self.track_status = None
            self.current_lap = max(1, int(start_lap))
            self.frame_count = 0

            if isinstance(drivers, list):
                driver_arg = ",".join(str(int(d)) for d in drivers) if drivers else "all"
                driver_filter = {int(d) for d in drivers} if drivers else None
            else:
                driver_arg = str(drivers or "all")
                driver_filter = (
                    None
                    if driver_arg.strip().lower() == "all"
                    else {int(d.strip()) for d in driver_arg.split(",") if d.strip()}
                )

            self.source_config = {
                "source": source_type,
                "year": year,
                "track": track,
                "session": session_type,
                "drivers": driver_arg,
                "start_lap": self.current_lap,
            }
            self.broadcast_state()

            stop_ev = self._stop_event
            pause_ev = self._pause_event

            def _worker():
                try:
                    if source_type == "openf1":
                        if OpenF1LiveSource is None:
                            raise RuntimeError(
                                "OpenF1 live source requires websocket-client. "
                                "Install with: pip install websocket-client"
                            )
                        src = OpenF1LiveSource(
                            drivers_filter=driver_filter,
                            stop_event=stop_ev,
                        )
                    else:
                        src = FastF1ReplaySource(
                            year=year,
                            track=track,
                            session_type=session_type,
                            driver=driver_arg,
                            start_lap=start_lap,
                            speed=self.speed,
                            emit_control=True,
                            stop_event=stop_ev,
                            pause_event=pause_ev,
                            speed_getter=lambda: self.speed,
                        )

                    first_frame = True
                    for frame in src.frames():
                        if stop_ev.is_set():
                            break

                        msg_type = frame.get("type")
                        if msg_type == "session_init":
                            self.session_init = frame
                            self.broadcast_from_thread(frame)
                            continue

                        if first_frame:
                            first_frame = False
                            self.state = "paused" if pause_ev.is_set() else "running"
                            self.broadcast_state()

                        if msg_type == "track_status":
                            self.track_status = frame
                        elif msg_type == "telemetry":
                            lap = frame.get("lap")
                            if isinstance(lap, int) and lap > self.current_lap:
                                self.current_lap = lap
                            self.frame_count += 1

                        self.broadcast_from_thread(frame)

                        # Mirror telemetry frames to Redis if opted in for external consumers
                        if os.getenv("PUBLISH_TO_REDIS", "0") == "1" and self._redis_client is not None:
                            try:
                                self._redis_client.publish("race:telemetry", msgpack.packb(frame))
                            except Exception:
                                pass

                    if not stop_ev.is_set():
                        self.state = "finished"
                        self.broadcast_state()
                except Exception as exc:
                    self.state = "error"
                    self.error = str(exc)
                    self.broadcast_state()

            self._thread = threading.Thread(target=_worker, daemon=True)
            self._thread.start()

        return self.get_status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._stop_event.set()
            self._pause_event.clear()
            thread = self._thread

        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

        with self._lock:
            self._thread = None
            if self.state != "idle":
                self.state = "idle"
                self.broadcast_state()
        return self.get_status()

    def pause(self) -> dict[str, Any]:
        if self.state in ("running", "loading"):
            self._pause_event.set()
            self.state = "paused"
            self.broadcast_state()
        return self.get_status()

    def resume(self) -> dict[str, Any]:
        if self.state == "paused":
            self._pause_event.clear()
            self.state = "running"
            self.broadcast_state()
        return self.get_status()

    def set_speed(self, speed: float) -> dict[str, Any]:
        self.speed = max(0.25, min(16.0, float(speed)))
        self.broadcast_state()
        return self.get_status()

    def seek_lap(self, lap: int) -> dict[str, Any]:
        if not self.source_config or self.source_config.get("source") != "fastf1":
            return self.get_status()
        cfg = dict(self.source_config)
        return self.start(
            source_type="fastf1",
            year=int(cfg["year"]),
            track=str(cfg["track"]),
            session_type=str(cfg["session"]),
            drivers=str(cfg["drivers"]),
            speed=self.speed,
            start_lap=max(1, int(lap)),
        )


stream_manager = StreamManager()
