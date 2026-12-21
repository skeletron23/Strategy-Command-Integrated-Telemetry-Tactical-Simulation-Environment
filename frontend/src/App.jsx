import React, { useState, useEffect, useRef, useCallback } from 'react';
import useTelemetry from './hooks/useTelemetry';
import usePitWall from './hooks/usePitWall';
import StatusBar from './components/StatusBar';
import TelemetryPanel from './components/TelemetryPanel';
import TrackMap from './components/TrackMap';
import PlaybackBar from './components/PlaybackBar';
import TimingTower from './components/TimingTower';
import LapTimingTable from './components/LapTimingTable';
import PitWallPanel from './components/PitWallPanel';
import RaceLauncherModal from './components/RaceLauncherModal';

const RACE_PROMPT_DELAY_MS = 6000;

export default function App() {
  const {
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
  } = useTelemetry();

  const pitWall = usePitWall({
    selectedDriver,
    mode,
    sessionInfo,
    lap,
    standings,
    activeReplayFile,
  });

  const [launcherOpen, setLauncherOpen] = useState(false);
  const [promptBanner, setPromptBanner] = useState(null);
  const promptedRef = useRef(false);

  const openLauncher = useCallback(() => {
    promptedRef.current = true;
    setPromptBanner(null);
    setLauncherOpen(true);
  }, []);

  useEffect(() => {
    if (mode === 'replay' || mode === 'live' || mode === 'loading') {
      promptedRef.current = true;
      return;
    }
    if (promptedRef.current) return;

    const timer = setTimeout(() => {
      if (promptedRef.current) return;
      promptedRef.current = true;
      setPromptBanner('No race is streaming yet. Select a Grand Prix below to launch telemetry and AI Pit Wall.');
      setLauncherOpen(true);
    }, RACE_PROMPT_DELAY_MS);

    return () => clearTimeout(timer);
  }, [mode]);

  const activePromptBanner =
    mode === 'replay' || mode === 'live' || mode === 'loading' ? null : promptBanner;

  const activeDriverObj =
    standings.find((s) => s.driver === selectedDriver) || standings[0] || null;

  return (
    <div className="dashboard">
      <StatusBar
        connected={connected}
        mode={mode}
        sessionInfo={sessionInfo}
        trackStatus={trackStatus}
        streamState={streamState}
        lap={lap}
        onOpenLauncher={openLauncher}
        activePlan={pitWall.activePlan}
        pitwallConnected={pitWall.pitwallConnected}
        hasBackend={pitWall.hasBackend}
      />

      <TelemetryPanel
        driversRef={driversRef}
        selectedDriver={selectedDriver}
        sessionMetaRef={sessionMetaRef}
        sessionVersion={sessionVersion}
        subscribeRender={subscribeRender}
        isPaused={streamState?.state === 'paused' || streamState?.state === 'idle'}
      />

      <div className="center-stage">
        <TrackMap
          driversRef={driversRef}
          trackPathsRef={trackPathsRef}
          sessionMetaRef={sessionMetaRef}
          sessionVersion={sessionVersion}
          subscribeRender={subscribeRender}
          trackName={sessionInfo?.track}
          selectedDriver={selectedDriver}
          selectDriver={selectDriver}
          mode={mode}
          trackStatus={trackStatus}
          highlightedCorner={pitWall.highlightedCorner}
          cornerDeltas={pitWall.cornerDeltas}
          onOpenLauncher={openLauncher}
        />

        <PlaybackBar
          mode={mode}
          streamState={streamState}
          sessionInfo={sessionInfo}
          onTogglePause={togglePause}
          onSetSpeed={setPlaybackSpeed}
          onSeekLap={seekLap}
          onStop={stopStream}
          onOpenLauncher={openLauncher}
        />
      </div>

      <div className="strategy-panel">
        <TimingTower
          standings={standings}
          selectedDriver={selectedDriver}
          selectDriver={selectDriver}
          tyreAlerts={pitWall.tyreAlerts}
        />
        <LapTimingTable
          lapTimes={lapTimes}
          driverLabel={activeDriverObj?.abbreviation}
        />
      </div>

      <div className="pitwall-column">
        <PitWallPanel
          pitWall={pitWall}
          standings={standings}
          sessionInfo={sessionInfo}
          lap={lap}
          activeReplayFile={activeReplayFile}
        />
      </div>

      <RaceLauncherModal
        isOpen={launcherOpen}
        onClose={() => setLauncherOpen(false)}
        backendConnected={connected}
        onStartBackend={startBackendStream}
        promptBanner={activePromptBanner}
      />
    </div>
  );
}
