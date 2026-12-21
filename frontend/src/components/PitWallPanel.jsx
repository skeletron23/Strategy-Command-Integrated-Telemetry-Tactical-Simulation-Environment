import React, { useState } from 'react';
import PitWallRadioFeed from './PitWallRadioFeed';
import PitWallChat from './PitWallChat';
import PitWallStrategy from './PitWallStrategy';
import PitWallCoaching from './PitWallCoaching';
import PitWallEvals from './PitWallEvals';

const TABS = [
  { id: 'radio', label: 'Radio' },
  { id: 'chat', label: 'Chat' },
  { id: 'strategy', label: 'Strategy' },
  { id: 'coaching', label: 'Coaching' },
  { id: 'evals', label: 'Evals' },
];

export default function PitWallPanel({
  pitWall,
  standings,
  sessionInfo,
  lap,
  activeReplayFile,
}) {
  const [activeTab, setActiveTab] = useState('radio');

  const {
    hasBackend,
    isStreamActive,
    pitwallConnected,
    pitwallStatus,
    cachedReplays,
    activePlan,
    effectiveDriver,
    referenceDriver,
    updateReferenceDriver,
    radioLog,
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
    setInspectReplayFile,
    inspectLap,
    setInspectLap,
    inspectDriver,
    setInspectDriver,
  } = pitWall;

  const activeDriverMeta =
    standings?.find((s) => s.driver === effectiveDriver) || null;

  return (
    <div className="pitwall-panel glass-panel animate-fade-in">
      <div className="pitwall-panel__header">
        <div className="pitwall-panel__title-group">
          <span className={`status-dot ${pitwallConnected ? 'status-dot--online' : hasBackend ? 'status-dot--loading' : 'status-dot--offline'}`} />
          <span className="pitwall-panel__title">AI Pit Wall</span>
          {activePlan && <span className="plan-pill">{activePlan}</span>}
          {effectiveDriver != null && (
            <span className="pw-driver-badge">
              #{effectiveDriver}{activeDriverMeta?.abbreviation ? ` ${activeDriverMeta.abbreviation}` : ''}
            </span>
          )}
        </div>

        <span className="pitwall-panel__model">
          {pitwallStatus?.llm_model || 'gemini-3.5-flash-lite'}
        </span>
      </div>

      {/* Point-in-time selector when backend is connected but no live stream is active */}
      {hasBackend && !isStreamActive && activeTab !== 'evals' && (
        <div className="pw-context-bar">
          <select
            className="pw-context-select"
            value={inspectReplayFile}
            onChange={(e) => setInspectReplayFile(e.target.value)}
            title="Cached replay for point-in-time queries"
          >
            {(cachedReplays.length > 0
              ? cachedReplays
              : [{ file: inspectReplayFile, year: 2024, track: 'British Grand Prix' }]
            ).map((r) => (
              <option key={r.file} value={r.file}>
                {r.year} {r.track}
              </option>
            ))}
          </select>
          <label className="pw-context-mini">
            <span>DRV</span>
            <input
              type="number"
              min="1"
              max="99"
              value={inspectDriver}
              onChange={(e) => setInspectDriver(Number(e.target.value) || 44)}
            />
          </label>
          <label className="pw-context-mini">
            <span>LAP</span>
            <input
              type="number"
              min="1"
              max="78"
              value={inspectLap}
              onChange={(e) => setInspectLap(Number(e.target.value) || 1)}
            />
          </label>
        </div>
      )}

      <div className="pitwall-tabs" role="tablist">
        {TABS.map((tab) => {
          const isActive = activeTab === tab.id;
          const badge = tab.id === 'radio' && radioLog.length > 0 ? radioLog.length : null;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              className={`pitwall-tab ${isActive ? 'is-active' : ''}`}
              onClick={() => setActiveTab(tab.id)}
            >
              <span>{tab.label}</span>
              {badge != null && <span className="pitwall-tab__badge">{badge}</span>}
            </button>
          );
        })}
      </div>

      <div className="pitwall-panel__body">
        {!hasBackend ? (
          <div className="pw-empty-state">
            <div className="pw-empty-state__title">Backend Not Configured</div>
            <p>
              Set <code>VITE_API_BASE_URL</code> to connect to the Cloud Run backend
              and enable the live Gemini 3.5 Flash-Lite Race Engineer, tyre cliff predictions,
              corner coaching, and causal backtests.
            </p>
          </div>
        ) : (
          <>
            {activeTab === 'radio' && (
              <PitWallRadioFeed
                radioLog={radioLog}
                isStreamActive={isStreamActive}
              />
            )}

            {activeTab === 'chat' && (
              <PitWallChat
                messages={chatMessages}
                loading={chatLoading}
                error={chatError}
                onSend={sendChat}
                driver={effectiveDriver}
                driverAbbr={activeDriverMeta?.abbreviation}
                lap={isStreamActive ? lap : inspectLap}
                sessionLabel={isStreamActive ? sessionInfo?.track : inspectReplayFile}
              />
            )}

            {activeTab === 'strategy' && (
              <PitWallStrategy
                briefing={briefing}
                loading={briefingLoading}
                error={briefingError}
                onRefresh={refreshBriefing}
              />
            )}

            {activeTab === 'coaching' && (
              <PitWallCoaching
                coaching={briefing?.coaching}
                loading={briefingLoading}
                error={briefingError}
                highlightedCorner={highlightedCorner}
                onSelectCorner={(cornerNum) =>
                  setHighlightedCorner((prev) => (prev === cornerNum ? null : cornerNum))
                }
                standings={standings}
                referenceDriver={referenceDriver}
                onChangeReferenceDriver={updateReferenceDriver}
                onRefresh={refreshBriefing}
              />
            )}

            {activeTab === 'evals' && (
              <PitWallEvals
                cachedReplays={cachedReplays}
                defaultReplayFile={activeReplayFile || inspectReplayFile}
                defaultDriver={effectiveDriver || 44}
                modelMetrics={modelMetrics}
                evalRuns={evalRuns}
                evalsLoading={evalsLoading}
                onRefreshEvals={refreshEvals}
                validateResult={validateResult}
                validating={validating}
                validateError={validateError}
                onRunValidation={runValidation}
                debriefResult={debriefResult}
                debriefing={debriefing}
                debriefError={debriefError}
                onRunDebrief={runDebrief}
                onSearchRag={searchRag}
              />
            )}
          </>
        )}
      </div>
    </div>
  );
}
