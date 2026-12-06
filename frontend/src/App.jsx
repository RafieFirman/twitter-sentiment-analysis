import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, MessageSquare, RefreshCw } from "lucide-react";

import TweetAnalyzer from "./components/TweetAnalyzer.jsx";
import PredictionResult from "./components/PredictionResult.jsx";
import MonitoringSummary from "./components/MonitoringSummary.jsx";
import PredictionHistory from "./components/PredictionHistory.jsx";
import {
  getMonitoringHistory,
  getMonitoringSummary,
  predictSentiment,
} from "./services/api.js";

const HISTORY_LIMIT = 100;

export default function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const [summary, setSummary] = useState(null);
  const [history, setHistory] = useState([]);
  const [monitoringLoading, setMonitoringLoading] = useState(true);
  const [monitoringError, setMonitoringError] = useState("");

  const refreshMonitoring = useCallback(async () => {
    setMonitoringLoading(true);
    try {
      const [summaryData, historyData] = await Promise.all([
        getMonitoringSummary(),
        getMonitoringHistory(HISTORY_LIMIT),
      ]);

      setSummary(summaryData);
      setHistory(historyData?.predictions ?? []);
      setMonitoringError("");
    } catch (requestError) {
      setMonitoringError(requestError.message);
    } finally {
      setMonitoringLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshMonitoring();
  }, [refreshMonitoring]);

  function handleTextChange(newValue) {
    setText(newValue);
    if (error) setError("");
  }

  async function handleAnalyze() {
    const trimmedText = text.trim();
    if (!trimmedText) {
      setError("Please enter some text to analyze.");
      setResult(null);
      return;
    }

    setLoading(true);
    setError("");

    try {
      const data = await predictSentiment(trimmedText);
      setResult(data);
      refreshMonitoring();
    } catch (requestError) {
      setError(requestError.message);
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="flex min-h-screen flex-col bg-surface text-on-surface font-body antialiased">
      {/* Top Header */}
      <header className="border-b border-border bg-surface-card">
        <div className="mx-auto flex max-w-[1160px] flex-col gap-md px-md py-md sm:flex-row sm:items-center sm:justify-between sm:px-lg sm:py-lg">
          <div className="flex items-start gap-md sm:items-center">
            <div
              className="flex h-[40px] w-[40px] shrink-0 items-center justify-center rounded-md bg-primary text-on-primary"
              aria-hidden="true"
            >
              <MessageSquare size={22} />
            </div>
            <div className="flex flex-col gap-xs">
              <h1 className="font-headline text-headline-md text-balance text-on-surface">
                Twitter Sentiment Analysis
              </h1>
              <p className="font-body text-body-sm text-pretty text-on-surface-variant">
                Understand public sentiment through text analysis.
              </p>
            </div>
          </div>

          <div className="flex items-center">
            <button
              type="button"
              onClick={refreshMonitoring}
              disabled={monitoringLoading}
              className="inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-sm rounded-sm border border-border bg-surface-card px-md py-sm text-on-surface transition-colors duration-200 ease-state-change hover:border-border-strong hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 focus-visible:ring-offset-surface-card disabled:cursor-not-allowed disabled:opacity-60"
            >
              <RefreshCw
                size={18}
                className={
                  monitoringLoading ? "animate-spin text-primary" : "text-primary"
                }
                aria-hidden="true"
              />
              <span className="font-label text-label-md">Refresh Data</span>
            </button>
          </div>
        </div>
      </header>

      {/* Main Dashboard Content */}
      <main className="mx-auto flex w-full max-w-[1160px] flex-1 flex-col gap-lg px-md py-lg sm:px-lg sm:py-xl">
        {/* Section 1: Analyzer & Prediction Result */}
        <section
          aria-label="Sentiment analysis workspace"
          className="grid grid-cols-1 items-stretch gap-lg lg:grid-cols-2"
        >
          <TweetAnalyzer
            text={text}
            onTextChange={handleTextChange}
            onAnalyze={handleAnalyze}
            loading={loading}
            error={error}
          />
          <PredictionResult result={result} loading={loading} />
        </section>

        {/* Monitoring Alert */}
        {monitoringError && (
          <div
            role="alert"
            className="flex items-center gap-sm rounded-sm border border-negative/30 bg-negative-bg px-md py-sm text-body-sm text-negative-text"
          >
            <AlertTriangle size={16} className="shrink-0 text-negative" />
            <span>Failed to load monitoring data: {monitoringError}</span>
          </div>
        )}

        {/* Section 2: Monitoring Overview */}
        <MonitoringSummary summary={summary} loading={monitoringLoading} />

        {/* Section 3: Recent Predictions & History */}
        <PredictionHistory
          predictions={history}
          loading={monitoringLoading}
        />
      </main>
    </div>
  );
}
