import { useCallback, useEffect, useState } from "react";
import {
  BrainCircuit,
  RefreshCw,
  Server,
  WifiOff,
} from "lucide-react";

import TweetAnalyzer from "./components/TweetAnalyzer.jsx";
import PredictionResult from "./components/PredictionResult.jsx";
import MonitoringSummary from "./components/MonitoringSummary.jsx";
import PredictionHistory from "./components/PredictionHistory.jsx";
import ModelInfo from "./components/ModelInfo.jsx";
import {
  getHealth,
  getMonitoringHistory,
  getMonitoringSummary,
  predictSentiment,
} from "./services/api.js";

export default function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");

  const [summary, setSummary] = useState(null);
  const [history, setHistory] = useState([]);
  const [monitoringLoading, setMonitoringLoading] = useState(true);
  const [monitoringError, setMonitoringError] = useState("");

  const refreshMonitoring = useCallback(async () => {
    setMonitoringLoading(true);

    try {
      const [summaryData, historyData] = await Promise.all([
        getMonitoringSummary(),
        getMonitoringHistory(8),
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

  const refreshHealth = useCallback(async () => {
    try {
      const data = await getHealth();
      setHealth(data);
      setHealthError("");
    } catch (requestError) {
      setHealth(null);
      setHealthError(requestError.message);
    }
  }, []);

  const refreshData = useCallback(async () => {
    await Promise.allSettled([refreshMonitoring(), refreshHealth()]);
  }, [refreshMonitoring, refreshHealth]);

  useEffect(() => {
    refreshData();
  }, [refreshData]);

  async function handleAnalyze() {
    const trimmedText = text.trim();

    if (!trimmedText) {
      setError("Masukkan teks tweet terlebih dahulu.");
      setResult(null);
      return;
    }

    setLoading(true);
    setError("");

    try {
      const data = await predictSentiment(trimmedText);
      setResult(data);
      await refreshMonitoring();
    } catch (requestError) {
      setError(requestError.message);
      setResult(null);
      refreshHealth();
    } finally {
      setLoading(false);
    }
  }

  const backendOnline = Boolean(health);
  const modelAvailable = Boolean(health?.model?.available);

  return (
    <div className="min-h-screen bg-slate-50">
      <main className="mx-auto flex max-w-6xl flex-col gap-5 px-4 py-8 sm:px-6 lg:py-10">
        <header className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex flex-col gap-5 md:flex-row md:items-start md:justify-between">
            <div className="flex items-start gap-3">
              <div className="rounded-2xl bg-gradient-to-br from-sky-500 to-indigo-600 p-3 text-white shadow-sm">
                <BrainCircuit size={26} />
              </div>
              <div>
                <h1 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
                  Twitter Sentiment Analysis
                </h1>
                <p className="mt-1 max-w-2xl text-sm leading-6 text-slate-500">
                  Analisis sentimen tweet menggunakan Logistic Regression dan
                  Bag of Words, lengkap dengan probabilitas dan monitoring
                  prediksi.
                </p>
              </div>
            </div>

            <div className="flex flex-col items-start gap-2 md:items-end">
              <span
                className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-semibold ${
                  backendOnline && modelAvailable
                    ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                    : "border-amber-200 bg-amber-50 text-amber-700"
                }`}
              >
                {backendOnline ? <Server size={13} /> : <WifiOff size={13} />}
                {backendOnline
                  ? modelAvailable
                    ? "Backend & model siap"
                    : "Model tidak tersedia"
                  : healthError || "Backend offline"}
              </span>

              <button
                type="button"
                onClick={refreshData}
                disabled={monitoringLoading}
                className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
              >
                <RefreshCw
                  size={13}
                  className={monitoringLoading ? "animate-spin" : ""}
                />
                Refresh data
              </button>
            </div>
          </div>
        </header>

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <TweetAnalyzer
            text={text}
            onTextChange={setText}
            onAnalyze={handleAnalyze}
            loading={loading}
            error={error}
          />
          <PredictionResult result={result} />
        </div>

        <MonitoringSummary
          summary={summary}
          loading={monitoringLoading}
          error={monitoringError}
        />

        <PredictionHistory
          predictions={history}
          loading={monitoringLoading}
          error={monitoringError}
        />

        <ModelInfo health={health} />

        <footer className="pb-4 pt-2 text-center text-xs text-slate-400">
          Berjalan lokal pada http://localhost:8000. Data monitoring
          disimpan pada reports/monitoring/prediction_logs.json tanpa teks
          tweet mentah.
        </footer>
      </main>
    </div>
  );
}
