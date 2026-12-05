import {
  CheckCircle2,
  Sparkles,
  XCircle,
} from "lucide-react";

function ProbabilityBar({ label, value, color }) {
  const percentage = Math.round(value * 1000) / 10;

  return (
    <div>
      <div className="mb-1 flex items-center justify-between text-xs font-medium text-slate-600">
        <span>{label}</span>
        <span>{percentage}%</span>
      </div>
      <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
        <div
          className={`h-2 rounded-full ${color}`}
          style={{ width: `${percentage}%` }}
        />
      </div>
    </div>
  );
}

export default function PredictionResult({ result }) {
  if (!result) {
    return (
      <section className="flex flex-col rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-lg font-semibold text-slate-900">
          Prediction Result
        </h2>
        <p className="text-sm text-slate-500">
          Hasil analisis akan tampil di sini.
        </p>

        <div className="mt-6 flex flex-1 flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50 px-6 py-12 text-center">
          <Sparkles size={28} className="text-slate-300" />
          <p className="mt-3 text-sm text-slate-400">
            Belum ada hasil. Masukkan tweet dan klik Analyze Sentiment.
          </p>
        </div>
      </section>
    );
  }

  const isPositive = result.sentiment === "Positive";
  const positive = result.probabilities?.Positive ?? 0;
  const negative = result.probabilities?.Negative ?? 0;
  const Icon = isPositive ? CheckCircle2 : XCircle;

  return (
    <section
      aria-live="polite"
      className="flex flex-col rounded-2xl border border-slate-200 bg-white p-6 shadow-sm"
    >
      <h2 className="text-lg font-semibold text-slate-900">
        Prediction Result
      </h2>
      <p className="text-sm text-slate-500">
        Hasil terbaru dari tweet yang dianalisis.
      </p>

      <div
        className={`mt-4 flex items-center gap-3 rounded-xl border px-4 py-4 ${
          isPositive
            ? "border-emerald-200 bg-emerald-50 text-emerald-800"
            : "border-red-200 bg-red-50 text-red-800"
        }`}
      >
        <Icon size={28} />
        <div>
          <p className="text-xs font-medium uppercase tracking-wide opacity-70">
            Sentimen
          </p>
          <p className="text-xl font-bold">{result.sentiment}</p>
        </div>
      </div>

      <div className="mt-5 space-y-4">
        <ProbabilityBar
          label="Positive"
          value={positive}
          color="bg-emerald-500"
        />
        <ProbabilityBar
          label="Negative"
          value={negative}
          color="bg-red-500"
        />
      </div>

      <div className="mt-5">
        <p className="mb-1 text-xs font-medium uppercase tracking-wide text-slate-400">
          Teks hasil preprocessing
        </p>
        <p className="min-h-10 rounded-xl bg-slate-900 px-3 py-2 font-mono text-xs leading-5 text-slate-100">
          {result.processed_text || "-"}
        </p>
      </div>

      {typeof result.recorded === "boolean" ? (
        <p
          className={`mt-3 text-xs font-medium ${
            result.recorded ? "text-emerald-600" : "text-amber-600"
          }`}
        >
          {result.recorded
            ? "Prediksi tercatat di monitoring."
            : "Prediksi tidak tercatat di monitoring."}
        </p>
      ) : null}
    </section>
  );
}
