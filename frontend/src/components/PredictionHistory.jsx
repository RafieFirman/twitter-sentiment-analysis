import { History } from "lucide-react";

function formatTime(timestamp) {
  if (!timestamp) {
    return "-";
  }

  const date = new Date(timestamp);

  if (Number.isNaN(date.getTime())) {
    return timestamp;
  }

  return date.toLocaleString("id-ID", {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

function SentimentBadge({ sentiment }) {
  const isPositive = sentiment === "Positive";

  return (
    <span
      className={`inline-flex rounded-full px-2.5 py-1 text-xs font-semibold ${
        isPositive
          ? "bg-emerald-100 text-emerald-700"
          : "bg-red-100 text-red-700"
      }`}
    >
      {sentiment}
    </span>
  );
}

export default function PredictionHistory({ predictions, loading, error }) {
  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-4 flex items-start gap-3">
        <div className="rounded-xl bg-slate-100 p-2 text-slate-600">
          <History size={20} />
        </div>
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Recent Predictions
          </h2>
          <p className="text-sm text-slate-500">
            Riwayat prediksi terbaru. Teks tweet tidak disimpan.
          </p>
        </div>
      </div>

      {error ? (
        <p className="mb-4 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-700">
          {error}
        </p>
      ) : null}

      {loading && predictions.length === 0 ? (
        <p className="py-8 text-center text-sm text-slate-400">
          Memuat riwayat...
        </p>
      ) : predictions.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50 py-10 text-center">
          <p className="text-sm text-slate-400">
            Belum ada riwayat prediksi.
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="min-w-full text-left text-sm">
            <thead>
              <tr className="border-b border-slate-100 text-xs uppercase tracking-wide text-slate-400">
                <th className="px-3 py-2 font-medium">Waktu</th>
                <th className="px-3 py-2 font-medium">Sentimen</th>
                <th className="px-3 py-2 font-medium">Positive</th>
                <th className="px-3 py-2 font-medium">Negative</th>
              </tr>
            </thead>
            <tbody>
              {predictions.map((item) => (
                <tr
                  key={item.id}
                  className="border-b border-slate-50 last:border-0"
                >
                  <td className="whitespace-nowrap px-3 py-3 text-slate-500">
                    {formatTime(item.timestamp_utc)}
                  </td>
                  <td className="px-3 py-3">
                    <SentimentBadge sentiment={item.sentiment} />
                  </td>
                  <td className="px-3 py-3 text-slate-600">
                    {((item.probabilities?.Positive ?? 0) * 100).toFixed(1)}%
                  </td>
                  <td className="px-3 py-3 text-slate-600">
                    {((item.probabilities?.Negative ?? 0) * 100).toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
