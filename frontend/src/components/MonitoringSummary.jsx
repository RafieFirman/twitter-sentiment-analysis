import {
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
} from "recharts";
import { Activity, ArrowDownRight, ArrowUpRight } from "lucide-react";

const COLORS = {
  Positive: "#10b981",
  Negative: "#ef4444",
};

function StatCard({ label, value, className }) {
  return (
    <div className={`rounded-xl border px-4 py-3 ${className}`}>
      <p className="text-xs font-medium uppercase tracking-wide opacity-70">
        {label}
      </p>
      <p className="mt-1 text-2xl font-bold">{value}</p>
    </div>
  );
}

export default function MonitoringSummary({ summary, loading, error }) {
  const distribution = summary?.sentiment_distribution ?? {
    Positive: 0,
    Negative: 0,
  };
  const modelDistribution = summary?.model_distribution ?? {};
  const total = summary?.total_predictions ?? 0;
  const pieData = [
    { name: "Positive", value: distribution.Positive ?? 0 },
    { name: "Negative", value: distribution.Negative ?? 0 },
  ];

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-4 flex items-start gap-3">
        <div className="rounded-xl bg-indigo-50 p-2 text-indigo-600">
          <Activity size={20} />
        </div>
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Monitoring Overview
          </h2>
          <p className="text-sm text-slate-500">
            Ringkasan prediksi yang tercatat pada log JSON.
          </p>
        </div>
      </div>

      {error ? (
        <p className="mb-4 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-700">
          {error}
        </p>
      ) : null}

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <StatCard
          label="Total Prediksi"
          value={loading && !summary ? "..." : total}
          className="border-slate-200 bg-slate-50 text-slate-800"
        />
        <StatCard
          label="Positive"
          value={loading && !summary ? "..." : distribution.Positive ?? 0}
          className="border-emerald-200 bg-emerald-50 text-emerald-800"
        />
        <StatCard
          label="Negative"
          value={loading && !summary ? "..." : distribution.Negative ?? 0}
          className="border-red-200 bg-red-50 text-red-800"
        />
      </div>

      <div className="mt-5 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="h-56 rounded-xl border border-slate-100 bg-slate-50 p-2">
          {total > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={pieData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={45}
                  outerRadius={75}
                  paddingAngle={3}
                >
                  {pieData.map((entry) => (
                    <Cell
                      key={entry.name}
                      fill={COLORS[entry.name]}
                    />
                  ))}
                </Pie>
                <Tooltip />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          ) : (
            <div className="flex h-full items-center justify-center text-sm text-slate-400">
              Belum ada data untuk ditampilkan.
            </div>
          )}
        </div>

        <div className="flex flex-col justify-center gap-3 rounded-xl border border-slate-100 bg-slate-50 p-4">
          <p className="text-sm font-medium text-slate-600">
            Distribusi sentimen
          </p>
          <div className="flex items-center justify-between rounded-lg bg-white px-3 py-2 text-sm">
            <span className="flex items-center gap-2 text-emerald-700">
              <ArrowUpRight size={16} /> Positive
            </span>
            <span className="font-semibold text-slate-800">
              {distribution.Positive ?? 0}
            </span>
          </div>
          <div className="flex items-center justify-between rounded-lg bg-white px-3 py-2 text-sm">
            <span className="flex items-center gap-2 text-red-700">
              <ArrowDownRight size={16} /> Negative
            </span>
            <span className="font-semibold text-slate-800">
              {distribution.Negative ?? 0}
            </span>
          </div>
          <p className="text-xs text-slate-400">
            Prediksi terakhir:{" "}
            {summary?.last_prediction_at
              ? new Date(summary.last_prediction_at).toLocaleString("id-ID")
              : "belum ada"}
          </p>
        </div>
      </div>

      <div className="mt-4 rounded-xl border border-slate-100 bg-slate-50 p-3">
        <p className="text-xs font-medium uppercase tracking-wide text-slate-400">
          Versi model
        </p>
        {Object.keys(modelDistribution).length > 0 ? (
          <div className="mt-2 space-y-1.5">
            {Object.entries(modelDistribution).map(([model, count]) => (
              <div
                key={model}
                className="flex items-center justify-between gap-3 text-sm"
              >
                <span className="truncate font-mono text-xs text-slate-600">
                  {model}
                </span>
                <span className="shrink-0 font-semibold text-slate-800">
                  {count}
                </span>
              </div>
            ))}
          </div>
        ) : (
          <p className="mt-1 text-sm text-slate-400">
            Belum ada data versi model.
          </p>
        )}
      </div>
    </section>
  );
}
