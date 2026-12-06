import {
  ChartNoAxesColumn,
  Loader2,
  TrendingDown,
  TrendingUp,
} from "lucide-react";

function formatPercent(value) {
  return `${value.toFixed(1)}%`;
}

function ProbabilityBar({ label, value, barClass, textClass }) {
  const percentage = Math.min(100, Math.max(0, value * 100));

  return (
    <div className="flex flex-col gap-xs">
      <div className="flex items-center justify-between gap-sm">
        <span className="font-label text-label-md text-on-surface">{label}</span>
        <span
          className={`font-label text-label-md tabular-nums ${textClass}`}
        >
          {formatPercent(percentage)}
        </span>
      </div>
      <div
        className="h-sm w-full overflow-hidden rounded-[3px] bg-border"
        role="progressbar"
        aria-label={label}
        aria-valuemin="0"
        aria-valuemax="100"
        aria-valuenow={Math.round(percentage)}
      >
        <div
          className={`h-full rounded-[3px] transition-all duration-300 ease-surface-enter ${barClass}`}
          style={{ width: `${percentage}%` }}
        />
      </div>
    </div>
  );
}

export default function PredictionResult({ result, loading }) {
  return (
    <article
      className="flex h-full flex-col gap-md rounded-lg border border-border bg-surface-card p-lg text-on-surface-card"
      aria-live="polite"
    >
      <header className="flex flex-col gap-xs">
        <h2 className="font-headline text-headline-sm text-on-surface-card">
          Prediction Result
        </h2>
        <p className="font-body text-body-sm text-pretty text-on-surface-variant">
          Classification outcome and probability breakdown.
        </p>
      </header>

      {loading ? (
        <div className="flex min-h-[232px] flex-1 flex-col items-center justify-center rounded-md border border-border bg-surface/50 p-xl text-center">
          <div
            className="mb-md flex h-[40px] w-[40px] items-center justify-center rounded-md bg-surface-muted text-primary"
            aria-hidden="true"
          >
            <Loader2 size={22} className="animate-spin" />
          </div>
          <p className="font-label text-label-lg text-on-surface">
            Analyzing text...
          </p>
          <p className="mt-xs font-body text-body-sm text-on-surface-variant">
            Calculating positive and negative probabilities.
          </p>
        </div>
      ) : !result ? (
        <div className="flex min-h-[232px] flex-1 flex-col items-center justify-center rounded-md border border-dashed border-border bg-surface/50 p-xl text-center">
          <div
            className="mb-md flex h-[44px] w-[44px] items-center justify-center rounded-md bg-surface-muted text-primary"
            aria-hidden="true"
          >
            <ChartNoAxesColumn size={22} />
          </div>
          <h3 className="mb-xs font-title text-title-md text-on-surface">
            Ready to analyze
          </h3>
          <p className="max-w-[20rem] font-body text-body-sm text-pretty text-on-surface-variant">
            Your sentiment analysis result will appear here.
          </p>
        </div>
      ) : (
        <div
          key={`${result.processed_text || ""}-${result.sentiment}-${result.probabilities?.Positive ?? ""}`}
          className="animate-fade-in flex min-h-[232px] flex-1 flex-col justify-between gap-lg rounded-md border border-border bg-surface/40 p-lg"
        >
          <div className="flex flex-wrap items-center justify-between gap-md border-b border-border pb-md">
            <div className="flex flex-col gap-xs">
              <span className="font-label text-label-sm uppercase text-on-surface-variant">
                Predicted Sentiment
              </span>
              <div className="flex items-center gap-sm">
                <span
                  role="status"
                  className={`inline-flex items-center gap-xs rounded-[3px] border px-sm py-xs ${
                    result.sentiment === "Positive"
                      ? "border-positive/25 bg-positive-bg text-positive-text"
                      : "border-negative/25 bg-negative-bg text-negative-text"
                  }`}
                >
                  {result.sentiment === "Positive" ? (
                    <TrendingUp
                      size={16}
                      className="text-positive"
                      aria-hidden="true"
                    />
                  ) : (
                    <TrendingDown
                      size={16}
                      className="text-negative"
                      aria-hidden="true"
                    />
                  )}
                  <span className="font-label text-label-lg">
                    {result.sentiment}
                  </span>
                </span>
              </div>
            </div>

            <div className="flex flex-col items-start gap-xs sm:items-end">
              <span className="font-label text-label-sm uppercase text-on-surface-variant">
                Confidence
              </span>
              <span className="font-headline text-headline-md tabular-nums text-on-surface">
                {formatPercent(
                  Math.max(
                    result.probabilities?.Positive ?? 0,
                    result.probabilities?.Negative ?? 0,
                  ) * 100,
                )}
              </span>
            </div>
          </div>

          <div className="flex flex-col gap-md">
            <ProbabilityBar
              label="Positive Probability"
              value={result.probabilities?.Positive ?? 0}
              barClass="bg-positive"
              textClass="text-positive-text"
            />
            <ProbabilityBar
              label="Negative Probability"
              value={result.probabilities?.Negative ?? 0}
              barClass="bg-negative"
              textClass="text-negative-text"
            />
          </div>

          <div className="flex flex-col gap-xs">
            <span className="font-label text-label-sm uppercase text-on-surface-variant">
              Processed Text
            </span>
            <p className="min-h-10 break-words rounded-sm border border-border bg-surface-card px-md py-sm font-mono text-body-sm text-on-surface-variant">
              {result.processed_text || "-"}
            </p>
          </div>

          {typeof result.recorded === "boolean" && (
            <p
              className={`font-label text-label-md ${
                result.recorded ? "text-positive-text" : "text-negative-text"
              }`}
            >
              {result.recorded
                ? "Prediction saved to the monitoring log."
                : "Prediction was not saved to the monitoring log."}
            </p>
          )}
        </div>
      )}
    </article>
  );
}
