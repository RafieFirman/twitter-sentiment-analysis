import { BarChart3, TrendingDown, TrendingUp } from "lucide-react";

const DONUT_RADIUS = 44;
const DONUT_CIRCUMFERENCE = 2 * Math.PI * DONUT_RADIUS;

const TONES = {
  neutral: {
    card: "border border-border bg-surface",
    label: "text-on-surface-variant",
    icon: "text-primary",
    value: "text-on-surface",
  },
  positive: {
    card: "border border-positive/30 bg-positive-bg/50",
    label: "text-positive-text",
    icon: "text-positive",
    value: "text-positive-text",
  },
  negative: {
    card: "border border-negative/30 bg-negative-bg/50",
    label: "text-negative-text",
    icon: "text-negative",
    value: "text-negative-text",
  },
};

function formatLastPrediction(timestamp) {
  if (!timestamp) return "No predictions yet";
  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) return timestamp;

  return date.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  });
}

function formatPercent(value) {
  return `${value.toFixed(1)}%`;
}

function KpiCard({ tone = "neutral", icon: Icon, label, value, meta, loading }) {
  const styles = TONES[tone];

  return (
    <article
      className={`flex h-full flex-col justify-between gap-sm rounded-md p-md ${styles.card}`}
    >
      <div className="flex items-center justify-between gap-sm">
        <span className={`font-label text-label-sm uppercase ${styles.label}`}>
          {label}
        </span>
        <Icon size={18} className={styles.icon} aria-hidden="true" />
      </div>
      <div className="flex items-center justify-between gap-sm">
        {loading ? (
          <span className="h-[38px] w-16 animate-pulse rounded-md bg-current/10" />
        ) : (
          <span
            className={`font-display text-display-sm tabular-nums ${styles.value}`}
          >
            {value}
          </span>
        )}
        {!loading && meta}
      </div>
    </article>
  );
}

function DonutChart({ total, positivePercentage, negativePercentage }) {
  const positiveDash = (positivePercentage / 100) * DONUT_CIRCUMFERENCE;

  return (
    <div className="relative flex h-[168px] w-[168px] items-center justify-center">
      <svg
        viewBox="0 0 120 120"
        className="h-full w-full -rotate-90"
        role="img"
        aria-label={`Donut chart showing ${formatPercent(positivePercentage)} Positive and ${formatPercent(negativePercentage)} Negative sentiment distribution`}
      >
        <circle
          cx="60"
          cy="60"
          r={DONUT_RADIUS}
          fill="none"
          stroke="#E6E5DC"
          strokeWidth="18"
        />
        {total > 0 && (
          <>
            <circle
              cx="60"
              cy="60"
              r={DONUT_RADIUS}
              fill="none"
              stroke="#C87562"
              strokeWidth="18"
            />
            <circle
              cx="60"
              cy="60"
              r={DONUT_RADIUS}
              fill="none"
              stroke="#3C9671"
              strokeWidth="18"
              strokeDasharray={`${positiveDash.toFixed(2)} ${DONUT_CIRCUMFERENCE.toFixed(2)}`}
              strokeDashoffset="0"
              className="transition-all duration-300 ease-surface-enter"
            />
          </>
        )}
      </svg>
      <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center">
        <span className="font-headline text-headline-md tabular-nums text-on-surface">
          {total}
        </span>
        <span className="font-body text-body-sm text-on-surface-variant">
          Total
        </span>
      </div>
    </div>
  );
}

export default function MonitoringSummary({ summary, loading }) {
  const distribution = summary?.sentiment_distribution ?? {
    Positive: 0,
    Negative: 0,
  };
  const positiveCount = distribution.Positive ?? 0;
  const negativeCount = distribution.Negative ?? 0;
  const total = summary?.total_predictions ?? positiveCount + negativeCount;

  const positivePercentage = total > 0 ? (positiveCount / total) * 100 : 0;
  const negativePercentage = total > 0 ? (negativeCount / total) * 100 : 0;
  const isInitialLoading = loading && !summary;

  return (
    <section
      aria-labelledby="monitoring-heading"
      className="flex flex-col gap-lg rounded-lg border border-border bg-surface-card p-lg text-on-surface-card"
    >
      <header className="flex flex-col gap-xs">
        <h2
          id="monitoring-heading"
          className="font-headline text-headline-sm text-on-surface-card"
        >
          Monitoring Overview
        </h2>
        <p className="font-body text-body-sm text-pretty text-on-surface-variant">
          Summary of sentiment distribution recorded across system predictions.
        </p>
      </header>

      {/* Three KPI Cards */}
      <div className="grid grid-cols-1 items-stretch gap-md sm:grid-cols-3">
        <KpiCard
          icon={BarChart3}
          label="Total Predictions"
          value={total}
          meta={
            <span className="font-body text-body-sm text-on-surface-variant">
              {total > 0 ? "100% logged" : "No data yet"}
            </span>
          }
          loading={isInitialLoading}
        />
        <KpiCard
          tone="positive"
          icon={TrendingUp}
          label="Positive Predictions"
          value={positiveCount}
          meta={
            <span className="font-label text-label-md tabular-nums text-positive-text">
              {formatPercent(positivePercentage)}
            </span>
          }
          loading={isInitialLoading}
        />
        <KpiCard
          tone="negative"
          icon={TrendingDown}
          label="Negative Predictions"
          value={negativeCount}
          meta={
            <span className="font-label text-label-md tabular-nums text-negative-text">
              {formatPercent(negativePercentage)}
            </span>
          }
          loading={isInitialLoading}
        />
      </div>

      {/* Two-Column Distribution Breakdown */}
      <div className="grid grid-cols-1 items-stretch gap-lg md:grid-cols-2">
        <div className="flex flex-col items-center justify-center gap-md rounded-md border border-border bg-surface/30 p-lg">
          <DonutChart
            total={total}
            positivePercentage={positivePercentage}
            negativePercentage={negativePercentage}
          />

          <div className="flex flex-wrap items-center justify-center gap-lg">
            <div className="flex items-center gap-sm">
              <span
                className="inline-block h-[12px] w-[12px] rounded-[3px] bg-positive"
                aria-hidden="true"
              />
              <span className="font-body text-body-sm tabular-nums text-on-surface">
                Positive ({formatPercent(positivePercentage)})
              </span>
            </div>
            <div className="flex items-center gap-sm">
              <span
                className="inline-block h-[12px] w-[12px] rounded-[3px] bg-negative"
                aria-hidden="true"
              />
              <span className="font-body text-body-sm tabular-nums text-on-surface">
                Negative ({formatPercent(negativePercentage)})
              </span>
            </div>
          </div>
        </div>

        <div className="flex flex-col justify-between gap-md rounded-md border border-border bg-surface/30 p-lg">
          <div className="flex flex-col gap-md">
            <h3 className="font-title text-title-md text-on-surface">
              Sentiment Distribution Summary
            </h3>

            <div className="flex flex-col gap-sm">
              <div className="flex items-center justify-between gap-md rounded-sm border border-border bg-surface-card p-md">
                <div className="flex items-center gap-sm">
                  <TrendingUp
                    size={18}
                    className="text-positive"
                    aria-hidden="true"
                  />
                  <span className="font-label text-label-md text-positive-text">
                    Positive
                  </span>
                </div>
                <div className="flex items-baseline gap-xs tabular-nums">
                  <span className="font-title text-title-md text-on-surface">
                    {positiveCount}
                  </span>
                  <span className="font-body text-body-sm text-on-surface-variant">
                    ({formatPercent(positivePercentage)})
                  </span>
                </div>
              </div>

              <div className="flex items-center justify-between gap-md rounded-sm border border-border bg-surface-card p-md">
                <div className="flex items-center gap-sm">
                  <TrendingDown
                    size={18}
                    className="text-negative"
                    aria-hidden="true"
                  />
                  <span className="font-label text-label-md text-negative-text">
                    Negative
                  </span>
                </div>
                <div className="flex items-baseline gap-xs tabular-nums">
                  <span className="font-title text-title-md text-on-surface">
                    {negativeCount}
                  </span>
                  <span className="font-body text-body-sm text-on-surface-variant">
                    ({formatPercent(negativePercentage)})
                  </span>
                </div>
              </div>
            </div>
          </div>

          <div className="flex items-center justify-between gap-sm border-t border-border pt-md">
            <span className="font-body text-body-sm text-on-surface-variant">
              Last prediction
            </span>
            <span className="font-label text-label-md tabular-nums text-on-surface">
              {formatLastPrediction(summary?.last_prediction_at)}
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}
