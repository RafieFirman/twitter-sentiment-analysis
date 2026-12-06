import { useEffect, useMemo, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Lock,
  SearchX,
  TrendingDown,
  TrendingUp,
} from "lucide-react";

const PAGE_SIZE = 8;

const SENTIMENT_FILTERS = [
  { value: "all", label: "All" },
  { value: "Positive", label: "Positive" },
  { value: "Negative", label: "Negative" },
];

function pad2(value) {
  return String(value).padStart(2, "0");
}

function toDateKey(date) {
  return `${date.getFullYear()}-${pad2(date.getMonth() + 1)}-${pad2(
    date.getDate(),
  )}`;
}

function formatDateTime(date) {
  return date.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  });
}

function formatDateLabel(date) {
  const today = new Date();
  if (toDateKey(date) === toDateKey(today)) return "Today";

  const yesterday = new Date(today);
  yesterday.setDate(today.getDate() - 1);
  if (toDateKey(date) === toDateKey(yesterday)) return "Yesterday";

  return date.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

function SentimentBadge({ sentiment }) {
  const isPositive = sentiment === "Positive";

  return (
    <span
      className={`inline-flex items-center gap-xs rounded-[3px] border px-sm py-xs ${
        isPositive
          ? "border-positive/25 bg-positive-bg text-positive-text"
          : "border-negative/25 bg-negative-bg text-negative-text"
      }`}
    >
      {isPositive ? (
        <TrendingUp size={14} className="text-positive" aria-hidden="true" />
      ) : (
        <TrendingDown size={14} className="text-negative" aria-hidden="true" />
      )}
      <span className="font-label text-label-md">{sentiment}</span>
    </span>
  );
}

export default function PredictionHistory({ predictions, loading }) {
  const [sentimentFilter, setSentimentFilter] = useState("all");
  const [dateFilter, setDateFilter] = useState("all");
  const [sortBy, setSortBy] = useState("newest");
  const [currentPage, setCurrentPage] = useState(1);

  const records = useMemo(() => {
    return predictions.map((item) => {
      const date = new Date(item.timestamp_utc);
      const isValidDate = !Number.isNaN(date.getTime());

      return {
        id: item.id,
        order: Number(item.id) || 0,
        time: isValidDate ? date.getTime() : 0,
        timestamp: isValidDate
          ? formatDateTime(date)
          : (item.timestamp_utc ?? "-"),
        dateKey: isValidDate ? toDateKey(date) : "unknown",
        dateLabel: isValidDate ? formatDateLabel(date) : "Unknown date",
        sentiment: item.sentiment,
        positive: item.probabilities?.Positive ?? 0,
        negative: item.probabilities?.Negative ?? 0,
      };
    });
  }, [predictions]);

  const dateOptions = useMemo(() => {
    const seen = new Map();

    records.forEach((record) => {
      if (record.dateKey === "unknown" || seen.has(record.dateKey)) return;
      seen.set(record.dateKey, record.dateLabel);
    });

    return Array.from(seen, ([key, label]) => ({ key, label }));
  }, [records]);

  useEffect(() => {
    if (
      dateFilter !== "all" &&
      !dateOptions.some((option) => option.key === dateFilter)
    ) {
      setDateFilter("all");
    }
  }, [dateFilter, dateOptions]);

  const filteredRecords = useMemo(() => {
    const rows = records.filter((record) => {
      if (
        sentimentFilter !== "all" &&
        record.sentiment !== sentimentFilter
      ) {
        return false;
      }

      if (dateFilter !== "all" && record.dateKey !== dateFilter) {
        return false;
      }

      return true;
    });

    rows.sort((a, b) => {
      if (sortBy === "oldest") {
        return a.time - b.time || a.order - b.order;
      }

      if (sortBy === "pos-desc") {
        return b.positive - a.positive;
      }

      if (sortBy === "neg-desc") {
        return b.negative - a.negative;
      }

      return b.time - a.time || b.order - a.order;
    });

    return rows;
  }, [records, sentimentFilter, dateFilter, sortBy]);

  const totalPages = Math.max(
    1,
    Math.ceil(filteredRecords.length / PAGE_SIZE),
  );
  const safePage = Math.min(currentPage, totalPages);
  const startIndex = (safePage - 1) * PAGE_SIZE;
  const pageRows = filteredRecords.slice(startIndex, startIndex + PAGE_SIZE);

  const hasActiveFilter =
    sentimentFilter !== "all" || dateFilter !== "all" || sortBy !== "newest";
  const isInitialLoading = loading && predictions.length === 0;

  function handleSentimentFilter(value) {
    setSentimentFilter(value);
    setCurrentPage(1);
  }

  function handleDateFilter(value) {
    setDateFilter(value);
    setCurrentPage(1);
  }

  function handleSort(value) {
    setSortBy(value);
    setCurrentPage(1);
  }

  function resetFilters() {
    setSentimentFilter("all");
    setDateFilter("all");
    setSortBy("newest");
    setCurrentPage(1);
  }

  return (
    <section
      aria-labelledby="recent-heading"
      className="flex flex-col gap-lg rounded-lg border border-border bg-surface-card p-lg text-on-surface-card"
    >
      <header className="flex flex-col gap-sm sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-col gap-xs">
          <h2
            id="recent-heading"
            className="font-headline text-headline-sm text-on-surface-card"
          >
            Recent Predictions &amp; History
          </h2>
          <p className="font-body text-body-sm text-pretty text-on-surface-variant">
            Filter, sort, and review recorded predictions. Original text is not
            stored to protect privacy.
          </p>
        </div>
        <span className="inline-flex items-center gap-xs self-start rounded-[3px] border border-border bg-surface px-sm py-xs text-on-surface-variant sm:self-auto">
          <Lock size={15} className="text-primary" aria-hidden="true" />
          <span className="font-label text-label-sm">Privacy Protected</span>
        </span>
      </header>

      {/* Filter & Sort Toolbar */}
      <div className="flex flex-col gap-sm border-t border-border pt-md sm:flex-row sm:items-center sm:justify-between">
        <div
          className="inline-flex items-center gap-xs self-start rounded-sm border border-border bg-surface p-xs"
          role="group"
          aria-label="Filter by sentiment"
        >
          {SENTIMENT_FILTERS.map((filter) => {
            const isActive = sentimentFilter === filter.value;

            return (
              <button
                key={filter.value}
                type="button"
                aria-pressed={isActive}
                onClick={() => handleSentimentFilter(filter.value)}
                className={`min-h-[44px] cursor-pointer rounded-[3px] border px-md py-xs font-label text-label-md transition-colors duration-200 ease-state-change ${
                  isActive
                    ? "border-border bg-surface-card text-on-surface"
                    : "border-transparent bg-transparent text-on-surface-variant hover:text-on-surface"
                }`}
              >
                {filter.label}
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-sm">
          <label htmlFor="date-filter" className="sr-only">
            Filter by date
          </label>
          <select
            id="date-filter"
            aria-label="Filter by date"
            value={dateFilter}
            onChange={(event) => handleDateFilter(event.target.value)}
            className="min-h-[44px] rounded-sm border border-border bg-surface-card py-sm pl-md pr-xl font-body text-body-sm text-on-surface transition-colors duration-200 ease-state-change focus:border-primary focus:outline-none focus:ring-2 focus:ring-primary/20"
          >
            <option value="all">All dates</option>
            {dateOptions.map((option) => (
              <option key={option.key} value={option.key}>
                {option.label}
              </option>
            ))}
          </select>

          <label htmlFor="sort-select" className="sr-only">
            Sort predictions
          </label>
          <select
            id="sort-select"
            aria-label="Sort predictions"
            value={sortBy}
            onChange={(event) => handleSort(event.target.value)}
            className="min-h-[44px] rounded-sm border border-border bg-surface-card py-sm pl-md pr-xl font-body text-body-sm text-on-surface transition-colors duration-200 ease-state-change focus:border-primary focus:outline-none focus:ring-2 focus:ring-primary/20"
          >
            <option value="newest">Sort: Newest</option>
            <option value="oldest">Sort: Oldest</option>
            <option value="pos-desc">Highest Positive</option>
            <option value="neg-desc">Highest Negative</option>
          </select>

          {hasActiveFilter && (
            <button
              type="button"
              onClick={resetFilters}
              className="inline-flex min-h-[44px] cursor-pointer items-center justify-center rounded-sm px-sm py-sm font-label text-label-md text-on-surface-variant transition-colors duration-200 ease-state-change hover:text-on-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
            >
              Reset
            </button>
          )}
        </div>
      </div>

      {isInitialLoading ? (
        <div className="flex flex-col gap-sm">
          {[1, 2, 3, 4, 5].map((row) => (
            <div
              key={row}
              className="h-12 w-full animate-pulse rounded-md bg-surface-muted/60"
            />
          ))}
        </div>
      ) : filteredRecords.length === 0 ? (
        <div className="flex flex-col items-center justify-center rounded-md border border-dashed border-border bg-surface/50 p-xl text-center">
          <div
            className="mb-md flex h-[44px] w-[44px] items-center justify-center rounded-md bg-surface-muted text-primary"
            aria-hidden="true"
          >
            <SearchX size={22} />
          </div>
          <h3 className="mb-xs font-title text-title-md text-on-surface">
            {predictions.length === 0
              ? "No predictions yet"
              : "No matching predictions"}
          </h3>
          <p className="mb-md max-w-[20rem] font-body text-body-sm text-pretty text-on-surface-variant">
            {predictions.length === 0
              ? "Your recorded predictions will appear here after you analyze some text."
              : "No recorded predictions match your current filter selection."}
          </p>
          {hasActiveFilter && (
            <button
              type="button"
              onClick={resetFilters}
              className="inline-flex min-h-[44px] cursor-pointer items-center justify-center rounded-sm bg-primary px-md py-sm font-label text-label-md text-on-primary transition-colors duration-200 ease-state-change hover:bg-primary-hover"
            >
              Reset Filters
            </button>
          )}
        </div>
      ) : (
        <>
          <div className="w-full">
            {/* Desktop & Tablet Table */}
            <div className="hidden w-full md:block">
              <table className="w-full border-collapse text-left">
                <thead>
                  <tr className="border-b border-border">
                    <th
                      scope="col"
                      className="py-sm pr-md font-label text-label-sm uppercase text-on-surface-variant"
                    >
                      Date &amp; Time
                    </th>
                    <th
                      scope="col"
                      className="px-md py-sm font-label text-label-sm uppercase text-on-surface-variant"
                    >
                      Sentiment
                    </th>
                    <th
                      scope="col"
                      className="px-md py-sm text-right font-label text-label-sm uppercase text-on-surface-variant"
                    >
                      Positive Probability
                    </th>
                    <th
                      scope="col"
                      className="py-sm pl-md text-right font-label text-label-sm uppercase text-on-surface-variant"
                    >
                      Negative Probability
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {pageRows.map((row) => (
                    <tr
                      key={row.id}
                      className="transition-colors duration-200 ease-state-change hover:bg-surface/60"
                    >
                      <td className="py-md pr-md font-body text-body-sm tabular-nums text-on-surface">
                        {row.timestamp}
                      </td>
                      <td className="px-md py-md">
                        <SentimentBadge sentiment={row.sentiment} />
                      </td>
                      <td className="px-md py-md text-right font-label text-label-md tabular-nums text-on-surface">
                        {(row.positive * 100).toFixed(1)}%
                      </td>
                      <td className="py-md pl-md text-right font-body text-body-sm tabular-nums text-on-surface-variant">
                        {(row.negative * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Mobile Compact Record Cards */}
            <div className="flex flex-col gap-sm md:hidden">
              {pageRows.map((row) => (
                <div
                  key={row.id}
                  className="flex flex-col gap-sm rounded-md border border-border bg-surface/40 p-md"
                >
                  <div className="flex items-center justify-between gap-sm">
                    <span className="font-body text-body-sm tabular-nums text-on-surface-variant">
                      {row.timestamp}
                    </span>
                    <SentimentBadge sentiment={row.sentiment} />
                  </div>
                  <div className="grid grid-cols-2 gap-sm border-t border-border pt-xs">
                    <div className="flex flex-col">
                      <span className="font-label text-label-sm text-on-surface-variant">
                        Positive
                      </span>
                      <span className="font-label text-label-md tabular-nums text-on-surface">
                        {(row.positive * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="flex flex-col">
                      <span className="font-label text-label-sm text-on-surface-variant">
                        Negative
                      </span>
                      <span className="font-label text-label-md tabular-nums text-on-surface-variant">
                        {(row.negative * 100).toFixed(1)}%
                      </span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Pagination Footer */}
          <footer className="flex flex-col gap-md border-t border-border pt-md sm:flex-row sm:items-center sm:justify-between">
            <span className="font-body text-body-sm tabular-nums text-on-surface-variant">
              Showing {startIndex + 1}–{startIndex + pageRows.length} of{" "}
              {filteredRecords.length} predictions
            </span>
            <div className="flex items-center gap-sm">
              <button
                type="button"
                onClick={() => setCurrentPage(Math.max(1, safePage - 1))}
                disabled={safePage <= 1}
                className="inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-xs rounded-sm border border-border bg-surface-card px-md py-sm text-on-surface transition-colors duration-200 ease-state-change hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary disabled:cursor-not-allowed disabled:border-border disabled:bg-surface disabled:text-on-surface-variant"
              >
                <ChevronLeft size={18} aria-hidden="true" />
                <span className="font-label text-label-md">Previous</span>
              </button>
              <span className="whitespace-nowrap px-sm font-label text-label-md tabular-nums text-on-surface">
                Page {safePage} of {totalPages}
              </span>
              <button
                type="button"
                onClick={() =>
                  setCurrentPage(Math.min(totalPages, safePage + 1))
                }
                disabled={safePage >= totalPages}
                className="inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-xs rounded-sm border border-border bg-surface-card px-md py-sm text-on-surface transition-colors duration-200 ease-state-change hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary disabled:cursor-not-allowed disabled:border-border disabled:bg-surface disabled:text-on-surface-variant"
              >
                <span className="font-label text-label-md">Next</span>
                <ChevronRight size={18} aria-hidden="true" />
              </button>
            </div>
          </footer>
        </>
      )}
    </section>
  );
}
