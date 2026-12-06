import { AlertCircle, Loader2, Send, ThumbsDown, ThumbsUp } from "lucide-react";

const MAX_LENGTH = 500;

const SAMPLE_TEXTS = {
  positive:
    "I really love this product! The delivery was fast and the quality exceeded my expectations. #Amazing",
  negative:
    "Very disappointed with the customer support today. Waited over an hour and the issue is still unresolved.",
};

export default function TweetAnalyzer({
  text,
  onTextChange,
  onAnalyze,
  loading,
  error,
}) {
  const isEmpty = text.trim().length === 0;

  function handleKeyDown(event) {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      if (!loading && !isEmpty) {
        onAnalyze();
      }
    }
  }

  return (
    <article className="flex h-full flex-col gap-md rounded-lg border border-border bg-surface-card p-lg text-on-surface-card">
      <header className="flex flex-col gap-xs">
        <h2 className="font-headline text-headline-sm text-on-surface-card">
          Sentiment Analyzer
        </h2>
        <p className="font-body text-body-sm text-pretty text-on-surface-variant">
          Enter English text such as a tweet, comment, or review to analyze its
          sentiment.
        </p>
      </header>

      {/* Sample Text Buttons */}
      <div className="flex flex-wrap items-center gap-sm">
        <span className="mr-xs font-body text-body-sm text-on-surface-variant">
          Try an example:
        </span>
        <button
          type="button"
          onClick={() => onTextChange(SAMPLE_TEXTS.positive)}
          disabled={loading}
          className="inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-xs rounded-sm border border-border bg-surface px-md py-sm text-on-surface transition-colors duration-200 ease-state-change hover:border-border-strong hover:bg-surface-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 focus-visible:ring-offset-surface-card disabled:cursor-not-allowed disabled:opacity-60"
        >
          <ThumbsUp size={16} className="text-positive" aria-hidden="true" />
          <span className="font-label text-label-md">Positive Example</span>
        </button>
        <button
          type="button"
          onClick={() => onTextChange(SAMPLE_TEXTS.negative)}
          disabled={loading}
          className="inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-xs rounded-sm border border-border bg-surface px-md py-sm text-on-surface transition-colors duration-200 ease-state-change hover:border-border-strong hover:bg-negative-bg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 focus-visible:ring-offset-surface-card disabled:cursor-not-allowed disabled:opacity-60"
        >
          <ThumbsDown size={16} className="text-negative" aria-hidden="true" />
          <span className="font-label text-label-md">Negative Example</span>
        </button>
      </div>

      {/* Textarea Input */}
      <div className="flex flex-1 flex-col gap-sm">
        <label htmlFor="sentiment-input" className="sr-only">
          Text for sentiment analysis
        </label>
        <textarea
          id="sentiment-input"
          value={text}
          onChange={(event) =>
            onTextChange(event.target.value.slice(0, MAX_LENGTH))
          }
          onKeyDown={handleKeyDown}
          rows={5}
          maxLength={MAX_LENGTH}
          disabled={loading}
          placeholder="Enter a tweet, comment, or review to analyze..."
          className="min-h-[144px] w-full flex-1 resize-y rounded-md border border-border bg-surface-card px-md py-md font-body text-body-md text-on-surface outline-none transition-colors duration-200 ease-state-change placeholder:text-warm-gray focus:border-primary focus:ring-2 focus:ring-primary/20 disabled:cursor-not-allowed disabled:opacity-70"
        />
      </div>

      {/* Character Counter & Primary Action */}
      <footer className="flex flex-col gap-md pt-xs sm:flex-row sm:items-center sm:justify-between">
        <span className="font-body text-body-sm tabular-nums text-on-surface-variant">
          {text.length} / {MAX_LENGTH} characters
        </span>
        <button
          type="button"
          onClick={onAnalyze}
          disabled={loading || isEmpty}
          className="inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-sm rounded-md border border-primary bg-primary px-lg py-sm text-on-primary transition-colors duration-200 ease-state-change hover:border-primary-hover hover:bg-primary-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 focus-visible:ring-offset-surface-card disabled:cursor-not-allowed disabled:border-border disabled:bg-border disabled:text-on-surface-variant"
        >
          {loading ? (
            <Loader2 size={18} className="animate-spin" aria-hidden="true" />
          ) : (
            <Send size={18} aria-hidden="true" />
          )}
          <span className="font-label text-label-lg">
            {loading ? "Analyzing..." : "Analyze Sentiment"}
          </span>
        </button>
      </footer>

      {error && (
        <p
          role="alert"
          className="flex items-start gap-xs rounded-sm border border-negative/30 bg-negative-bg px-md py-sm font-body text-body-sm text-negative-text"
        >
          <AlertCircle size={16} className="mt-0.5 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </p>
      )}
    </article>
  );
}
