import { AlertCircle, Loader2, MessageSquareText, Send } from "lucide-react";

const MAX_LENGTH = 500;

export default function TweetAnalyzer({
  text,
  onTextChange,
  onAnalyze,
  loading,
  error,
}) {
  const remaining = MAX_LENGTH - text.length;
  const isEmpty = text.trim().length === 0;
  const onlyWhitespace = text.length > 0 && isEmpty;

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-4 flex items-start gap-3">
        <div className="rounded-xl bg-sky-50 p-2 text-sky-600">
          <MessageSquareText size={20} />
        </div>
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Sentiment Analyzer
          </h2>
          <p className="text-sm text-slate-500">
            Masukkan tweet, lalu analisis sentimennya.
          </p>
        </div>
      </div>

      <label htmlFor="tweet-input" className="sr-only">
        Teks tweet
      </label>

      <textarea
        id="tweet-input"
        value={text}
        onChange={(event) => onTextChange(event.target.value.slice(0, MAX_LENGTH))}
        rows={6}
        maxLength={MAX_LENGTH}
        disabled={loading}
        placeholder="Contoh: I really love this product! #Amazing"
        className="w-full resize-y rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm text-slate-800 outline-none transition focus:border-sky-400 focus:bg-white focus:ring-4 focus:ring-sky-100 disabled:cursor-not-allowed disabled:opacity-70"
        aria-invalid={onlyWhitespace}
        aria-describedby={onlyWhitespace ? "tweet-input-hint" : undefined}
      />

      {onlyWhitespace ? (
        <p
          id="tweet-input-hint"
          className="mt-2 flex items-center gap-1.5 text-xs text-amber-600"
        >
          <AlertCircle size={13} />
          Teks tidak boleh kosong atau hanya spasi.
        </p>
      ) : null}

      <div className="mt-3 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <span
          className={`text-xs ${
            remaining <= 50 ? "text-amber-600" : "text-slate-400"
          }`}
        >
          {text.length}/{MAX_LENGTH} karakter
        </span>

        <button
          type="button"
          onClick={onAnalyze}
          disabled={loading || isEmpty}
          className="inline-flex items-center justify-center gap-2 rounded-xl bg-sky-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-sky-700 focus:outline-none focus:ring-4 focus:ring-sky-200 disabled:cursor-not-allowed disabled:bg-slate-300"
        >
          {loading ? (
            <Loader2 size={16} className="animate-spin" />
          ) : (
            <Send size={16} />
          )}
          {loading ? "Menganalisis..." : "Analyze Sentiment"}
        </button>
      </div>

      {error ? (
        <p
          role="alert"
          className="mt-4 flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700"
        >
          <AlertCircle size={16} className="mt-0.5 shrink-0" />
          <span>{error}</span>
        </p>
      ) : null}
    </section>
  );
}
