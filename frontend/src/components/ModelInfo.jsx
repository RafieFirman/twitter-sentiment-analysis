import { BookOpen, Boxes, Cpu, Scale } from "lucide-react";

const METRICS = [
  { label: "Accuracy", value: "92,87%" },
  { label: "Precision Negative", value: "47,93%" },
  { label: "Recall Negative", value: "64,23%" },
  { label: "F1 Negative", value: "54,90%" },
  { label: "F1 Macro", value: "75,51%" },
];

function InfoItem({ icon: Icon, label, children }) {
  return (
    <div className="flex items-start gap-3 rounded-xl border border-slate-100 bg-slate-50 p-3">
      <div className="mt-0.5 text-slate-500">
        <Icon size={17} />
      </div>
      <div>
        <p className="text-xs font-medium uppercase tracking-wide text-slate-400">
          {label}
        </p>
        <div className="mt-1 text-sm text-slate-700">{children}</div>
      </div>
    </div>
  );
}

export default function ModelInfo({ health }) {
  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="mb-4 flex items-start gap-3">
        <div className="rounded-xl bg-violet-50 p-2 text-violet-600">
          <Cpu size={20} />
        </div>
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Model Information
          </h2>
          <p className="text-sm text-slate-500">
            Informasi model yang dipakai oleh aplikasi.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <InfoItem icon={Cpu} label="Algoritma">
          Logistic Regression
        </InfoItem>
        <InfoItem icon={Boxes} label="Representasi Fitur">
          Bag of Words (CountVectorizer)
        </InfoItem>
        <InfoItem icon={BookOpen} label="Pemetaan Label">
          <span className="block">0 = Positive</span>
          <span className="block">1 = Negative</span>
        </InfoItem>
        <InfoItem icon={Scale} label="Versi Model">
          {health?.model?.version ?? "logistic_regression_bow_pipeline"}
        </InfoItem>
      </div>

      <div className="mt-4 rounded-xl border border-slate-100 bg-slate-50 p-4">
        <p className="text-xs font-medium uppercase tracking-wide text-slate-400">
          Ringkasan preprocessing
        </p>
        <p className="mt-1 text-sm leading-6 text-slate-600">
          Lowercase, hapus URL, mention, simbol hashtag, karakter non-alfabet,
          dan emoji; normalisasi kontraksi serta slang; tokenisasi NLTK;
          hapus stopword bahasa Inggris dengan mempertahankan negasi; lalu
          stemming Porter.
        </p>
      </div>

      <div className="mt-4">
        <p className="mb-2 text-xs font-medium uppercase tracking-wide text-slate-400">
          Metrik evaluasi (validation set)
        </p>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
          {METRICS.map((metric) => (
            <div
              key={metric.label}
              className="rounded-xl border border-slate-100 bg-white px-3 py-2 text-center"
            >
              <p className="text-lg font-bold text-slate-800">
                {metric.value}
              </p>
              <p className="text-[11px] text-slate-400">{metric.label}</p>
            </div>
          ))}
        </div>
        <p className="mt-2 text-xs text-slate-400">
          Sumber: reports/evaluation/model_ranking.csv. Model dipilih
          berdasarkan F1 Negative dan F1 Macro, bukan accuracy saja.
        </p>
      </div>
    </section>
  );
}
