/**
 * Browser-side scorer for the exported TF-IDF + logistic regression model.
 * Mirrors scikit-learn (lowercase, English stop words, 1-2 grams, sublinear tf, l2 norm).
 * Plain TypeScript with no imports so Node can run it for the parity test
 * (frontend/test/parity.test.mjs checks it against sklearn's own probabilities).
 */

export interface LrSpec {
  threshold: number;
  intercept: number;
  stop_words: string[];
  terms: string[];
  idf: number[];
  coef: number[];
  trained_on: string;
  label: string;
  test_metrics: Record<string, number>;
}

export interface TermWeight {
  term: string;
  weight: number;
}

/** One word of the input, with how hard the model leans on it (logit units; + = toward flagged). */
export interface Mark {
  text: string;
  start: number;
  end: number;
  weight: number;
}

export interface Scored {
  probability: number;
  flagged: boolean;
  threshold: number;
  top: TermWeight[];
  marks: Mark[];
}

const WORD = /[\p{L}\p{N}_]{2,}/gu;

export class LrModel {
  readonly spec: LrSpec;
  private readonly index = new Map<string, number>();
  private readonly stop: Set<string>;

  constructor(spec: LrSpec) {
    this.spec = spec;
    spec.terms.forEach((t, i) => this.index.set(t, i));
    this.stop = new Set(spec.stop_words);
  }

  score(text: string): Scored {
    // Tokens with offsets in the original text; stop words stay in the text but carry no weight.
    const all: { word: string; start: number; end: number }[] = [];
    for (const m of text.matchAll(WORD)) {
      const start = m.index ?? 0;
      all.push({ word: m[0].toLowerCase(), start, end: start + m[0].length });
    }
    const kept = all.filter((t) => !this.stop.has(t.word));

    // Terms: unigrams, then bigrams of consecutive kept tokens (as sklearn builds them).
    const occurrences = new Map<string, number[]>(); // term -> indices into `kept` it covers (first token)
    const add = (term: string, at: number) => {
      const list = occurrences.get(term);
      if (list) list.push(at);
      else occurrences.set(term, [at]);
    };
    kept.forEach((t, i) => add(t.word, i));
    for (let i = 0; i + 1 < kept.length; i++) add(`${kept[i].word} ${kept[i + 1].word}`, i);

    // tf-idf for terms the model knows, l2-normalised over those terms.
    const x = new Map<string, number>();
    let sumSq = 0;
    for (const [term, at] of occurrences) {
      const i = this.index.get(term);
      if (i === undefined) continue;
      const v = (1 + Math.log(at.length)) * this.spec.idf[i];
      x.set(term, v);
      sumSq += v * v;
    }
    const norm = Math.sqrt(sumSq);
    const contrib = new Map<string, number>();
    let logit = this.spec.intercept;
    if (norm > 0) {
      for (const [term, v] of x) {
        const c = (this.spec.coef[this.index.get(term)!] * v) / norm;
        contrib.set(term, c);
        logit += c;
      }
    }

    // Spread each term's contribution over the words it covers (bigrams: half to each word).
    const perKept = new Array<number>(kept.length).fill(0);
    for (const [term, c] of contrib) {
      const at = occurrences.get(term)!;
      const share = c / at.length;
      const isBigram = term.includes(' ');
      for (const i of at) {
        if (isBigram) {
          perKept[i] += share / 2;
          perKept[i + 1] += share / 2;
        } else perKept[i] += share;
      }
    }
    const weightByStart = new Map<number, number>();
    kept.forEach((t, i) => weightByStart.set(t.start, perKept[i]));
    const marks: Mark[] = all.map((t) => ({
      text: text.slice(t.start, t.end),
      start: t.start,
      end: t.end,
      weight: weightByStart.get(t.start) ?? 0,
    }));

    const probability = logit < -700 ? 0 : 1 / (1 + Math.exp(-logit));
    const top = [...contrib]
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
      .slice(0, 8)
      .map(([term, weight]) => ({ term, weight }));
    return { probability, flagged: probability >= this.spec.threshold, threshold: this.spec.threshold, top, marks };
  }
}
