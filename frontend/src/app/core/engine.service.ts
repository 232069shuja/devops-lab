import { Injectable, computed, signal } from '@angular/core';
import { LrModel, LrSpec, Mark, TermWeight } from './lr-model';

/** browser = logistic regression running in this tab; server-* = the Flask API. */
export type EngineId = 'browser' | 'server-lr' | 'server-bert';

export interface Reading {
  engine: EngineId;
  probability: number;
  flagged: boolean;
  threshold: number;
  marks: Mark[] | null; // per-word weights (not available for BERT)
  top: TermWeight[];
}
export interface ProbeRow {
  group: string;
  probability: number;
}
export type ServerState =
  | { kind: 'unchecked' }
  | { kind: 'checking' }
  | { kind: 'down'; message: string }
  | { kind: 'up'; bert: boolean; bertStatus: string };

export const ENGINE_LABEL: Record<EngineId, string> = {
  browser: 'logistic regression, in this browser',
  'server-lr': 'logistic regression, via Flask',
  'server-bert': 'fine-tuned BERT, via Flask',
};

const store = {
  get: (k: string) => {
    try {
      return localStorage.getItem(k);
    } catch {
      return null;
    }
  },
  set: (k: string, v: string) => {
    try {
      localStorage.setItem(k, v);
    } catch {
      /* private mode: setting just won't persist */
    }
  },
};

@Injectable({ providedIn: 'root' })
export class EngineService {
  readonly model = signal<LrModel | null>(null);
  readonly modelError = signal<string | null>(null);
  readonly engine = signal<EngineId>('browser');
  readonly apiBase = signal(store.get('mn.api') ?? 'http://127.0.0.1:5000');
  readonly server = signal<ServerState>({ kind: 'unchecked' });
  readonly spec = computed<LrSpec | null>(() => this.model()?.spec ?? null);

  constructor() {
    const saved = store.get('mn.engine') as EngineId | null;
    if (saved && saved in ENGINE_LABEL) this.engine.set(saved);
    void this.loadModel();
    if (this.engine() !== 'browser') void this.checkServer();
  }

  private async loadModel() {
    try {
      const res = await fetch(new URL('model/lr_model.json', document.baseURI));
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      this.model.set(new LrModel((await res.json()) as LrSpec));
    } catch (e) {
      this.modelError.set(`Could not load the model file (${e instanceof Error ? e.message : e}).`);
    }
  }

  setEngine(id: EngineId) {
    this.engine.set(id);
    store.set('mn.engine', id);
    if (id !== 'browser') void this.checkServer();
  }

  setApiBase(url: string) {
    const clean = url.trim().replace(/\/+$/, '');
    this.apiBase.set(clean);
    store.set('mn.api', clean);
  }

  async checkServer() {
    this.server.set({ kind: 'checking' });
    try {
      const res = await fetch(`${this.apiBase()}/health`, { signal: AbortSignal.timeout(3000) });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const j = await res.json();
      this.server.set({ kind: 'up', bert: !!j.engines?.bert, bertStatus: String(j.bert_status ?? '') });
    } catch (e) {
      this.server.set({ kind: 'down', message: e instanceof Error ? e.message : 'unreachable' });
    }
  }

  private async post<T>(path: string, body: unknown): Promise<T> {
    const res = await fetch(`${this.apiBase()}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(15000),
    });
    const j = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(j.error ?? `Server answered ${res.status}`);
    return j as T;
  }

  async read(text: string, engine: EngineId = this.engine()): Promise<Reading> {
    const local = this.model();
    if (engine === 'browser' || engine === 'server-lr') {
      if (!local) throw new Error(this.modelError() ?? 'Model is still loading.');
      const s = local.score(text);
      if (engine === 'server-lr') {
        const r = await this.post<{ probability: number; flagged: boolean; threshold: number }>('/predict', { text, engine: 'lr' });
        return { engine, probability: r.probability, flagged: r.flagged, threshold: r.threshold, marks: s.marks, top: s.top };
      }
      return { engine, probability: s.probability, flagged: s.flagged, threshold: s.threshold, marks: s.marks, top: s.top };
    }
    const r = await this.post<{ probability: number; flagged: boolean; threshold: number }>('/predict', { text, engine: 'bert' });
    return { engine, probability: r.probability, flagged: r.flagged, threshold: r.threshold, marks: null, top: [] };
  }

  async probe(template: string, groups: string[], engine: EngineId = this.engine()): Promise<ProbeRow[]> {
    if (engine === 'browser') {
      const m = this.model();
      if (!m) throw new Error(this.modelError() ?? 'Model is still loading.');
      return groups.map((group) => ({ group, probability: m.score(template.replaceAll('{group}', group)).probability }));
    }
    const r = await this.post<{ results: ProbeRow[] }>('/probe', {
      template,
      groups,
      engine: engine === 'server-bert' ? 'bert' : 'lr',
    });
    return r.results.map(({ group, probability }) => ({ group, probability }));
  }
}
