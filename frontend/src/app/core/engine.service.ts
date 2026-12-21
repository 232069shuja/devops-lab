import { Injectable, computed, signal } from '@angular/core';
import { callApi } from './api';
import { LrModel, LrSpec, Mark, TermWeight } from './lr-model';

/** browser = logistic regression running in this tab; server-* = the PHP API, which calls the Python model service. */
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
  'server-lr': 'logistic regression, via the PHP API',
  'server-bert': 'fine-tuned BERT, via the PHP API',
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
  readonly apiBase = signal(store.get('mn.api') ?? new URL('api/php', document.baseURI).href);
  readonly server = signal<ServerState>({ kind: 'unchecked' });
  readonly spec = computed<LrSpec | null>(() => this.model()?.spec ?? null);

  constructor() {
    const saved = store.get('mn.engine') as EngineId | null;
    if (saved && saved in ENGINE_LABEL) this.engine.set(saved);
    void this.loadModel();
    void this.checkServer().then(() => {
      // First visit: use the PHP API when this site has one. A static host (GitHub Pages) stays on the browser engine.
      if (!saved && this.server().kind === 'up') this.engine.set('server-lr');
    });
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
      const j = await callApi<{ engines?: { bert?: boolean }; bert_status?: string }>(this.apiBase(), '/health', { timeoutMs: 5000 });
      this.server.set({ kind: 'up', bert: !!j.engines?.bert, bertStatus: String(j.bert_status ?? '') });
    } catch (e) {
      this.server.set({ kind: 'down', message: e instanceof Error ? e.message : 'unreachable' });
    }
  }

  private post<T>(path: string, body: unknown): Promise<T> {
    return callApi<T>(this.apiBase(), path, { body });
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
