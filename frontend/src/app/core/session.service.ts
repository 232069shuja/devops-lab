import { Injectable, inject, signal } from '@angular/core';
import { ApiError, callApi } from './api';
import { EngineId, EngineService } from './engine.service';

export interface SavedRecord {
  id: number;
  text: string;
  engine: string;
  probability: number;
  flagged: boolean;
  scored_by: string;
  top_terms: { term: string; weight: number }[];
  created_at: string;
}
interface Session { username: string; token: string }

const KEY = 'mn.session';

/** The signed-in reader. The token lives in this tab only (sessionStorage). */
@Injectable({ providedIn: 'root' })
export class SessionService {
  private readonly eng = inject(EngineService);
  readonly user = signal<Session | null>(SessionService.restore());

  private static restore(): Session | null {
    try {
      return JSON.parse(sessionStorage.getItem(KEY) ?? 'null') as Session | null;
    } catch {
      return null;
    }
  }

  private set(session: Session | null) {
    this.user.set(session);
    try {
      if (session) sessionStorage.setItem(KEY, JSON.stringify(session));
      else sessionStorage.removeItem(KEY);
    } catch {
      /* private mode: the session just won't survive a reload */
    }
  }

  private async call<T>(path: string, body?: unknown): Promise<T> {
    try {
      return await callApi<T>(this.eng.apiBase(), path, { body, token: this.user()?.token });
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) this.set(null);
      throw e;
    }
  }

  async signIn(action: 'login' | 'register', username: string, password: string) {
    this.set(await callApi<Session>(this.eng.apiBase(), `/${action}`, { body: { username, password } }));
  }

  async signOut() {
    const done = this.call('/logout', {}).catch(() => undefined);
    this.set(null);
    await done;
  }

  list() {
    return this.call<{ records: SavedRecord[] }>('/records').then((r) => r.records);
  }
  get(id: number) {
    return this.call<SavedRecord>(`/records/${id}`);
  }
  save(text: string, engine: EngineId = this.eng.engine()) {
    return this.call<SavedRecord>('/records', { text, engine: engine === 'server-bert' ? 'bert' : 'lr' });
  }
}
