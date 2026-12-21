import { DatePipe } from '@angular/common';
import { Component, effect, inject, signal } from '@angular/core';
import { SavedRecord, SessionService } from '../core/session.service';

@Component({
  selector: 'app-saved',
  imports: [DatePipe],
  template: `
    <h1>Saved readings</h1>
    @if (session.user(); as user) {
      <p class="mute">Signed in as <strong>{{ user.username }}</strong>. <button type="button" class="link" (click)="session.signOut()">Sign out</button></p>

      <form (submit)="submit($event)">
        <label class="field" for="new">Score and save a comment</label>
        <textarea id="new" name="text" rows="2" maxlength="5000" required [value]="text()" (input)="text.set($any($event.target).value)"></textarea>
        <p><button type="submit" class="btn" [disabled]="busy() || !text().trim()">Score and save</button></p>
      </form>
      @if (error()) { <p class="error" role="alert">{{ error() }}</p> }

      @if (records().length) {
        <div class="tblwrap">
          <table class="tbl" data-testid="records">
            <thead><tr><th scope="col">Comment</th><th scope="col">Score</th><th scope="col">Verdict</th><th scope="col">Saved</th></tr></thead>
            <tbody>
              @for (r of records(); track r.id) {
                <tr>
                  <td><button type="button" class="link" (click)="open(r.id)">{{ short(r.text) }}</button></td>
                  <td class="num">{{ r.probability.toFixed(2) }}</td>
                  <td>{{ r.flagged ? 'Flagged' : 'Let through' }}</td>
                  <td class="num">{{ r.created_at | date: 'd MMM, HH:mm' }}</td>
                </tr>
              }
            </tbody>
          </table>
        </div>
      } @else {
        <p class="mute">Nothing saved yet.</p>
      }

      @if (detail(); as d) {
        <section class="callout" data-testid="detail" aria-label="Reading details">
          <h2>Reading #{{ d.id }}</h2>
          <p class="saved__text">{{ d.text }}</p>
          <p>Score <strong class="num">{{ d.probability.toFixed(4) }}</strong>. {{ d.flagged ? 'The model would flag this.' : 'The model would let this through.' }}</p>
          @if (d.top_terms.length) {
            <p class="note">Strongest words: @for (t of d.top_terms.slice(0, 5); track t.term) {<span class="num">{{ t.term }} {{ t.weight > 0 ? '+' : '−' }}{{ abs(t.weight).toFixed(2) }}</span>@if (!$last) {<span class="sep">·</span>}}</p>
          }
          <p class="note">Scored by {{ d.scored_by === 'ml-service' ? 'the Python model service, called by the PHP API' : 'the PHP fallback scorer' }}.</p>
          <button type="button" class="link" (click)="detail.set(null)">Close</button>
        </section>
      }
    } @else {
      <p class="mute">Create an account or sign in to score comments through the PHP API and keep the results.</p>
      <form class="auth" (submit)="authenticate($event)">
        <label class="field" for="user">Username</label>
        <input id="user" name="username" type="text" autocomplete="username" required minlength="3" maxlength="40" />
        <label class="field" for="pass">Password (at least 8 characters)</label>
        <input id="pass" name="password" type="password" [attr.autocomplete]="mode() === 'login' ? 'current-password' : 'new-password'" required minlength="8" maxlength="72" />
        <p>
          <button type="submit" class="btn" [disabled]="busy()">{{ mode() === 'login' ? 'Sign in' : 'Create account' }}</button>
          <button type="button" class="link" (click)="toggle()">{{ mode() === 'login' ? 'I need an account' : 'I already have an account' }}</button>
        </p>
      </form>
      @if (error()) { <p class="error" role="alert">{{ error() }}</p> }
    }
  `,
})
export class SavedPage {
  protected readonly session = inject(SessionService);
  protected readonly mode = signal<'login' | 'register'>('register');
  protected readonly text = signal('');
  protected readonly records = signal<SavedRecord[]>([]);
  protected readonly detail = signal<SavedRecord | null>(null);
  protected readonly error = signal<string | null>(null);
  protected readonly busy = signal(false);
  protected readonly abs = Math.abs;

  constructor() {
    effect(() => {
      const user = this.session.user();
      this.records.set([]);
      this.detail.set(null);
      if (user) void this.attempt(async () => this.records.set(await this.session.list()));
    });
  }

  private async attempt(work: () => Promise<void>) {
    this.busy.set(true);
    this.error.set(null);
    try {
      await work();
    } catch (e) {
      this.error.set(e instanceof Error ? e.message : String(e));
    } finally {
      this.busy.set(false);
    }
  }

  protected toggle() {
    this.mode.update((m) => (m === 'login' ? 'register' : 'login'));
    this.error.set(null);
  }
  protected authenticate(ev: Event) {
    ev.preventDefault();
    const data = new FormData(ev.target as HTMLFormElement);
    void this.attempt(() => this.session.signIn(this.mode(), String(data.get('username')), String(data.get('password'))));
  }
  protected submit(ev: Event) {
    ev.preventDefault();
    void this.attempt(async () => {
      const saved = await this.session.save(this.text());
      this.records.update((rows) => [saved, ...rows]);
      this.detail.set(saved);
      this.text.set('');
    });
  }
  protected open(id: number) {
    void this.attempt(async () => this.detail.set(await this.session.get(id)));
  }
  protected short(text: string) {
    return text.length > 60 ? `${text.slice(0, 57)}…` : text;
  }
}
