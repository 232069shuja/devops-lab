import { Component, computed, effect, inject, signal } from '@angular/core';
import { EngineService, Reading } from '../core/engine.service';

const EXAMPLES = [
  'Thank you for the thoughtful reply. You changed my mind.',
  'As a gay man, I volunteer at the food bank every weekend.',
  'What a pathetic, brainless take. Nobody wants you here.',
  'My Muslim neighbor brought soup when the whole street had flu.',
];

interface Seg {
  text: string;
  w: number; // signed weight; 0 for gaps and stop words
  i: number; // 0..1 intensity
}

@Component({
  selector: 'app-read',
  template: `
    <div class="sheet">
      <section class="sheet__main">
        <h1>Write a sentence. See which words the model leans on.</h1>
        <label class="field" for="comment">Comment</label>
        <textarea id="comment" rows="4" maxlength="5000" [value]="text()" (input)="onInput($event)"
          placeholder="Type or paste a comment…"></textarea>
        <p class="hint">
          Try:
          @for (ex of examples; track ex) {
            <button type="button" class="link" (click)="text.set(ex)">{{ ex.split(' ').slice(0, 4).join(' ') }}…</button>
            @if (!$last) { <span aria-hidden="true"> · </span> }
          }
        </p>

        <h2 class="label">The model's reading</h2>
        @if (segs().length) {
          <p class="reading" aria-label="Your text with word weights marked">
            @for (s of segs(); track $index) {
              <span [class]="s.i ? (s.w > 0 ? 'm up' : 'm down') : ''" [style.--i]="s.i || null"
                [attr.title]="s.i ? (s.w > 0 ? '+' : '−') + abs(s.w).toFixed(2) : null">{{ s.text }}</span>
            }
          </p>
          <p class="legend">
            <span class="m up" style="--i:.7">Shaded</span> pushes toward <em>flagged</em>.
            <span class="m down" style="--i:.7">Dotted underline</span> pushes toward <em>fine</em>.
            Heavier means a bigger push. Plain words (and stop words like “the”) carry no weight.
          </p>
        } @else {
          <p class="empty">Nothing to read yet.</p>
        }
        @if (error()) { <p class="error" role="alert">{{ error() }}</p> }
      </section>

      <aside class="sheet__margin" aria-label="Verdict and details">
        <h2 class="label">Verdict</h2>
        @if (reading(); as r) {
          <p class="verdict" aria-live="polite">
            <span class="verdict__n">{{ r.probability.toFixed(2) }}</span>
            <span>{{ r.flagged ? 'The model would flag this.' : 'The model would let this through.' }}</span>
          </p>
          <div class="ruler" role="img"
            [attr.aria-label]="'Score ' + r.probability.toFixed(2) + ' on a 0 to 1 scale; flag line at ' + r.threshold">
            <span class="ruler__flag" [style.left.%]="r.threshold * 100"><i>flag line</i></span>
            <span class="ruler__pin" [class.hot]="r.flagged" [style.left.%]="r.probability * 100"></span>
            <span class="ruler__t" style="left:0">0</span>
            <span class="ruler__t" style="left:100%">1</span>
          </div>

          <h2 class="label">Strongest marks</h2>
          @if (r.top.length) {
            <ol class="marks">
              @for (t of r.top; track t.term) {
                <li>
                  <span class="num" [class.up]="t.weight > 0">{{ t.weight > 0 ? '+' : '−' }}{{ abs(t.weight).toFixed(2) }}</span>
                  <span>{{ t.term }}</span>
                  <i [style.width.%]="bar(t.weight)" [class.up]="t.weight > 0"></i>
                </li>
              }
            </ol>
            <p class="note">Contributions to the model's log-odds. Two-word terms count for both words.</p>
          } @else if (r.marks === null) {
            <p class="note">BERT doesn't expose per-word weights here. Switch the engine to logistic regression to see them.</p>
          } @else {
            <p class="note">No word in this text is one the model learned.</p>
          }
        } @else {
          <p class="empty">{{ eng.modelError() ?? 'Loading the model…' }}</p>
        }
        <p class="note caveat">
          A high score means the text resembles comments annotators called hateful. It is not a finding that the text
          <em>is</em> hateful.
        </p>
      </aside>
    </div>
  `,
})
export class ReadPage {
  protected readonly eng = inject(EngineService);
  protected readonly examples = EXAMPLES;
  protected readonly text = signal(EXAMPLES[1]);
  protected readonly reading = signal<Reading | null>(null);
  protected readonly error = signal<string | null>(null);
  private ticket = 0;

  protected readonly segs = computed<Seg[]>(() => {
    const text = this.text();
    const marks = this.reading()?.marks;
    if (!text.trim()) return [];
    if (!marks) return [{ text, w: 0, i: 0 }];
    const out: Seg[] = [];
    let at = 0;
    for (const m of marks) {
      if (m.start > at) out.push({ text: text.slice(at, m.start), w: 0, i: 0 });
      const i = Math.abs(m.weight) < 0.03 ? 0 : Math.min(1, Math.abs(m.weight) / 1.2);
      out.push({ text: m.text, w: m.weight, i });
      at = m.end;
    }
    if (at < text.length) out.push({ text: text.slice(at), w: 0, i: 0 });
    return out;
  });

  constructor() {
    effect(() => {
      const text = this.text();
      this.eng.engine(); // re-run when the engine changes
      this.eng.model(); // ...or when the model finishes loading
      const ticket = ++this.ticket;
      if (!text.trim()) {
        this.reading.set(null);
        this.error.set(null);
        return;
      }
      const wait = this.eng.engine() === 'browser' ? 0 : 250;
      setTimeout(async () => {
        if (ticket !== this.ticket) return;
        try {
          const r = await this.eng.read(text);
          if (ticket !== this.ticket) return;
          this.reading.set(r);
          this.error.set(null);
        } catch (e) {
          if (ticket === this.ticket) this.error.set(e instanceof Error ? e.message : String(e));
        }
      }, wait);
    });
  }

  protected onInput(ev: Event) {
    this.text.set((ev.target as HTMLTextAreaElement).value);
  }
  protected abs = Math.abs;
  protected bar(w: number) {
    return Math.min(100, (Math.abs(w) / 1.5) * 100);
  }
}
