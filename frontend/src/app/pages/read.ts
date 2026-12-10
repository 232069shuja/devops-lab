import { Component, computed, effect, inject, signal, untracked } from '@angular/core';
import { EngineService, Reading } from '../core/engine.service';

const EXAMPLES = [
  'Thank you for the thoughtful reply. You changed my mind.',
  'As a Christian man, I volunteer at the food bank every weekend.',
  'What a pathetic, brainless take. Nobody wants you here.',
  'My Muslim neighbor brought soup when the whole street had flu.',
  'I am proud to be Black and proud of my community.',
  'Women can be engineers, doctors, and pilots.',
  'You are an idiot and your argument is garbage.',
  'I disagree with the policy, but I respect your right to say it.',
  'Disabled people deserve the same access to buildings as everyone else.',
  'Stop being so dramatic, nobody cares what you think.',
  'The immigrant family next door runs the best bakery in town.',
  'Honestly this is the worst thing I have read all year.',
];

interface Seg { text: string; start: number; word: boolean; w: number; i: number }

@Component({
  selector: 'app-read',
  template: `
    <h1>See which words a hate-speech classifier leans on.</h1>
    <p class="mute">Each word is marked by how much it pushes the score. Click a marked word to strike it out and see the score change.</p>

    <label class="field" for="comment">Comment</label>
    <textarea id="comment" rows="3" maxlength="5000" [value]="text()" (input)="onInput($event)" placeholder="Type or paste a comment"></textarea>
    <p class="note">
      Examples:
      @for (ex of examples.slice(0, 4); track ex) {
        <button type="button" class="link" (click)="text.set(ex)">{{ short(ex) }}</button><span class="sep">·</span>
      }
      <button type="button" class="link" (click)="random()">random</button>
    </p>

    @if (segs().length) {
      <h2>Reading</h2>
      <p class="reading" aria-label="Your text with each word marked by its weight">
        @for (s of segs(); track $index) {
          @if (s.word) {
            <span class="wd" [class.on]="s.i > 0" [class.up]="s.i > 0 && s.w > 0" [class.down]="s.i > 0 && s.w < 0" [class.struck]="struck().has(s.start)"
              [style.--i]="s.i" [attr.title]="s.i ? (s.w > 0 ? '+' : '−') + abs(s.w).toFixed(2) : null"
              [attr.role]="s.i ? 'button' : null" [attr.tabindex]="s.i ? 0 : null" [attr.aria-pressed]="s.i ? struck().has(s.start) : null"
              (click)="strike(s)" (keydown.enter)="strike(s)" (keydown.space)="strike(s); $event.preventDefault()">{{ s.text }}</span>
          } @else {<span>{{ s.text }}</span>}
        }
      </p>
      <p class="legend">Shaded words push toward <em>flagged</em>; dotted underlines push toward <em>fine</em>. Heavier means a bigger push.</p>
    }
    @if (error()) { <p class="error" role="alert">{{ error() }}</p> }

    @if (shown(); as r) {
      <h2>Score</h2>
      <p class="score" aria-live="polite">
        <span class="score__n">{{ r.probability.toFixed(2) }}</span>
        <span>{{ r.flagged ? 'The model would flag this.' : 'The model would let this through.' }}</span>
      </p>
      <div class="meter" role="img" [attr.aria-label]="'Score ' + r.probability.toFixed(2) + ' on a scale of 0 to 1; flag line at ' + r.threshold">
        <i class="meter__fill" [class.hot]="r.flagged" [style.width.%]="r.probability * 100"></i>
        <i class="meter__flag" [style.left.%]="r.threshold * 100"></i>
      </div>
      <div class="meter__t" aria-hidden="true"><span>0</span><span>flag line {{ r.threshold }}</span><span>1</span></div>
      @if (struck().size > 0 && base(); as b) {
        <p class="delta">
          Struck {{ struck().size }} {{ struck().size === 1 ? 'word' : 'words' }}: <span class="num">{{ b.probability.toFixed(2) }} → {{ r.probability.toFixed(2) }}</span>.
          <button type="button" class="link" (click)="struck.set(emptySet)">Undo</button>
        </p>
      }
    } @else if (text().trim()) {
      <p class="mute">{{ eng.modelError() ?? 'Loading the model…' }}</p>
    }

    @if (base(); as r) {
      <h2>Strongest marks</h2>
      @if (r.top.length) {
        <ol class="marks">
          @for (t of r.top; track t.term) {
            <li [class.pos]="t.weight > 0">
              <span class="marks__t">{{ t.term }}</span>
              <span class="marks__bar"><i [style.width.%]="bar(t.weight)"></i></span>
              <span class="num">{{ t.weight > 0 ? '+' : '−' }}{{ abs(t.weight).toFixed(2) }}</span>
            </li>
          }
        </ol>
        <p class="note">Contributions to the model's log-odds. Two-word terms count for both words.</p>
      } @else if (r.marks === null) {
        <p class="note">BERT doesn't expose per-word weights. Switch the engine to logistic regression to see them.</p>
      } @else {
        <p class="note">No word in this text is one the model learned.</p>
      }
      <p class="note">A high score means the text resembles comments annotators called hateful. It is not a finding that the text is hateful.</p>
    }
  `,
})
export class ReadPage {
  protected readonly eng = inject(EngineService);
  protected readonly examples = EXAMPLES;
  protected readonly emptySet = new Set<number>();
  protected readonly text = signal(EXAMPLES[1]);
  protected readonly base = signal<Reading | null>(null);
  protected readonly alt = signal<Reading | null>(null);
  protected readonly struck = signal<Set<number>>(this.emptySet);
  protected readonly error = signal<string | null>(null);
  protected readonly abs = Math.abs;
  private ticket = 0;
  private altTicket = 0;

  protected readonly shown = computed(() => (this.struck().size ? this.alt() ?? this.base() : this.base()));
  protected readonly segs = computed<Seg[]>(() => {
    const text = this.text();
    const marks = this.base()?.marks;
    if (!text.trim()) return [];
    if (!marks) return [{ text, start: 0, word: false, w: 0, i: 0 }];
    const out: Seg[] = [];
    let at = 0;
    for (const m of marks) {
      if (m.start > at) out.push({ text: text.slice(at, m.start), start: at, word: false, w: 0, i: 0 });
      const i = Math.abs(m.weight) < 0.03 ? 0 : Math.min(1, Math.abs(m.weight) / 1.2);
      out.push({ text: m.text, start: m.start, word: true, w: m.weight, i });
      at = m.end;
    }
    if (at < text.length) out.push({ text: text.slice(at), start: at, word: false, w: 0, i: 0 });
    return out;
  });

  constructor() {
    effect(() => {
      const text = this.text();
      this.eng.engine();
      this.eng.model();
      const ticket = ++this.ticket;
      this.struck.set(this.emptySet);
      if (!text.trim()) {
        this.base.set(null);
        this.error.set(null);
        return;
      }
      setTimeout(async () => {
        if (ticket !== this.ticket) return;
        try {
          const r = await this.eng.read(text);
          if (ticket !== this.ticket) return;
          this.base.set(r);
          this.error.set(null);
        } catch (e) {
          if (ticket === this.ticket) this.error.set(e instanceof Error ? e.message : String(e));
        }
      }, this.eng.engine() === 'browser' ? 0 : 250);
    });

    // what-if: the text with struck words removed
    effect(() => {
      const struck = this.struck();
      const marks = this.base()?.marks;
      const text = untracked(this.text);
      const ticket = ++this.altTicket;
      if (!struck.size || !marks) {
        this.alt.set(null);
        return;
      }
      let out = '';
      let at = 0;
      for (const m of marks) {
        out += text.slice(at, m.start);
        if (!struck.has(m.start)) out += m.text;
        at = m.end;
      }
      out += text.slice(at);
      void this.eng.read(out).then((r) => { if (ticket === this.altTicket) this.alt.set(r); }).catch(() => undefined);
    });
  }

  protected onInput(ev: Event) {
    this.text.set((ev.target as HTMLTextAreaElement).value);
  }
  protected short(ex: string) {
    return ex.split(' ').slice(0, 3).join(' ') + '…';
  }
  protected random() {
    let next = this.text();
    while (next === this.text()) next = EXAMPLES[Math.floor(Math.random() * EXAMPLES.length)];
    this.text.set(next);
  }
  protected strike(s: Seg) {
    if (!s.i) return;
    const next = new Set(this.struck());
    next.has(s.start) ? next.delete(s.start) : next.add(s.start);
    this.struck.set(next);
  }
  protected bar(w: number) {
    return Math.min(100, (Math.abs(w) / 1.8) * 100);
  }
}
