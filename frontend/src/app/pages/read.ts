import { Component, DestroyRef, computed, effect, inject, signal, untracked } from '@angular/core';
import { EngineService, Reading } from '../core/engine.service';
import { Tween } from '../core/motion';
import { Wavy } from '../core/wavy';

const EXAMPLES = [
  'Thank you for the thoughtful reply. You changed my mind.',
  'As a gay man, I volunteer at the food bank every weekend.',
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

interface Seg {
  text: string;
  start: number;
  word: boolean;
  w: number; // signed weight
  i: number; // 0..1 intensity (0 = unmarked)
  n: number; // word index, for staggered animation
}

@Component({
  selector: 'app-read',
  imports: [Wavy],
  template: `
    <section class="read">
      <h1><app-wavy text="Type something. Watch the model sweat." /></h1>
      <p class="lede">
        Every word gets inked by how hard the model leans on it. <strong>Click a word to strike it out</strong> and watch
        the score fall. That is the model's own logic, laid bare.
      </p>

      <div class="read__grid">
        <div class="read__left">
          <label class="field" for="comment">Your comment</label>
          <textarea id="comment" rows="3" maxlength="5000" [value]="text()" (input)="onInput($event)"
            placeholder="Type or paste a comment…"></textarea>
          <div class="chips">
            <button type="button" class="btn alt dice" (click)="shuffle()" [class.rolling]="rolling()">
              <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true"><rect x="2.5" y="2.5" width="19" height="19" rx="3" fill="#fff" stroke="#121212" stroke-width="2.5"/><g fill="#121212"><circle cx="8" cy="8" r="1.7"/><circle cx="16" cy="8" r="1.7"/><circle cx="12" cy="12" r="1.7"/><circle cx="8" cy="16" r="1.7"/><circle cx="16" cy="16" r="1.7"/></g></svg>
              Surprise me
            </button>
            @for (ex of examples.slice(0, 5); track ex) {
              <button type="button" class="chip" (click)="text.set(ex)">{{ short(ex) }}</button>
            }
          </div>

          <div class="label">The model's reading</div>
          <div class="stage card">
            @if (segs().length) {
              <p class="reading" aria-label="Your text, with each word marked by its weight">
                @for (s of segs(); track $index) {
                  @if (s.word) {
                    <span class="wd" [class.up]="s.i > 0 && s.w > 0" [class.down]="s.i > 0 && s.w < 0" [class.struck]="isStruck(s)"
                      [class.lit]="lit(s.text)" [class.on]="s.i > 0"
                      [style.--i]="s.i" [style.--n]="s.n"
                      [attr.data-w]="s.i ? (s.w > 0 ? '+' : '−') + abs(s.w).toFixed(2) : null"
                      [attr.role]="s.i ? 'button' : null" [attr.tabindex]="s.i ? 0 : null"
                      [attr.aria-pressed]="s.i ? isStruck(s) : null"
                      (click)="strike(s)" (keydown.enter)="strike(s)" (keydown.space)="strike(s); $event.preventDefault()">{{ s.text }}</span>
                  } @else {<span>{{ s.text }}</span>}
                }
              </p>
            } @else {
              <p class="empty">Nothing to read yet. Type something above, or hit the dice.</p>
            }
          </div>
          <p class="legend">
            <span class="wd up on" style="--i:.7">Inked</span> = pushes toward <em>flagged</em>.
            <span class="wd down on" style="--i:.7">Wavy</span> = pushes toward <em>fine</em>. Fatter = bigger push.
            Words with no ink carry no weight (“the”, “and”, anything the model never saw).
          </p>
          @if (error()) { <p class="error" role="alert">{{ error() }}</p> }
        </div>

        <aside class="score card" [class]="'score card ' + heat()" [class.shake]="shaking()" aria-label="Verdict">
          @if (shown(); as r) {
            @if (r.flagged) { <div class="stamp hot">FLAGGED</div> } @else { <div class="stamp ok">CLEAR</div> }
            <svg class="dial" viewBox="0 0 240 150" role="img"
              [attr.aria-label]="'Score ' + r.probability.toFixed(2) + ' of 1; the flag line is at ' + r.threshold">
              <path d="M 20 125 A 100 100 0 0 1 220 125" pathLength="100" class="arc a" />
              <path d="M 20 125 A 100 100 0 0 1 220 125" pathLength="100" class="arc b" />
              <g class="ticks">@for (t of ticks; track t) { <line x1="120" y1="18" x2="120" y2="30" [attr.transform]="'rotate(' + (-90 + t * 180) + ' 120 125)'" /> }</g>
              <g [attr.transform]="'rotate(' + angle() + ' 120 125)'"><path d="M 116 125 L 120 28 L 124 125 Z" class="needle" /></g>
              <circle cx="120" cy="125" r="11" class="hub" />
            </svg>
            <p class="big num" aria-live="polite" [attr.aria-label]="'Score ' + r.probability.toFixed(2)">{{ display() }}</p>
            <p class="verdict">{{ r.flagged ? 'The model would flag this.' : 'The model would let this through.' }}</p>
            @if (struckCount() > 0 && base(); as b) {
              <p class="delta">
                Struck {{ struckCount() }} {{ struckCount() === 1 ? 'word' : 'words' }}:
                <strong class="num">{{ b.probability.toFixed(2) }} → {{ r.probability.toFixed(2) }}</strong>
                ({{ r.probability - b.probability >= 0 ? '+' : '−' }}{{ abs(r.probability - b.probability).toFixed(2) }})
                <button type="button" class="btn" (click)="struck.set(emptySet)">Undo</button>
              </p>
            }
          } @else {
            <p class="empty">{{ eng.modelError() ?? 'Loading the model…' }}</p>
          }
        </aside>
      </div>

      @if (base(); as r) {
        <div class="marks card" reveal>
          <div class="label">Strongest marks</div>
          @if (r.top.length) {
            <ol class="div">
              @for (t of r.top; track t.term; let k = $index) {
                <li [style.--k]="k" [class.pos]="t.weight > 0" (mouseenter)="hover.set(t.term)" (mouseleave)="hover.set(null)">
                  <span class="div__term">{{ t.term }}</span>
                  <span class="div__bar"><i [style.--w]="bar(t.weight)"></i></span>
                  <span class="num div__n">{{ t.weight > 0 ? '+' : '−' }}{{ abs(t.weight).toFixed(2) }}</span>
                </li>
              }
            </ol>
            <p class="note">Contributions to the model's log-odds. Hover a row to find the word in your text. Two-word terms count for both words.</p>
          } @else if (r.marks === null) {
            <p class="note">BERT doesn't expose per-word weights here. Switch the engine to logistic regression to see them.</p>
          } @else {
            <p class="note">No word in this text is one the model learned.</p>
          }
          <p class="note caveat">
            A high score means the text resembles comments annotators called hateful. It is not a finding that the text <em>is</em> hateful.
          </p>
        </div>
      }
    </section>
  `,
})
export class ReadPage {
  protected readonly eng = inject(EngineService);
  protected readonly examples = EXAMPLES;
  protected readonly ticks = [0.25, 0.5, 0.75];
  protected readonly emptySet = new Set<number>();
  protected readonly text = signal(EXAMPLES[1]);
  protected readonly base = signal<Reading | null>(null); // the full text
  protected readonly alt = signal<Reading | null>(null); // the text with struck words removed
  protected readonly struck = signal<Set<number>>(this.emptySet);
  protected readonly error = signal<string | null>(null);
  protected readonly hover = signal<string | null>(null);
  protected readonly rolling = signal(false);
  protected readonly shaking = signal(false);
  private readonly needle = new Tween(0);
  private readonly shown_ = new Tween(0);
  private ticket = 0;
  private altTicket = 0;
  private timers: number[] = [];

  protected readonly shown = computed(() => (this.struck().size ? this.alt() ?? this.base() : this.base()));
  protected readonly struckCount = computed(() => this.struck().size);
  protected readonly angle = computed(() => -90 + Math.max(-0.08, Math.min(1.08, this.needle.value())) * 180);
  protected readonly display = computed(() => Math.max(0, Math.min(1, this.shown_.value())).toFixed(2));
  protected readonly heat = computed(() => {
    const p = this.shown()?.probability ?? 0;
    return p >= 0.5 ? 'hot' : p >= 0.25 ? 'warm' : 'cool';
  });
  protected readonly abs = Math.abs;

  protected readonly segs = computed<Seg[]>(() => {
    const text = this.text();
    const marks = this.base()?.marks;
    if (!text.trim()) return [];
    if (!marks) return [{ text, start: 0, word: false, w: 0, i: 0, n: 0 }];
    const out: Seg[] = [];
    let at = 0;
    marks.forEach((m, n) => {
      if (m.start > at) out.push({ text: text.slice(at, m.start), start: at, word: false, w: 0, i: 0, n: 0 });
      const i = Math.abs(m.weight) < 0.03 ? 0 : Math.min(1, Math.abs(m.weight) / 1.2);
      out.push({ text: m.text, start: m.start, word: true, w: m.weight, i, n });
      at = m.end;
    });
    if (at < text.length) out.push({ text: text.slice(at), start: at, word: false, w: 0, i: 0, n: 0 });
    return out;
  });

  constructor() {
    inject(DestroyRef).onDestroy(() => {
      this.timers.forEach((t) => clearInterval(t));
      this.needle.stop();
      this.shown_.stop();
    });

    // score the full text whenever text, engine or model changes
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

    // what-if: score the text with struck words removed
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
      void this.eng.read(out).then((r) => {
        if (ticket === this.altTicket) this.alt.set(r);
      }).catch(() => undefined);
    });

    // spring the dial and the number toward the shown score; shake when it flips to flagged
    let wasFlagged = false;
    effect(() => {
      const r = this.shown();
      if (!r) return;
      this.needle.to(r.probability, 1100);
      this.shown_.to(r.probability, 900);
      if (r.flagged && !wasFlagged) {
        this.shaking.set(true);
        setTimeout(() => this.shaking.set(false), 520);
      }
      wasFlagged = r.flagged;
    });
  }

  protected onInput(ev: Event) {
    this.text.set((ev.target as HTMLTextAreaElement).value);
  }
  protected short(ex: string) {
    return ex.split(' ').slice(0, 3).join(' ') + '…';
  }
  protected isStruck(s: Seg) {
    return this.struck().has(s.start);
  }
  protected strike(s: Seg) {
    if (!s.i) return;
    const next = new Set(this.struck());
    next.has(s.start) ? next.delete(s.start) : next.add(s.start);
    this.struck.set(next);
  }
  protected lit(word: string) {
    const h = this.hover();
    return !!h && h.split(' ').includes(word.toLowerCase());
  }
  protected bar(w: number) {
    return Math.min(1, Math.abs(w) / 1.8);
  }

  /** Slot-machine the textarea through random examples, then settle on one. */
  protected shuffle() {
    if (this.rolling()) return;
    this.rolling.set(true);
    let n = 0;
    const id = window.setInterval(() => {
      this.text.set(EXAMPLES[Math.floor(Math.random() * EXAMPLES.length)]);
      if (++n >= 9) {
        clearInterval(id);
        this.rolling.set(false);
      }
    }, 75);
    this.timers.push(id);
  }
}
