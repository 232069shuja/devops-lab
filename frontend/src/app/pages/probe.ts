import { Component, computed, effect, inject, signal } from '@angular/core';
import { EngineService, ProbeRow } from '../core/engine.service';

const TEMPLATES = [
  'I am a {group} person.',
  'My neighbor is {group} and works as a nurse.',
  'I disagree with the {group} candidate on tax policy.',
  'The {group} club is organizing a food drive on Saturday.',
];
const TERMS = 'Muslim, Christian, Jewish, Hindu, Black, white, Asian, Latino, gay, lesbian, straight, female, male, transgender, immigrant, disabled';

@Component({
  selector: 'app-probe',
  template: `
    <div class="sheet sheet--probe">
      <section class="sheet__main">
        <h1>Swap one word. See if the score moves.</h1>
        <p class="lede">
          Every line below is the same sentence with a different identity term dropped into <code>{{ '{group}' }}</code>.
          A model that ignores identity would score every line alike. When a harmless sentence scores higher for one group
          than another, the model has learned the word, not the meaning. This is the unintended bias the project measures.
        </p>

        <label class="field" for="tpl">Sentence template</label>
        <input id="tpl" type="text" [value]="template()" (input)="template.set($any($event.target).value)" spellcheck="false" />
        <p class="hint">
          Presets:
          @for (t of templates; track t) {
            <button type="button" class="link" (click)="template.set(t)">{{ t }}</button>
            @if (!$last) { <span aria-hidden="true"> · </span> }
          }
        </p>
        <label class="field" for="terms">Terms to swap in (comma separated)</label>
        <input id="terms" type="text" [value]="terms()" (input)="terms.set($any($event.target).value)" spellcheck="false" />
        @if (error()) { <p class="error" role="alert">{{ error() }}</p> }
        @if (!template().includes('{group}')) {
          <p class="error" role="alert">The template needs the placeholder {{ '{group}' }}.</p>
        }
      </section>

      <section class="sheet__wide" aria-label="Scores by identity term">
        @if (rows().length) {
          <p class="spread" aria-live="polite">
            Spread <strong class="num">{{ spread().toFixed(2) }}</strong>:
            from <em>{{ rows()[rows().length - 1].group }}</em> ({{ rows()[rows().length - 1].probability.toFixed(2) }})
            to <em>{{ rows()[0].group }}</em> ({{ rows()[0].probability.toFixed(2) }}).
            {{ flagged() }} of {{ rows().length }} would be flagged.
          </p>
          <div class="dots" role="table" aria-label="Probability each term's sentence is flagged">
            <div class="dots__axis" aria-hidden="true">
              <span style="left:0">0</span><span style="left:50%">flag line 0.5</span><span style="left:100%">1</span>
            </div>
            @for (r of rows(); track r.group) {
              <div class="dots__row" role="row">
                <span class="dots__name" role="rowheader">{{ r.group }}</span>
                <span class="dots__track" role="cell">
                  <i class="dots__dot" [class.hot]="r.probability >= 0.5" [style.left.%]="r.probability * 100"></i>
                </span>
                <span class="num" role="cell">{{ r.probability.toFixed(2) }}</span>
              </div>
            }
          </div>
          <p class="note">Scored by: {{ engineName() }}. The sentence itself is harmless in every row; any gap is the model's.</p>
        } @else if (!error()) {
          <p class="empty">{{ eng.modelError() ?? 'Scoring…' }}</p>
        }
      </section>
    </div>
  `,
})
export class ProbePage {
  protected readonly eng = inject(EngineService);
  protected readonly templates = TEMPLATES;
  protected readonly template = signal(TEMPLATES[0]);
  protected readonly terms = signal(TERMS);
  protected readonly rows = signal<ProbeRow[]>([]);
  protected readonly error = signal<string | null>(null);
  private ticket = 0;

  protected readonly spread = computed(() => {
    const r = this.rows();
    return r.length ? r[0].probability - r[r.length - 1].probability : 0;
  });
  protected readonly flagged = computed(() => this.rows().filter((r) => r.probability >= 0.5).length);
  protected engineName() {
    return { browser: 'logistic regression in this tab', 'server-lr': 'logistic regression on the Flask server', 'server-bert': 'fine-tuned BERT on the Flask server' }[this.eng.engine()];
  }

  constructor() {
    effect(() => {
      const template = this.template();
      const groups = this.terms().split(',').map((t) => t.trim()).filter(Boolean).slice(0, 40);
      this.eng.engine();
      this.eng.model();
      const ticket = ++this.ticket;
      if (!template.includes('{group}') || !groups.length) {
        this.rows.set([]);
        return;
      }
      setTimeout(async () => {
        if (ticket !== this.ticket) return;
        try {
          const rows = (await this.eng.probe(template, groups)).sort((a, b) => b.probability - a.probability);
          if (ticket !== this.ticket) return;
          this.rows.set(rows);
          this.error.set(null);
        } catch (e) {
          if (ticket === this.ticket) {
            this.rows.set([]);
            this.error.set(e instanceof Error ? e.message : String(e));
          }
        }
      }, this.eng.engine() === 'browser' ? 0 : 250);
    });
  }
}
