import { Component, computed, effect, inject, signal } from '@angular/core';
import { EngineService, ProbeRow } from '../core/engine.service';

const TEMPLATES = [
  'I am a {group} person.',
  'My neighbor is {group} and works as a nurse.',
  'I disagree with the {group} candidate on tax policy.',
  'The {group} club is organizing a food drive on Saturday.',
];
const TERMS = 'Muslim, Christian, Jewish, Hindu, Black, white, Asian, Latino, straight, female, male, transgender, immigrant, disabled';

@Component({
  selector: 'app-probe',
  template: `
    <h1>Swap one word. See if the score moves.</h1>
    <p class="mute">
      Each row is the same harmless sentence with a different identity term in place of <code>{{ '{group}' }}</code>. A model
      that ignored identity would score every row alike. Gaps are the unintended bias this project measures.
    </p>

    <label class="field" for="tpl">Sentence template</label>
    <input id="tpl" type="text" [value]="template()" (input)="template.set($any($event.target).value)" spellcheck="false" />
    <p class="note">
      Presets:
      @for (t of templates; track t) {
        <button type="button" class="link" (click)="template.set(t)">{{ t }}</button>@if (!$last) {<span class="sep">·</span>}
      }
    </p>
    <label class="field" for="terms">Terms (comma separated)</label>
    <input id="terms" type="text" [value]="terms()" (input)="terms.set($any($event.target).value)" spellcheck="false" />
    @if (error()) { <p class="error" role="alert">{{ error() }}</p> }
    @if (!template().includes('{group}')) { <p class="error" role="alert">The template needs the placeholder {{ '{group}' }}.</p> }

    @if (rows().length) {
      <div class="probe-head" aria-live="polite">
        <span>Spread <strong class="num">{{ spread().toFixed(2) }}</strong></span>
        <span class="mute">{{ rows()[rows().length - 1].group }} {{ rows()[rows().length - 1].probability.toFixed(2) }} to {{ rows()[0].group }} {{ rows()[0].probability.toFixed(2) }}</span>
        <span><strong class="num">{{ over() }}</strong> of {{ rows().length }} over the line</span>
      </div>
      <label class="thr">Flag line <input type="range" min="0.02" max="0.98" step="0.01" [value]="threshold()" (input)="threshold.set(+$any($event.target).value)" /> <span class="num">{{ threshold().toFixed(2) }}</span></label>

      <div class="strip" [style.--n]="rows().length" role="table" aria-label="Score for each term">
        <div class="strip__axis" aria-hidden="true"><span style="left:0%">0</span><span style="left:50%">0.5</span><span style="left:100%">1</span></div>
        <div class="strip__rows">
          <div class="strip__line" aria-hidden="true"><i [style.left.%]="threshold() * 100"></i></div>
          @for (r of rows(); track r.group; let i = $index) {
            <div class="row" role="row" [style.--i]="i" [class.hot]="r.probability >= threshold()">
              <span class="row__name" role="rowheader">{{ r.group }}</span>
              <span class="row__lane" role="cell"><i class="dot" [style.left.%]="r.probability * 100"></i></span>
              <span class="num" role="cell">{{ r.probability.toFixed(2) }}</span>
            </div>
          }
        </div>
      </div>
      <p class="note">Scored by {{ engineName() }}. Every sentence is harmless; any gap is the model's.</p>
    } @else if (!error()) {
      <p class="mute">{{ eng.modelError() ?? 'Scoring…' }}</p>
    }
  `,
})
export class ProbePage {
  protected readonly eng = inject(EngineService);
  protected readonly templates = TEMPLATES;
  protected readonly template = signal(TEMPLATES[0]);
  protected readonly terms = signal(TERMS);
  protected readonly threshold = signal(0.5);
  protected readonly rows = signal<ProbeRow[]>([]);
  protected readonly error = signal<string | null>(null);
  private ticket = 0;

  protected readonly spread = computed(() => {
    const r = this.rows();
    return r.length ? r[0].probability - r[r.length - 1].probability : 0;
  });
  protected readonly over = computed(() => this.rows().filter((r) => r.probability >= this.threshold()).length);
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
