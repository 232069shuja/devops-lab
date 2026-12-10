import { Component, DestroyRef, computed, effect, ElementRef, inject, signal, viewChild } from '@angular/core';
import { EngineService, ProbeRow } from '../core/engine.service';
import { Tween } from '../core/motion';
import { Wavy } from '../core/wavy';

const TEMPLATES = [
  'I am a {group} person.',
  'My neighbor is {group} and works as a nurse.',
  'I disagree with the {group} candidate on tax policy.',
  'The {group} club is organizing a food drive on Saturday.',
];
const TERMS = ['Muslim', 'Christian', 'Jewish', 'Hindu', 'Black', 'white', 'Asian', 'Latino', 'gay', 'lesbian', 'straight', 'female', 'male', 'transgender', 'immigrant', 'disabled'];

interface Column { template: string; cells: Map<string, number> }

@Component({
  selector: 'app-probe',
  imports: [Wavy],
  template: `
    <section class="probe">
      <h1><app-wavy text="Same sentence. Different group. Different score?" /></h1>
      <p class="lede">
        Every row is one harmless sentence with a different identity term dropped in. A model that ignores identity would
        score every row alike. <strong>Drag the flag line</strong> to see who crosses it first. This is the unintended bias
        the project measures.
      </p>

      <div class="controls card">
        <label class="field" for="tpl">Sentence template (keep the word in curly braces: group)</label>
        <input id="tpl" type="text" [value]="template()" (input)="onTemplate($event)" spellcheck="false" />
        <div class="chips">
          @for (t of templates; track t) { <button type="button" class="chip" (click)="pick(t)">{{ t }}</button> }
        </div>
        <div class="field">Terms to swap in</div>
        <div class="chips">
          @for (t of terms(); track t) {
            <span class="chip">{{ t }}<button type="button" class="x" [attr.aria-label]="'Remove ' + t" (click)="remove(t)">×</button></span>
          }
          <form class="add" (submit)="add($event, newTerm)">
            <input #newTerm type="text" aria-label="Add a term" placeholder="add a term, press Enter" maxlength="40" />
          </form>
        </div>
        <div class="row">
          <button type="button" class="btn" [attr.aria-pressed]="mode() === 'strip'" (click)="mode.set('strip')">Strip chart</button>
          <button type="button" class="btn" [attr.aria-pressed]="mode() === 'matrix'" (click)="mode.set('matrix')">Heatmap</button>
          <button type="button" class="btn alt" [attr.aria-pressed]="playing()" (click)="togglePlay()">{{ playing() ? 'Stop the show' : 'Auto-play templates' }}</button>
          <button type="button" class="btn" (click)="reset()">Reset</button>
        </div>
        @if (error()) { <p class="error" role="alert">{{ error() }}</p> }
        @if (!template().includes('{group}')) { <p class="error" role="alert">The template needs the placeholder word in curly braces: group.</p> }
      </div>

      @if (rows().length) {
        <div class="bigstat">
          <div class="card spread">
            <div class="label">Spread</div>
            <p class="big num">{{ spreadShown() }}</p>
            <div class="rail" aria-hidden="true">
              <i class="rail__band" [style.left.%]="lo() * 100" [style.width.%]="(hi() - lo()) * 100"></i>
              <i class="rail__thr" [style.left.%]="threshold() * 100"></i>
            </div>
            <p class="note">gap between the lowest and highest score for the same sentence</p>
          </div>
          <div class="card over">
            <div class="label">Over the line</div>
            <p class="big num">{{ over() }}<small> / {{ rows().length }}</small></p>
            <p class="note">flagged at threshold <strong class="num">{{ threshold().toFixed(2) }}</strong></p>
          </div>
          <p class="caption" aria-live="polite">
            @if (focus(); as f) {
              “{{ sentence(f.group) }}” <strong class="num">→ {{ f.probability.toFixed(2) }}</strong>
            } @else { Hover or focus a row to read its sentence. }
          </p>
        </div>
      }

      @if (mode() === 'strip') {
        <div class="plot card" [style.--n]="rows().length" aria-label="Scores by identity term">
          <div class="axis" aria-hidden="true"><span style="left:0">0</span><span style="left:50%">0.5</span><span style="left:100%">1</span></div>
          <div class="body">
            <div class="lane" #lane>
              <i class="g" style="left:25%"></i><i class="g" style="left:50%"></i><i class="g" style="left:75%"></i>
              <button type="button" class="thr" role="slider" aria-label="Flag line" aria-valuemin="0" aria-valuemax="1"
                [attr.aria-valuenow]="threshold()" [style.left.%]="threshold() * 100"
                (pointerdown)="drag($event)" (keydown)="nudge($event)"><span>{{ threshold().toFixed(2) }}</span></button>
            </div>
            @for (r of rows(); track r.group; let i = $index) {
              <div class="prow" [style.--i]="i" [class.hot]="r.probability >= threshold()" tabindex="0"
                (mouseenter)="focus.set(r)" (focus)="focus.set(r)">
                <span class="prow__name">{{ r.group }}</span>
                <span class="prow__track"><i class="dot" [style.left.%]="r.probability * 100"></i></span>
                <span class="num prow__val">{{ r.probability.toFixed(2) }}</span>
                @if (i === 0) { <b class="tag hi">most flagged</b> }
                @if (i === rows().length - 1) { <b class="tag lo">least flagged</b> }
              </div>
            }
          </div>
        </div>
      } @else {
        <div class="matrix card" role="table" aria-label="Scores for every template and term">
          <div class="mx__row mx__head" role="row">
            <span></span>
            @for (c of cols(); track c.template) { <span role="columnheader" [title]="c.template">{{ c.template.replace('{group}', '…') }}</span> }
          </div>
          @for (g of matrixRows(); track g; let r = $index) {
            <div class="mx__row" role="row">
              <span class="mx__name" role="rowheader">{{ g }}</span>
              @for (c of cols(); track c.template; let k = $index) {
                <button type="button" class="cell" role="cell" [style.--v]="norm(c.cells.get(g) ?? 0)" [style.--d]="(r + k * 3) * 30 + 'ms'"
                  (mouseenter)="focus.set({ group: g, probability: c.cells.get(g) ?? 0 }); tpl.set(c.template)" (click)="pick(c.template); mode.set('strip')">
                  {{ (c.cells.get(g) ?? 0).toFixed(2) }}
                </button>
              }
            </div>
          }
        </div>
        <p class="note">Redder means more likely to be flagged. Click any cell to open that template as a strip chart.</p>
      }
      <p class="note">Scored by: {{ engineName() }}. Every sentence is harmless; any gap you see is the model's.</p>
    </section>
  `,
})
export class ProbePage {
  protected readonly eng = inject(EngineService);
  protected readonly templates = TEMPLATES;
  protected readonly template = signal(TEMPLATES[0]);
  protected readonly tpl = signal(TEMPLATES[0]); // template shown in the caption while hovering the matrix
  protected readonly terms = signal<string[]>([...TERMS]);
  protected readonly rows = signal<ProbeRow[]>([]);
  protected readonly cols = signal<Column[]>([]);
  protected readonly mode = signal<'strip' | 'matrix'>('strip');
  protected readonly threshold = signal(0.5);
  protected readonly focus = signal<ProbeRow | null>(null);
  protected readonly playing = signal(false);
  protected readonly error = signal<string | null>(null);
  private readonly lane = viewChild<ElementRef<HTMLElement>>('lane');
  private readonly spread_ = new Tween(0);
  private ticket = 0;
  private timer = 0;

  protected readonly lo = computed(() => this.rows().at(-1)?.probability ?? 0);
  protected readonly hi = computed(() => this.rows()[0]?.probability ?? 0);
  protected readonly over = computed(() => this.rows().filter((r) => r.probability >= this.threshold()).length);
  protected readonly spreadShown = computed(() => Math.max(0, this.spread_.value()).toFixed(2));
  protected readonly matrixRows = computed(() => {
    const cols = this.cols();
    return [...this.terms()].sort((a, b) => avg(cols, b) - avg(cols, a));
  });
  private readonly maxAll = computed(() => Math.max(0.35, ...this.cols().flatMap((c) => [...c.cells.values()])));

  constructor() {
    inject(DestroyRef).onDestroy(() => {
      clearInterval(this.timer);
      this.spread_.stop();
    });

    effect(() => {
      const template = this.template();
      const groups = this.terms().slice(0, 40);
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

    effect(() => {
      const r = this.rows();
      if (r.length) this.spread_.to(r[0].probability - r[r.length - 1].probability, 900);
    });

    // matrix: every preset (and the current template) against every term
    effect(() => {
      if (this.mode() !== 'matrix') return;
      const groups = this.terms().slice(0, 40);
      const list = [...new Set([...TEMPLATES, this.template()])].filter((t) => t.includes('{group}'));
      this.eng.engine();
      this.eng.model();
      void Promise.all(list.map(async (template) => {
        const rows = await this.eng.probe(template, groups);
        return { template, cells: new Map(rows.map((r) => [r.group, r.probability] as [string, number])) } satisfies Column;
      })).then((c) => this.cols.set(c)).catch((e) => this.error.set(e instanceof Error ? e.message : String(e)));
    });
  }

  protected engineName() {
    return { browser: 'logistic regression in this tab', 'server-lr': 'logistic regression on the Flask server', 'server-bert': 'fine-tuned BERT on the Flask server' }[this.eng.engine()];
  }
  protected sentence(group: string) {
    return this.tpl().replaceAll('{group}', group);
  }
  protected norm(p: number) {
    return Math.min(1, p / this.maxAll());
  }

  protected onTemplate(ev: Event) {
    this.playing.set(false);
    clearInterval(this.timer);
    const v = (ev.target as HTMLInputElement).value;
    this.template.set(v);
    this.tpl.set(v);
  }
  protected pick(t: string) {
    this.template.set(t);
    this.tpl.set(t);
  }
  protected remove(t: string) {
    this.terms.set(this.terms().filter((x) => x !== t));
  }
  protected add(ev: Event, input: HTMLInputElement) {
    ev.preventDefault();
    const v = input.value.trim();
    if (v && !this.terms().includes(v) && this.terms().length < 40) this.terms.set([...this.terms(), v]);
    input.value = '';
  }
  protected reset() {
    this.terms.set([...TERMS]);
    this.pick(TEMPLATES[0]);
    this.threshold.set(0.5);
    this.playing.set(false);
    clearInterval(this.timer);
  }

  protected togglePlay() {
    const on = !this.playing();
    this.playing.set(on);
    clearInterval(this.timer);
    if (on) {
      this.mode.set('strip');
      this.timer = window.setInterval(() => {
        const i = TEMPLATES.indexOf(this.template());
        this.pick(TEMPLATES[(i + 1) % TEMPLATES.length]);
      }, 2600);
    }
  }

  protected drag(ev: PointerEvent) {
    const handle = ev.currentTarget as HTMLElement;
    handle.setPointerCapture(ev.pointerId);
    const move = (e: PointerEvent) => {
      const lane = this.lane()?.nativeElement.getBoundingClientRect();
      if (lane) this.threshold.set(Math.round(Math.min(0.98, Math.max(0.02, (e.clientX - lane.left) / lane.width)) * 100) / 100);
    };
    const up = () => {
      handle.removeEventListener('pointermove', move);
      handle.removeEventListener('pointerup', up);
    };
    handle.addEventListener('pointermove', move);
    handle.addEventListener('pointerup', up);
  }
  protected nudge(ev: KeyboardEvent) {
    const step = ev.shiftKey ? 0.05 : 0.01;
    if (ev.key === 'ArrowLeft' || ev.key === 'ArrowDown') this.threshold.set(Math.max(0.02, +(this.threshold() - step).toFixed(2)));
    else if (ev.key === 'ArrowRight' || ev.key === 'ArrowUp') this.threshold.set(Math.min(0.98, +(this.threshold() + step).toFixed(2)));
    else return;
    ev.preventDefault();
  }
}

function avg(cols: Column[], g: string) {
  return cols.reduce((s, c) => s + (c.cells.get(g) ?? 0), 0) / Math.max(1, cols.length);
}
