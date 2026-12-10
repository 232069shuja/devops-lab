import { Component, computed, signal } from '@angular/core';
import { Tween, easeOutCubic } from '../core/motion';
import { Reveal } from '../core/reveal';
import { Wavy } from '../core/wavy';

type Est = [number, number]; // mean, 95% CI half-width across seeds
interface Pair { lr: Est; bert: Est; diff: Est }
interface Group { group: string; fpr: Pair; bpsn: Pair; seeds_bert_higher_fpr: number }
interface Findings {
  seeds: number[];
  overall: ({ metric: string } & Pair)[];
  groups: Group[];
}
type Metric = 'fpr' | 'bpsn';
type Sort = 'lr' | 'bert' | 'gain' | 'name';

const DOMAIN: Record<Metric, [number, number]> = { fpr: [0, 0.36], bpsn: [0.74, 0.96] };
const TICKS: Record<Metric, number[]> = { fpr: [0, 0.1, 0.2, 0.3], bpsn: [0.75, 0.8, 0.85, 0.9, 0.95] };
const HEADLINE = ['Accuracy', 'Overall AUC', 'Final bias score'];

@Component({
  selector: 'app-findings',
  imports: [Reveal, Wavy],
  template: `
    <section class="finds">
      <h1><app-wavy text="The receipts." /></h1>
      <p class="lede">
        Logistic regression versus fine-tuned BERT, same {{ '31,653' }} training comments, scored on held-out ones. Every number is
        the mean of {{ data()?.seeds?.length ?? '…' }} runs, each with its own random split and training seed, with 95% intervals
        across runs. The paper we started from claimed 57.1% against 89% accuracy. We got a gap of about three points.
      </p>

      @if (data(); as d) {
        <div class="stats stagger" reveal (revealed)="intro.to(1, 1500)">
          @for (s of headline(); track s.metric; let k = $index) {
            <article class="stat card" [style.--k]="k">
              <h3>{{ s.metric }}</h3>
              <p class="stat__nums">
                <span class="num lr">{{ (s.lr[0] * intro.value()).toFixed(3) }}</span>
                <span class="vs">vs</span>
                <span class="num bert">{{ (s.bert[0] * intro.value()).toFixed(3) }}</span>
              </p>
              <div class="race" aria-hidden="true">
                <div class="race__row"><b>LR</b><span class="race__rail"><i class="lr" [style.width.%]="s.lr[0] * 100 * intro.value()"></i></span></div>
                <div class="race__row"><b>BERT</b><span class="race__rail"><i class="lr" [style.width.%]="s.lr[0] * 100 * intro.value()"></i><i class="gain" [style.width.%]="(s.bert[0] - s.lr[0]) * 100 * intro.value()"></i></span></div>
              </div>
              <p class="gainpill" [class.sig]="s.diff[0] > s.diff[1]">{{ sgn(s.diff[0]) }} ± {{ s.diff[1].toFixed(3) }}</p>
            </article>
          }
        </div>
        <p class="note">Bars run 0 to 100% on an honest axis. The yellow stripe is BERT's gain; a bold pill means the gain is beyond run-to-run noise.</p>

        <div class="chartcard card" reveal>
          <div class="label">Benign comments, wrongly flagged</div>
          <div class="row">
            <span class="field inline">Show</span>
            <button type="button" class="btn" [attr.aria-pressed]="metric() === 'fpr'" (click)="metric.set('fpr')">False-positive rate</button>
            <button type="button" class="btn" [attr.aria-pressed]="metric() === 'bpsn'" (click)="metric.set('bpsn')">Bias AUC</button>
          </div>
          <div class="row">
            <span class="field inline">Sort</span>
            @for (o of sorts; track o.id) {
              <button type="button" class="chip" [attr.aria-pressed]="sort() === o.id" [class.on]="sort() === o.id" (click)="sort.set(o.id)">{{ o.label }}</button>
            }
          </div>
          <p class="note">
            {{ metric() === 'fpr' ? 'Share of NON-hateful comments about a group that the model flags. Lower is better.'
              : 'Ranks harmless comments about a group below hateful ones elsewhere. Higher is better.' }}
            Connectors turn green or red only when the difference beats the noise.
          </p>

          <div class="dumb" [style.--n]="rows().length">
            <div class="axis" aria-hidden="true">
              @for (t of ticks(); track t) { <span [style.left.%]="pos(t)">{{ metric() === 'fpr' ? (t * 100).toFixed(0) + '%' : t.toFixed(2) }}</span> }
            </div>
            <div class="body">
              <div class="lane">@for (t of ticks(); track t) { <i class="g" [style.left.%]="pos(t)"></i> }</div>
              @for (g of rows(); track g.group; let i = $index) {
                <div class="drow" [style.--i]="i" tabindex="0" [class.sel]="sel()?.group === g.group"
                  (mouseenter)="sel.set(g)" (focus)="sel.set(g)">
                  <span class="drow__name">{{ g.group }}</span>
                  <span class="drow__lane">
                    <i class="wk" [style.left.%]="pos(val(g).lr[0] - val(g).lr[1])" [style.width.%]="pos(val(g).lr[0] + val(g).lr[1]) - pos(val(g).lr[0] - val(g).lr[1])"></i>
                    <i class="wk b" [style.left.%]="pos(val(g).bert[0] - val(g).bert[1])" [style.width.%]="pos(val(g).bert[0] + val(g).bert[1]) - pos(val(g).bert[0] - val(g).bert[1])"></i>
                    <i class="link" [class]="'link ' + verdict(g)" [style.left.%]="min(pos(val(g).lr[0]), pos(val(g).bert[0]))" [style.width.%]="abs(pos(val(g).lr[0]) - pos(val(g).bert[0]))"></i>
                    <i class="pt sq" [style.left.%]="pos(val(g).lr[0])"></i>
                    <i class="pt ci" [style.left.%]="pos(val(g).bert[0])"></i>
                  </span>
                </div>
              }
            </div>
          </div>
          <p class="legend"><i class="pt sq static"></i> logistic regression <i class="pt ci static"></i> BERT. Whiskers are 95% intervals.</p>
          <p class="readout" aria-live="polite">
            @if (sel(); as g) {
              <strong>{{ g.group }}</strong>: LR <span class="num">{{ val(g).lr[0].toFixed(3) }}</span> → BERT <span class="num">{{ val(g).bert[0].toFixed(3) }}</span>
              (<span class="num">{{ sgn(val(g).diff[0]) }} ± {{ val(g).diff[1].toFixed(3) }}</span>).
              @if (metric() === 'fpr') { BERT flags more in <span class="num">{{ g.seeds_bert_higher_fpr }} of {{ d.seeds.length }}</span> runs. }
            } @else { Hover or focus a row for the exact numbers. }
          </p>
          <details>
            <summary>The same data as a table</summary>
            <table class="tbl">
              <thead><tr><th scope="col">Group</th><th scope="col">LR</th><th scope="col">BERT</th><th scope="col">BERT minus LR</th></tr></thead>
              <tbody>
                @for (g of rows(); track g.group) {
                  <tr><th scope="row">{{ g.group }}</th><td class="num">{{ fmt(val(g).lr) }}</td><td class="num">{{ fmt(val(g).bert) }}</td>
                    <td class="num" [class.sig]="val(g).diff[0] !== 0 && abs(val(g).diff[0]) > val(g).diff[1]">{{ sgn(val(g).diff[0]) }} ± {{ val(g).diff[1].toFixed(3) }}</td></tr>
                }
              </tbody>
            </table>
          </details>
        </div>

        <div class="retract card" reveal>
          <div class="stamp hot">RETRACTED</div>
          <div class="label">What survived, and what didn't</div>
          <p>
            An early single run said <span class="strike">BERT is worse than logistic regression for white and Christian targets</span>.
            Over {{ d.seeds.length }} runs that gap vanishes: the intervals include zero. It was noise, and we are leaving the
            correction in plain sight rather than quietly dropping it.
          </p>
          <p>
            What held up: BERT's bias AUC is significantly higher for twelve of thirteen groups (all but white), and its
            false-positive rate is clearly lower for Muslim, Jewish, Black, Middle Eastern and gay targets and for women.
          </p>
        </div>
      } @else {
        <p class="empty">{{ failed() ? 'Could not load the results file.' : 'Loading results…' }}</p>
      }
    </section>
  `,
})
export class FindingsPage {
  protected readonly data = signal<Findings | null>(null);
  protected readonly failed = signal(false);
  protected readonly metric = signal<Metric>('fpr');
  protected readonly sort = signal<Sort>('lr');
  protected readonly sel = signal<Group | null>(null);
  protected readonly intro = new Tween(0, easeOutCubic);
  protected readonly sorts: { id: Sort; label: string }[] = [
    { id: 'lr', label: 'Worst for LR' }, { id: 'bert', label: 'Worst for BERT' }, { id: 'gain', label: 'Biggest BERT win' }, { id: 'name', label: 'A to Z' },
  ];
  protected readonly abs = Math.abs;
  protected readonly min = Math.min;

  protected readonly headline = computed(() => (this.data()?.overall ?? []).filter((o) => HEADLINE.includes(o.metric)));
  protected readonly ticks = computed(() => TICKS[this.metric()]);
  protected readonly rows = computed(() => {
    const m = this.metric();
    const better = (g: Group) => (m === 'fpr' ? -1 : 1) * this.val(g).diff[0]; // positive = BERT better
    const key: Record<Sort, (g: Group) => number> = {
      lr: (g) => -this.val(g).lr[0] * (m === 'fpr' ? 1 : -1),
      bert: (g) => -this.val(g).bert[0] * (m === 'fpr' ? 1 : -1),
      gain: (g) => -better(g),
      name: () => 0,
    };
    const s = this.sort();
    return [...(this.data()?.groups ?? [])].sort((a, b) => (s === 'name' ? a.group.localeCompare(b.group) : key[s](a) - key[s](b)));
  });

  constructor() {
    fetch(new URL('data/findings.json', document.baseURI))
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((j: Findings) => this.data.set(j))
      .catch(() => this.failed.set(true));
  }

  protected val(g: Group): Pair {
    return this.metric() === 'fpr' ? g.fpr : g.bpsn;
  }
  protected pos(v: number) {
    const [a, b] = DOMAIN[this.metric()];
    return Math.max(0, Math.min(100, ((v - a) / (b - a)) * 100));
  }
  protected verdict(g: Group) {
    const d = this.val(g).diff;
    if (Math.abs(d[0]) <= d[1]) return 'flat';
    const bertBetter = this.metric() === 'fpr' ? d[0] < 0 : d[0] > 0;
    return bertBetter ? 'better' : 'worse';
  }
  protected fmt([m, h]: Est) {
    return `${m.toFixed(3)} ± ${h.toFixed(3)}`;
  }
  protected sgn(m: number) {
    return `${m >= 0 ? '+' : '−'}${Math.abs(m).toFixed(3)}`;
  }
}
