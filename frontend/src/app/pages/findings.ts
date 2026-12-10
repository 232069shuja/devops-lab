import { Component, computed, signal } from '@angular/core';

type Est = [number, number]; // mean, 95% CI half-width across seeds
interface Pair { lr: Est; bert: Est; diff: Est }
interface Group { group: string; fpr: Pair; bpsn: Pair; seeds_bert_higher_fpr: number }
interface Findings { seeds: number[]; overall: ({ metric: string } & Pair)[]; groups: Group[] }

const MAX = 0.36;
const pos = (v: number) => Math.max(0, Math.min(100, (v / MAX) * 100));

@Component({
  selector: 'app-findings',
  template: `
    <h1>A fine-tuned BERT beats logistic regression. The margin is real and modest.</h1>
    <p class="mute">
      Both models were trained on the same 31,653 comments from Measuring Hate Speech and scored on held-out comments. Each
      number is the mean of {{ data()?.seeds?.length ?? '…' }} runs, each with its own random split and training seed, with a 95%
      interval across runs. The paper we started from reported 57.1% accuracy for logistic regression against 89% for BERT. Here the gap is about three points.
    </p>

    @if (data(); as d) {
      <h2>Overall</h2>
      <table class="tbl">
        <thead><tr><th scope="col">Metric</th><th scope="col">Logistic regression</th><th scope="col">BERT</th><th scope="col">BERT minus LR</th></tr></thead>
        <tbody>
          @for (o of d.overall; track o.metric) {
            <tr>
              <th scope="row">{{ o.metric }}</th>
              <td class="num">{{ fmt(o.lr) }}</td><td class="num">{{ fmt(o.bert) }}</td>
              <td class="num" [class.sig]="sig(o.diff)">{{ sgn(o.diff[0]) }} ± {{ o.diff[1].toFixed(3) }}</td>
            </tr>
          }
        </tbody>
      </table>
      <p class="note">Bold: the interval excludes zero. Lower is better for "benign comments flagged"; higher is better elsewhere.</p>

      <h2>Benign comments wrongly flagged, by group</h2>
      <p class="note">Share of non-hateful comments about each group that the model flags. Whiskers are 95% intervals.</p>
      <div class="dumb" role="img" aria-label="Chart of the false-positive rate for each group, for logistic regression and BERT. The same numbers are in the table below.">
        <div class="dumb__axis" aria-hidden="true">
          @for (t of ticks; track t) { <span [style.left.%]="pos(t)">{{ (t * 100).toFixed(0) }}%</span> }
        </div>
        @for (g of rows(); track g.group) {
          <div class="dumb__row">
            <span class="dumb__name">{{ g.group }}</span>
            <span class="dumb__lane">
              <i class="dumb__wk" style="top:30%" [style.left.%]="pos(g.fpr.lr[0] - g.fpr.lr[1])" [style.width.%]="pos(g.fpr.lr[0] + g.fpr.lr[1]) - pos(g.fpr.lr[0] - g.fpr.lr[1])"></i>
              <i class="dumb__wk" style="top:70%" [style.left.%]="pos(g.fpr.bert[0] - g.fpr.bert[1])" [style.width.%]="pos(g.fpr.bert[0] + g.fpr.bert[1]) - pos(g.fpr.bert[0] - g.fpr.bert[1])"></i>
              <i class="dumb__link" [style.left.%]="min(pos(g.fpr.lr[0]), pos(g.fpr.bert[0]))" [style.width.%]="abs(pos(g.fpr.lr[0]) - pos(g.fpr.bert[0]))"></i>
              <i class="dumb__pt lr" [style.left.%]="pos(g.fpr.lr[0])"></i>
              <i class="dumb__pt bert" [style.left.%]="pos(g.fpr.bert[0])"></i>
            </span>
          </div>
        }
      </div>
      <p class="note key"><i class="lr"></i>logistic regression <i class="bert"></i>BERT</p>

      <details>
        <summary>The same data as a table</summary>
        <table class="tbl">
          <thead><tr><th scope="col">Group</th><th scope="col">LR</th><th scope="col">BERT</th><th scope="col">BERT minus LR</th><th scope="col">Runs BERT flags more</th></tr></thead>
          <tbody>
            @for (g of rows(); track g.group) {
              <tr>
                <th scope="row">{{ g.group }}</th>
                <td class="num">{{ fmt(g.fpr.lr) }}</td><td class="num">{{ fmt(g.fpr.bert) }}</td>
                <td class="num" [class.sig]="sig(g.fpr.diff)">{{ sgn(g.fpr.diff[0]) }} ± {{ g.fpr.diff[1].toFixed(3) }}</td>
                <td class="num">{{ g.seeds_bert_higher_fpr }} of {{ d.seeds.length }}</td>
              </tr>
            }
          </tbody>
        </table>
      </details>

      <h2>What held up, and what didn't</h2>
      <p>
        BERT's bias AUC is significantly higher for ten of the eleven groups shown (all but white), so it more often ranks a
        harmless comment about a group below a hateful one. Its false-positive rate is clearly lower for Muslim, Jewish, Black
        and Middle Eastern targets and for women.
      </p>
      <div class="callout">
        <p>
          <strong>Retracted.</strong> An early single run suggested <span class="strike">BERT is worse than logistic regression for white
          and Christian targets</span>. Over {{ d.seeds.length }} runs that gap vanishes: the intervals include zero. It was noise,
          and the correction stays visible.
        </p>
      </div>
    } @else {
      <p class="mute">{{ failed() ? 'Could not load the results file.' : 'Loading results…' }}</p>
    }
  `,
})
export class FindingsPage {
  protected readonly data = signal<Findings | null>(null);
  protected readonly failed = signal(false);
  protected readonly ticks = [0, 0.1, 0.2, 0.3];
  protected readonly pos = pos;
  protected readonly abs = Math.abs;
  protected readonly min = Math.min;
  protected readonly rows = computed(() => [...(this.data()?.groups ?? [])].sort((a, b) => b.fpr.lr[0] - a.fpr.lr[0]));

  constructor() {
    fetch(new URL('data/findings.json', document.baseURI))
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((j: Findings) => this.data.set(j))
      .catch(() => this.failed.set(true));
  }

  protected fmt([m, h]: Est) {
    return `${m.toFixed(3)} ± ${h.toFixed(3)}`;
  }
  protected sgn(m: number) {
    return `${m >= 0 ? '+' : '−'}${Math.abs(m).toFixed(3)}`;
  }
  protected sig([m, h]: Est) {
    return Math.abs(m) > h;
  }
}
