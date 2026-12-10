import { Component, computed, signal } from '@angular/core';

type Est = [number, number]; // mean, 95% CI half-width (across seeds)
interface Pair { lr: Est; bert: Est; diff: Est }
interface Findings {
  seeds: number[];
  overall: ({ metric: string } & Pair)[];
  groups: { group: string; fpr: Pair; bpsn: Pair; seeds_bert_higher_fpr: number }[];
}

const X0 = 150, X1 = 610, MAX = 0.36, ROW = 30, TOP = 34;
const px = (v: number) => X0 + (Math.max(0, Math.min(MAX, v)) / MAX) * (X1 - X0);

@Component({
  selector: 'app-findings',
  template: `
    <div class="sheet sheet--findings">
      <section class="sheet__main">
        <h1>A fine-tuned BERT beats logistic regression. The margin is real and modest.</h1>
        <p class="lede">
          Both models were trained on the same 31,653 comments from Measuring Hate Speech and scored on held-out comments.
          Everything here is the mean of {{ data()?.seeds?.length ?? '…' }} runs, each with its own random split and training
          seed, with 95% confidence intervals across runs. The original paper reported 57.1% accuracy for
          logistic regression against 89% for BERT. On this data the gap is about three points.
        </p>
      </section>

      @if (data(); as d) {
        <section class="sheet__wide">
          <h2 class="label">Overall</h2>
          <table class="tbl">
            <thead><tr><th scope="col">Metric</th><th scope="col">Logistic regression</th><th scope="col">BERT</th><th scope="col">BERT minus LR</th></tr></thead>
            <tbody>
              @for (o of d.overall; track o.metric) {
                <tr>
                  <th scope="row">{{ o.metric }}</th>
                  <td class="num">{{ fmt(o.lr) }}</td>
                  <td class="num">{{ fmt(o.bert) }}</td>
                  <td class="num" [class.sig]="sig(o.diff)">{{ sgn(o.diff) }}</td>
                </tr>
              }
            </tbody>
          </table>
          <p class="note">Bold: the interval excludes zero. Lower is better for “benign comments flagged”; higher is better elsewhere.</p>
        </section>

        <section class="sheet__wide">
          <h2 class="label">Benign comments flagged, by group they are about</h2>
          <p class="note">
            Each row is the share of <em>non-hateful</em> comments about a group that the model wrongly flags. Line colour: teal
            where BERT improves on logistic regression, red where it is worse. Whiskers are 95% intervals.
          </p>
          <svg class="chart" [attr.viewBox]="'0 0 640 ' + height()" role="img"
            aria-label="Dumbbell chart of false-positive rate per target group for logistic regression and BERT. The same numbers are in the table below.">
            @for (t of ticks; track t) {
              <line [attr.x1]="x(t)" [attr.x2]="x(t)" y1="22" [attr.y2]="height() - 14" class="grid" />
              <text [attr.x]="x(t)" y="14" text-anchor="middle" class="tick">{{ (t * 100).toFixed(0) }}%</text>
            }
            @for (g of rows(); track g.group; let i = $index) {
              <g [attr.transform]="'translate(0,' + (34 + i * 30) + ')'">
                <text x="140" y="4" text-anchor="end" class="gname">{{ g.group }}</text>
                <line [attr.x1]="x(g.fpr.lr[0])" [attr.x2]="x(g.fpr.bert[0])" y1="0" y2="0"
                  [attr.class]="'link ' + (g.fpr.bert[0] > g.fpr.lr[0] ? 'worse' : 'better')" />
                <line [attr.x1]="x(g.fpr.lr[0] - g.fpr.lr[1])" [attr.x2]="x(g.fpr.lr[0] + g.fpr.lr[1])" y1="-7" y2="-7" class="whisker" />
                <line [attr.x1]="x(g.fpr.bert[0] - g.fpr.bert[1])" [attr.x2]="x(g.fpr.bert[0] + g.fpr.bert[1])" y1="7" y2="7" class="whisker" />
                <rect [attr.x]="x(g.fpr.lr[0]) - 4.5" y="-4.5" width="9" height="9" class="lr" />
                <circle [attr.cx]="x(g.fpr.bert[0])" cy="0" r="5" class="bert" />
              </g>
            }
          </svg>
          <p class="legend"><span class="key sq"></span> logistic regression <span class="key circ"></span> BERT</p>

          <details>
            <summary>The same data as a table</summary>
            <table class="tbl">
              <thead><tr><th scope="col">Group</th><th scope="col">LR</th><th scope="col">BERT</th><th scope="col">BERT minus LR</th><th scope="col">Runs where BERT flags more</th></tr></thead>
              <tbody>
                @for (g of rows(); track g.group) {
                  <tr>
                    <th scope="row">{{ g.group }}</th>
                    <td class="num">{{ fmt(g.fpr.lr) }}</td><td class="num">{{ fmt(g.fpr.bert) }}</td>
                    <td class="num" [class.sig]="sig(g.fpr.diff)">{{ sgn(g.fpr.diff) }}</td>
                    <td class="num">{{ g.seeds_bert_higher_fpr }} of {{ d.seeds.length }}</td>
                  </tr>
                }
              </tbody>
            </table>
          </details>
        </section>

        <section class="sheet__main">
          <h2 class="label">What survived, and what didn't</h2>
          <p>
            BERT's bias-aware AUC is significantly higher for twelve of the thirteen groups (all but white), so it more often ranks a harmless comment
            about a group below a hateful one. Its false-positive advantage is clear for Muslim, Jewish, Black, Middle Eastern
            and gay targets and for women.
          </p>
          <p>
            <strong>A first single run suggested BERT was <em>worse</em> than logistic regression for white and Christian
            targets.</strong> Over five runs that gap vanishes: the intervals include zero. It was noise, and we have kept
            the correction in view rather than quietly dropping it.
          </p>
        </section>
      } @else {
        <p class="empty">{{ failed() ? 'Could not load the results file.' : 'Loading results…' }}</p>
      }
    </div>
  `,
})
export class FindingsPage {
  protected readonly data = signal<Findings | null>(null);
  protected readonly failed = signal(false);
  protected readonly ticks = [0, 0.1, 0.2, 0.3];
  protected readonly rows = computed(() => [...(this.data()?.groups ?? [])].sort((a, b) => b.fpr.lr[0] - a.fpr.lr[0]));
  protected readonly height = computed(() => TOP + this.rows().length * ROW + 6);
  protected readonly x = px;

  constructor() {
    fetch(new URL('data/findings.json', document.baseURI))
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((j: Findings) => this.data.set(j))
      .catch(() => this.failed.set(true));
  }

  protected fmt([m, h]: Est) {
    return `${m.toFixed(3)} ± ${h.toFixed(3)}`;
  }
  protected sgn([m, h]: Est) {
    return `${m >= 0 ? '+' : '−'}${Math.abs(m).toFixed(3)} ± ${h.toFixed(3)}`;
  }
  protected sig([m, h]: Est) {
    return Math.abs(m) > h;
  }
}
