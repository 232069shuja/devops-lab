import { Component, computed, signal } from '@angular/core';

type Est = [number, number]; // mean, 95% CI half-width across seeds
interface Pair { lr: Est; bert: Est; diff: Est }
interface Group { group: string; fpr: Pair; bpsn: Pair; seeds_bert_higher_fpr: number }
type Ann = Record<string, { main: Est; control: Est }>;
interface Findings { seeds: number[]; overall: ({ metric: string } & Pair)[]; groups: Group[]; annotators?: { lr: Ann; bert: Ann }; mitigation?: Record<string, Record<'pooled' | 'balanced' | 'liberal' | 'conservative', Est>> }

const MAX = 0.36;
const pos = (v: number) => Math.max(0, Math.min(100, (v / MAX) * 100));
const A0 = -0.14, A1 = 0.06;
const apos = (v: number) => Math.max(0, Math.min(100, ((v - A0) / (A1 - A0)) * 100));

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

      @if (d.annotators; as an) {
        <h2>Who labels matters</h2>
        <p>
          We trained one model on the labels of <strong>liberal</strong> annotators and another on the labels of
          <strong>conservative</strong> annotators, using the same 9,349 comments (each rated by both groups), then counted how often each
          wrongly flags a benign comment about a group. Each dot is the liberal-trained model minus the conservative-trained one.
          Left of the line means the conservative-trained model flags more.
        </p>
        <div class="dumb" role="img" aria-label="Chart of the difference in false-positive rate between a model trained on liberal annotators' labels and one trained on conservative annotators' labels, for each group, for logistic regression and BERT. The same numbers are in the table below.">
          <div class="dumb__axis" aria-hidden="true">
            @for (t of aticks; track t) { <span [style.left.%]="apos(t)">{{ t > 0 ? '+' : '' }}{{ (t * 100).toFixed(0) }}</span> }
          </div>
          @for (g of arows(); track g) {
            <div class="dumb__row">
              <span class="dumb__name">{{ g }}</span>
              <span class="dumb__lane">
                <i class="dumb__zero" [style.left.%]="apos(0)"></i>
                <i class="dumb__wk" style="top:30%" [style.left.%]="apos(an.lr[g].main[0] - an.lr[g].main[1])" [style.width.%]="apos(an.lr[g].main[0] + an.lr[g].main[1]) - apos(an.lr[g].main[0] - an.lr[g].main[1])"></i>
                <i class="dumb__wk" style="top:70%" [style.left.%]="apos(an.bert[g].main[0] - an.bert[g].main[1])" [style.width.%]="apos(an.bert[g].main[0] + an.bert[g].main[1]) - apos(an.bert[g].main[0] - an.bert[g].main[1])"></i>
                <i class="dumb__pt lr" [style.left.%]="apos(an.lr[g].main[0])"></i>
                <i class="dumb__pt bert" [style.left.%]="apos(an.bert[g].main[0])"></i>
              </span>
            </div>
          }
        </div>
        <p class="note key"><i class="lr"></i>logistic regression <i class="bert"></i>BERT. Units: percentage points of benign comments flagged. Whiskers are 95% intervals over {{ d.seeds.length }} runs.</p>
        <details>
          <summary>The same data as a table, with the random-split control</summary>
          <table class="tbl">
            <thead><tr><th scope="col">Group</th><th scope="col">LR</th><th scope="col">LR control</th><th scope="col">BERT</th><th scope="col">BERT control</th></tr></thead>
            <tbody>
              @for (g of arows(); track g) {
                <tr>
                  <th scope="row">{{ g }}</th>
                  <td class="num" [class.sig]="sig(an.lr[g].main)">{{ sgn(an.lr[g].main[0]) }} ± {{ an.lr[g].main[1].toFixed(3) }}</td>
                  <td class="num">{{ sgn(an.lr[g].control[0]) }} ± {{ an.lr[g].control[1].toFixed(3) }}</td>
                  <td class="num" [class.sig]="sig(an.bert[g].main)">{{ sgn(an.bert[g].main[0]) }} ± {{ an.bert[g].main[1].toFixed(3) }}</td>
                  <td class="num">{{ sgn(an.bert[g].control[0]) }} ± {{ an.bert[g].control[1].toFixed(3) }}</td>
                </tr>
              }
            </tbody>
          </table>
          <p class="note">The control splits the same annotators at random into two groups of the same sizes. Bold: the interval excludes zero.</p>
        </details>
        <p>
          For both model families, the conservative-trained model flags about 6 to 7 percentage points more benign comments about
          <strong>white people</strong> and <strong>Christians</strong>, and the random-split control shows nothing. This fits the raw ratings:
          conservative annotators call comments about white people hateful 33.7% of the time against 24.6% for liberal annotators.
        </p>
        <p class="note">
          Caveats: many groups were tested per model without a multiple-comparison correction; the ideology contrast was run once per model family;
          the reference label is itself an aggregate of all raters. Annotator-group effects on labels and on models have been studied before
          (Sap et al. 2022; Goyal et al. 2022); what is new here is this dataset, the false-positive view by target group, and the control.
          See <a href="https://github.com/232069shuja/devops-lab/blob/main/research/LITERATURE.md">the literature check</a>.
        </p>
      }

      @if (d.mitigation; as mt) {
        <h2>Does balancing the raters help?</h2>
        <p>
          A natural fix is to build labels that give liberal and conservative raters equal weight instead of taking the usual
          majority vote over all raters. We tested it, with logistic regression only (the BERT version could not be run).
          The table shows how often each model wrongly flags a benign comment about a group, by how its training labels were built.
        </p>
        <div class="tblwrap"><table class="tbl">
          <thead><tr><th scope="col">Group</th><th scope="col">Pooled (usual)</th><th scope="col">Balanced</th><th scope="col">Liberal only</th><th scope="col">Conservative only</th></tr></thead>
          <tbody>
            @for (g of mrows(); track g) {
              <tr>
                <th scope="row">{{ g }}</th>
                <td class="num">{{ fmt(mt[g].pooled) }}</td><td class="num">{{ fmt(mt[g].balanced) }}</td>
                <td class="num">{{ fmt(mt[g].liberal) }}</td><td class="num">{{ fmt(mt[g].conservative) }}</td>
              </tr>
            }
          </tbody>
        </table></div>
        <p>
          It does not remove the dependence on who labels. For white targets, pooled labels give {{ fmt(mt['race white'].pooled) }}, balanced
          labels {{ fmt(mt['race white'].balanced) }}, and the single-group models bracket both ({{ fmt(mt['race white'].liberal) }} and {{ fmt(mt['race white'].conservative) }}).
          Balanced labels move the model toward the conservative-label one. They also mark more comments hateful overall, so part of the shift is a
          different threshold and not only a different mix of raters. There is no neutral label to recover: the pooled vote quietly reflects who was in the rater pool.
        </p>
      }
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
  protected readonly apos = apos;
  protected readonly aticks = [-0.12, -0.08, -0.04, 0, 0.04];
  protected readonly abs = Math.abs;
  protected readonly min = Math.min;
  protected readonly mrows = computed(() => {
    const m = this.data()?.mitigation;
    return m ? Object.keys(m).sort((x, y) => m[y].pooled[0] - m[x].pooled[0]) : [];
  });
  protected readonly arows = computed(() => {
    const a = this.data()?.annotators?.bert;
    return a ? Object.keys(a).sort((x, y) => a[x].main[0] - a[y].main[0]) : [];
  });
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
