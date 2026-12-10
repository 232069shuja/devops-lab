import { Component, ElementRef, HostListener, afterNextRender, inject, signal } from '@angular/core';
import { RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import { ENGINE_LABEL, EngineId, EngineService } from './core/engine.service';
import { InkCanvas } from './core/ink';
import { THEMES, ThemeService } from './core/theme.service';

const FACTS = [
  '39,565 comments', '135,556 annotator ratings', '7,912 annotators', '2 models', '5 seeds each',
  'bert +3.1 pts accuracy', 'not a moderation tool', 'click anywhere', 'try the konami code',
];

@Component({
  selector: 'app-root',
  imports: [RouterOutlet, RouterLink, RouterLinkActive, InkCanvas],
  template: `
    <a class="skip" href="#main">Skip to content</a>
    <div class="fx" aria-hidden="true"><i></i><i></i><i></i></div>
    <div class="grain" aria-hidden="true"></div>
    <app-ink />

    <div class="marquee" role="presentation">
      <div class="marquee__track" aria-hidden="true">
        @for (copy of [0, 1]; track copy) { @for (f of facts; track f) { <span><b>✦</b> {{ f }}</span> } }
      </div>
    </div>

    <header class="top">
      <a class="logo" routerLink="/read" aria-label="Margin Notes, home">
        @for (c of logo; track $index) {<span [style.--n]="$index">{{ c }}</span>}
      </a>
      <nav class="nav" #nav aria-label="Sections">
        <i class="ind" aria-hidden="true" [style.transform]="'translateX(' + ind().x + 'px)'" [style.width.px]="ind().w"></i>
        <a routerLink="/read" routerLinkActive="on" #a1 (isActiveChange)="act($event, a1)">Read</a>
        <a routerLink="/probe" routerLinkActive="on" #a2 (isActiveChange)="act($event, a2)">Probe</a>
        <a routerLink="/findings" routerLinkActive="on" #a3 (isActiveChange)="act($event, a3)">Findings</a>
      </nav>
      <div class="tools">
        <fieldset class="swatches">
          <legend>Theme</legend>
          @for (t of themes; track t.id) {
            <label class="sw sw--{{ t.id }}" [title]="t.name + ' theme'">
              <input type="radio" name="theme" [value]="t.id" [checked]="theme.theme() === t.id" (click)="theme.set(t.id, $event)" [attr.aria-label]="t.name + ' theme'" />
              <span></span>
            </label>
          }
        </fieldset>
        <button type="button" class="btn alt" [attr.aria-pressed]="theme.party()" (click)="theme.setParty(!theme.party())">Party</button>
        <details class="engine">
          <summary>Engine: {{ label() }}</summary>
          <div class="engine__panel">
            <fieldset>
              <legend>Which model scores your text</legend>
              @for (e of engines; track e.id) {
                <label><input type="radio" name="engine" [value]="e.id" [checked]="eng.engine() === e.id" (change)="eng.setEngine(e.id)" /> {{ e.text }}</label>
              }
            </fieldset>
            @if (eng.engine() !== 'browser') {
              <label>API address <input type="url" [value]="eng.apiBase()" (change)="setApi($event)" spellcheck="false" /></label>
              <p class="engine__status" aria-live="polite">{{ status() }}</p>
              <button type="button" class="btn" (click)="eng.checkServer()">Check the server</button>
            } @else {
              <p class="engine__status">Nothing leaves this tab. The 700 KB model loads once and scores text locally.</p>
            }
          </div>
        </details>
      </div>
    </header>

    <main id="main"><router-outlet /></main>
    <footer class="foot">
      <div class="card">
        <p>
          <strong>A research prototype, not a moderation tool.</strong> A score measures resemblance to the labelled training
          comments, which contain offensive language. It misreads quotation, sarcasm and reclaimed words.
        </p>
        <p>
          Model: {{ eng.spec()?.trained_on ?? 'loading…' }}. Data: Measuring Hate Speech, UC Berkeley D-Lab (CC BY 4.0).
          <a href="https://github.com/232069shuja/devops-lab">Source</a>
        </p>
      </div>
    </footer>
  `,
})
export class App {
  protected readonly eng = inject(EngineService);
  protected readonly theme = inject(ThemeService);
  protected readonly themes = THEMES;
  protected readonly facts = FACTS;
  protected readonly logo = [...'Margin Notes'].map((c) => (c === ' ' ? '\u00a0' : c));
  protected readonly ind = signal({ x: 0, w: 0 });
  protected readonly engines: { id: EngineId; text: string }[] = [
    { id: 'browser', text: 'This browser (logistic regression, works offline)' },
    { id: 'server-lr', text: 'Flask API: logistic regression' },
    { id: 'server-bert', text: 'Flask API: fine-tuned BERT (needs weights on the server)' },
  ];
  private active: HTMLElement | null = null;
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);

  constructor() {
    // the sliding pill must be re-measured once web fonts have changed the link widths
    afterNextRender(() => void document.fonts?.ready.then(() => this.measure()));
  }

  protected act(isActive: boolean, el: HTMLElement) {
    if (!isActive) return;
    this.active = el;
    this.measure();
  }
  @HostListener('window:resize') protected measure() {
    if (this.active) this.ind.set({ x: this.active.offsetLeft, w: this.active.offsetWidth });
  }

  protected label() {
    return ENGINE_LABEL[this.eng.engine()];
  }
  protected setApi(ev: Event) {
    this.eng.setApiBase((ev.target as HTMLInputElement).value);
    void this.eng.checkServer();
  }
  protected status() {
    const s = this.eng.server();
    switch (s.kind) {
      case 'checking':
        return 'Checking…';
      case 'down':
        return `Cannot reach ${this.eng.apiBase()} (${s.message}). Start it with: python backend/app.py`;
      case 'up':
        return s.bert ? 'Server is up. BERT is loaded.' : `Server is up. BERT is not loaded (${s.bertStatus}).`;
      default:
        return 'Not checked yet.';
    }
  }
}
