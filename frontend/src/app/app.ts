import { Component, inject } from '@angular/core';
import { RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import { ENGINE_LABEL, EngineId, EngineService } from './core/engine.service';

@Component({
  selector: 'app-root',
  imports: [RouterOutlet, RouterLink, RouterLinkActive],
  template: `
    <a class="skip" href="#main">Skip to content</a>
    <header class="masthead">
      <a class="masthead__name" routerLink="/read">Margin Notes</a>
      <nav aria-label="Sections">
        <a routerLink="/read" routerLinkActive="on">Read</a>
        <a routerLink="/probe" routerLinkActive="on">Probe</a>
        <a routerLink="/findings" routerLinkActive="on">Findings</a>
      </nav>
      <details class="engine">
        <summary>Engine: {{ label() }}</summary>
        <fieldset>
          <legend>Which model scores your text</legend>
          @for (e of engines; track e.id) {
            <label>
              <input type="radio" name="engine" [value]="e.id" [checked]="eng.engine() === e.id" (change)="eng.setEngine(e.id)" />
              {{ e.text }}
            </label>
          }
        </fieldset>
        @if (eng.engine() !== 'browser') {
          <label class="engine__url">API address
            <input type="url" [value]="eng.apiBase()" (change)="setApi($event)" spellcheck="false" />
          </label>
          <p class="engine__status" aria-live="polite">{{ status() }}</p>
          <button type="button" class="link" (click)="eng.checkServer()">Check the server</button>
        } @else {
          <p class="engine__status">Nothing leaves this tab. The 700 KB model file loads once and scores text locally.</p>
        }
      </details>
    </header>
    <main id="main"><router-outlet /></main>
    <footer class="foot">
      <p>
        A research prototype, not a moderation tool. A score measures resemblance to the labelled training comments,
        which contain offensive language, and it misreads quotation, sarcasm and reclaimed words.
      </p>
      <p>
        Model: {{ eng.spec()?.trained_on ?? 'loading…' }}. Data: Measuring Hate Speech, UC Berkeley D-Lab (CC BY 4.0).
        <a href="https://github.com/232069shuja/devops-lab">Source</a>
      </p>
    </footer>
  `,
})
export class App {
  protected readonly eng = inject(EngineService);
  protected readonly engines: { id: EngineId; text: string }[] = [
    { id: 'browser', text: 'This browser (logistic regression, works offline)' },
    { id: 'server-lr', text: 'Flask API: logistic regression' },
    { id: 'server-bert', text: 'Flask API: fine-tuned BERT (needs weights on the server)' },
  ];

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
