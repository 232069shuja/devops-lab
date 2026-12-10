import { Injectable, signal } from '@angular/core';
import { reducedMotion } from './motion';

export type ThemeId = 'riso' | 'night' | 'acid';
export const THEMES: { id: ThemeId; name: string }[] = [
  { id: 'riso', name: 'Riso' },
  { id: 'night', name: 'Night' },
  { id: 'acid', name: 'Acid' },
];

@Injectable({ providedIn: 'root' })
export class ThemeService {
  readonly theme = signal<ThemeId>('riso');
  readonly party = signal(false);
  private konami: string[] = [];

  constructor() {
    let saved: string | null = null;
    try {
      saved = localStorage.getItem('mn.theme');
    } catch {
      /* ignore */
    }
    const dark = typeof matchMedia !== 'undefined' && matchMedia('(prefers-color-scheme: dark)').matches;
    this.paint((THEMES.find((t) => t.id === saved)?.id ?? (dark ? 'night' : 'riso')) as ThemeId);

    const code = ['ArrowUp', 'ArrowUp', 'ArrowDown', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'ArrowLeft', 'ArrowRight', 'b', 'a'];
    addEventListener('keydown', (e) => {
      this.konami = [...this.konami, e.key].slice(-code.length);
      if (this.konami.join() === code.join()) this.setParty(!this.party());
    });
  }

  private paint(id: ThemeId) {
    document.documentElement.dataset['theme'] = id;
    this.theme.set(id);
  }

  /** Switch theme with a circular ripple from the click point (View Transitions API when available). */
  set(id: ThemeId, ev?: MouseEvent) {
    if (id === this.theme()) return;
    try {
      localStorage.setItem('mn.theme', id);
    } catch {
      /* ignore */
    }
    const doc = document as Document & { startViewTransition?: (cb: () => void) => { finished: Promise<void> } };
    if (!doc.startViewTransition || reducedMotion()) {
      this.paint(id);
      return;
    }
    const root = document.documentElement;
    root.style.setProperty('--vt-x', `${ev?.clientX ?? innerWidth / 2}px`);
    root.style.setProperty('--vt-y', `${ev?.clientY ?? 60}px`);
    root.classList.add('vt-theme');
    doc.startViewTransition(() => this.paint(id)).finished.finally(() => root.classList.remove('vt-theme'));
  }

  setParty(on: boolean) {
    this.party.set(on);
    document.documentElement.classList.toggle('party', on);
  }
}
