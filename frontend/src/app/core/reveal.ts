import { Directive, ElementRef, OnDestroy, inject, output, signal } from '@angular/core';
import { reducedMotion } from './motion';

/** Adds the class "in" (once) when the element scrolls into view, and emits (revealed). */
@Directive({ selector: '[reveal]', host: { '[class.in]': 'seen()' } })
export class Reveal implements OnDestroy {
  protected readonly seen = signal(false);
  readonly revealed = output<void>();
  private io?: IntersectionObserver;

  constructor() {
    const el = inject<ElementRef<HTMLElement>>(ElementRef).nativeElement;
    const fire = () => {
      this.seen.set(true);
      this.revealed.emit();
    };
    if (typeof IntersectionObserver === 'undefined' || reducedMotion()) {
      queueMicrotask(fire);
      return;
    }
    this.io = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          fire();
          this.io?.disconnect();
        }
      },
      { threshold: 0.18 },
    );
    this.io.observe(el);
  }
  ngOnDestroy() {
    this.io?.disconnect();
  }
}
