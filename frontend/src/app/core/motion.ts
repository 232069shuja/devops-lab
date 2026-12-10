import { signal } from '@angular/core';

export const reducedMotion = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches;

export const easeOutBack = (x: number) => {
  const c1 = 1.70158, c3 = c1 + 1;
  return 1 + c3 * Math.pow(x - 1, 3) + c1 * Math.pow(x - 1, 2);
};
export const easeOutCubic = (x: number) => 1 - Math.pow(1 - x, 3);

/** A number that eases toward its target. Read value() in templates; call to() to move it. */
export class Tween {
  readonly value = signal(0);
  private raf = 0;
  constructor(initial = 0, private readonly ease: (x: number) => number = easeOutBack) {
    this.value.set(initial);
  }
  to(target: number, ms = 800) {
    cancelAnimationFrame(this.raf);
    if (reducedMotion() || ms <= 0 || typeof requestAnimationFrame === 'undefined') {
      this.value.set(target);
      return;
    }
    const from = this.value();
    const t0 = performance.now();
    const step = (t: number) => {
      const k = Math.min(1, (t - t0) / ms);
      this.value.set(from + (target - from) * this.ease(k));
      if (k < 1) this.raf = requestAnimationFrame(step);
    };
    this.raf = requestAnimationFrame(step);
  }
  stop() {
    cancelAnimationFrame(this.raf);
  }
}
