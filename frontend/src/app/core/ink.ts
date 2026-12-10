import { Component, ElementRef, NgZone, OnDestroy, afterNextRender, effect, inject, viewChild } from '@angular/core';
import { reducedMotion } from './motion';
import { ThemeService } from './theme.service';

interface Bit { x: number; y: number; vx: number; vy: number; r: number; rot: number; vr: number; life: number; max: number; color: string; shape: 0 | 1 | 2 }

/** Full-screen canvas: clicks burst into paper-cut confetti, the pointer leaves a short dotted trail. */
@Component({
  selector: 'app-ink',
  template: `<canvas #c aria-hidden="true"></canvas>`,
  styles: [`:host { position: fixed; inset: 0; pointer-events: none; z-index: 60; } canvas { width: 100%; height: 100%; display: block; }`],
})
export class InkCanvas implements OnDestroy {
  private readonly canvas = viewChild.required<ElementRef<HTMLCanvasElement>>('c');
  private readonly theme = inject(ThemeService);
  private readonly zone = inject(NgZone);
  private bits: Bit[] = [];
  private raf = 0;
  private last = 0;
  private lastTrail = 0;
  private ctx!: CanvasRenderingContext2D;
  private dpr = 1;
  private partyTimer = 0;
  private off: (() => void)[] = [];

  constructor() {
    effect(() => {
      clearInterval(this.partyTimer);
      if (this.theme.party() && !reducedMotion()) {
        this.partyTimer = window.setInterval(() => this.burst(Math.random() * innerWidth, Math.random() * innerHeight * 0.8, 14), 650);
      }
    });
    afterNextRender(() => {
      if (reducedMotion()) return;
      const c = this.canvas().nativeElement;
      this.ctx = c.getContext('2d')!;
      const size = () => {
        this.dpr = Math.min(2, devicePixelRatio || 1);
        c.width = innerWidth * this.dpr;
        c.height = innerHeight * this.dpr;
      };
      size();
      const on = <K extends keyof WindowEventMap>(t: K, f: (e: WindowEventMap[K]) => void) => {
        addEventListener(t, f as EventListener, { passive: true });
        this.off.push(() => removeEventListener(t, f as EventListener));
      };
      on('resize', size);
      on('pointerdown', (e) => {
        const t = e.target as HTMLElement;
        if (t.closest('textarea, input, summary, select')) return;
        this.burst(e.clientX, e.clientY, 18);
      });
      on('pointermove', (e) => {
        if (e.pointerType !== 'mouse' || e.timeStamp - this.lastTrail < 55) return;
        this.lastTrail = e.timeStamp;
        this.spawn(e.clientX, e.clientY, 1, 0.55);
      });
    });
  }

  private palette() {
    const s = getComputedStyle(document.documentElement);
    return ['--a1', '--a2', '--a3', '--a4', '--a5'].map((v) => s.getPropertyValue(v).trim() || '#ff4b2b');
  }

  private burst(x: number, y: number, n: number) {
    this.spawn(x, y, n, 1);
  }

  private spawn(x: number, y: number, n: number, power: number) {
    if (!this.ctx) return;
    const pal = this.palette();
    for (let i = 0; i < n; i++) {
      const a = Math.random() * Math.PI * 2;
      const v = (2 + Math.random() * 6) * power;
      this.bits.push({
        x, y, vx: Math.cos(a) * v, vy: Math.sin(a) * v - 2 * power,
        r: (4 + Math.random() * 6) * (power < 1 ? 0.6 : 1), rot: Math.random() * 6, vr: (Math.random() - 0.5) * 0.4,
        life: 0, max: 38 + Math.random() * 26, color: pal[(Math.random() * pal.length) | 0], shape: (Math.random() * 3 | 0) as 0 | 1 | 2,
      });
    }
    if (!this.raf) this.zone.runOutsideAngular(() => (this.raf = requestAnimationFrame(this.frame)));
  }

  private frame = (t: number) => {
    const dt = Math.min(2, (t - (this.last || t)) / 16.7);
    this.last = t;
    const { ctx, dpr } = this;
    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    const ink = getComputedStyle(document.documentElement).getPropertyValue('--ink').trim() || '#111';
    this.bits = this.bits.filter((b) => b.life < b.max);
    for (const b of this.bits) {
      b.life += dt;
      b.vy += 0.28 * dt;
      b.vx *= 0.985;
      b.x += b.vx * dt;
      b.y += b.vy * dt;
      b.rot += b.vr * dt;
      const k = 1 - b.life / b.max;
      ctx.save();
      ctx.translate(b.x * dpr, b.y * dpr);
      ctx.rotate(b.rot);
      ctx.scale(dpr * Math.max(0.2, k), dpr * Math.max(0.2, k));
      ctx.globalAlpha = Math.min(1, k * 2);
      ctx.fillStyle = b.color;
      ctx.strokeStyle = ink;
      ctx.lineWidth = 2;
      ctx.beginPath();
      if (b.shape === 0) ctx.arc(0, 0, b.r, 0, 6.3);
      else if (b.shape === 1) ctx.rect(-b.r, -b.r, b.r * 2, b.r * 2);
      else { ctx.moveTo(0, -b.r * 1.2); ctx.lineTo(b.r * 1.1, b.r); ctx.lineTo(-b.r * 1.1, b.r); ctx.closePath(); }
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
    this.raf = this.bits.length ? requestAnimationFrame(this.frame) : 0;
    if (!this.bits.length) ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  };

  ngOnDestroy() {
    cancelAnimationFrame(this.raf);
    clearInterval(this.partyTimer);
    this.off.forEach((f) => f());
  }
}
