import { Component, computed, input } from '@angular/core';

/** Headline whose letters drop in one by one and wobble when you hover them. */
@Component({
  selector: 'app-wavy',
  template: `
    @for (w of words(); track $index) {
      <span class="w">@for (c of w.chars; track $index) {<span class="c" [style.--n]="w.at + $index">{{ c }}</span>}</span>
      @if (!$last) { <span class="sp">{{ ' ' }}</span> }
    }
  `,
  styles: [`:host { display: inline; }`],
})
export class Wavy {
  readonly text = input.required<string>();
  protected readonly words = computed(() => {
    let at = 0;
    return this.text().split(' ').map((w) => {
      const chars = [...w];
      const out = { chars, at };
      at += chars.length + 1;
      return out;
    });
  });
}
