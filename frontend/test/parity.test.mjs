// The browser scorer must reproduce scikit-learn's probabilities on model/golden.json.
// Run with: node --test test/   (Node >= 22.18 strips TypeScript types natively)
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { LrModel } from '../src/app/core/lr-model.ts';

const read = (name) => JSON.parse(readFileSync(new URL(`../../model/${name}`, import.meta.url), 'utf8'));
const model = new LrModel(read('lr_model.json'));
const golden = read('golden.json');

for (const { text, p } of golden) {
  test(`matches sklearn: ${JSON.stringify(text.slice(0, 32))}`, () => {
    assert.ok(Math.abs(model.score(text).probability - p) < 1e-4);
  });
}

test('marks cover every word and keep original text offsets', () => {
  const text = 'Thanks for the thoughtful reply, friend!';
  const { marks } = model.score(text);
  for (const m of marks) assert.equal(text.slice(m.start, m.end), m.text);
  assert.deepEqual(marks.map((m) => m.text), ['Thanks', 'for', 'the', 'thoughtful', 'reply', 'friend']);
});

test('word weights add up to the logit minus the intercept', () => {
  const text = 'you are a worthless idiot';
  const r = model.score(text);
  const logit = Math.log(r.probability / (1 - r.probability));
  const sum = r.marks.reduce((s, m) => s + m.weight, 0);
  assert.ok(Math.abs(logit - model.spec.intercept - sum) < 1e-6);
});
