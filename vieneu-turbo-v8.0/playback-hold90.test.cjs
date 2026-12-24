'use strict';
/* Unit tests for the complete-sentence playback hold. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const code = fs.readFileSync(path.join(__dirname, 'playback72.js'), 'utf8');
const { PlaybackHold90, playbackDelay90 } = Function('SentencePlayback70', code + ';return {PlaybackHold90,playbackDelay90};')(class {});

// Simulated clock: parts finish at `ready` ms and last `audio` ms.
function simulate({ parts, ready, audio, stopAt = Infinity, decodeMS = 0 }) {
  let now = 0, next = 0, starts = 0;
  const timers = new Map(), played = [];
  const playback = { next: 0, sources: new Set(), context: { state: 'running', get currentTime() { return now / 1000; } },
    enqueue(samples, _at, gap) { const when = Math.max(now, this.next * 1000); const item = { id: samples.id, when }; played.push(item);
      this.sources.add({ stop() { assert.ok(now < when, 'never cuts off audio that is playing'); played.splice(played.indexOf(item), 1); }, disconnect() {} }); this.next = (when + samples.length / 48) / 1000 + gap; } };
  const hold = new PlaybackHold90({ playback, parts, startedAt: 0, now: () => now, onStart: () => starts++,
    later: (f, ms) => { timers.set(++next, { f, at: now + ms }); return next; }, cancel: id => timers.delete(id) });
  const until = end => { for (;;) { const due = [...timers].filter(([, t]) => t.at <= end).sort((a, b) => a[1].at - b[1].at)[0]; if (!due) break; timers.delete(due[0]); now = due[1].at; due[1].f(); } now = end; };
  for (let i = 0; i < parts.length; i++) {
    if (ready[i] > stopAt) { until(stopAt); hold.close(); break; }
    // The page is blocked while decoding: due timers fire only afterwards.
    until(ready[i] - decodeMS); now = ready[i]; hold.add({ id: i, length: audio[i] * 48 }, 0);
  }
  until(1e6);
  return { hold, played, starts, timers: timers.size };
}
const text = n => 'x'.repeat(n);

// Recorded long-caption timings: 31 then 123 characters.
for (const ready of [[1820, 8260], [740, 3260]]) {
  const run = simulate({ parts: [text(31), text(123)], ready, audio: [1920, 6720] });
  assert.equal(run.hold.silenceMS, 0);
  assert.ok(run.played[0].when > ready[0] && run.played[0].when < ready[1], 'starts before everything is finished');
  assert.deepEqual(run.played.map(x => x.id), [0, 1]);
  assert.equal(run.starts, 1);
}
// Decode blocks the page for its last 1.85 s; playback must still start before it ends.
const blocked = simulate({ parts: [text(45), text(175)], ready: [1820, 8870], audio: [1920, 6720], decodeMS: 1850 });
assert.equal(blocked.hold.silenceMS, 0);
assert.ok(blocked.played[0].when < 8300, `started at ${blocked.played[0].when}`);
assert.ok(blocked.played[1].when >= 8870);
// The next part lands early, after the start was scheduled: start then, once, in order.
const ahead = simulate({ parts: [text(45), text(175)], ready: [1820, 6000], audio: [1920, 6720], decodeMS: 500 });
assert.deepEqual(ahead.played.map(x => [x.id, x.when]), [[0, 6000], [1, 8070]]);
assert.equal(ahead.hold.silenceMS, 0);
// Fast enough already: no added wait.
const fast = simulate({ parts: [text(100), text(100)], ready: [500, 1000], audio: [6000, 6000] });
assert.equal(fast.played[0].when, 500);
assert.equal(fast.hold.heldMS, 0);
// Slower than real time over many parts: still in order and without a gap.
const slow = simulate({ parts: [50, 50, 50, 50].map(text), ready: [4000, 8000, 12000, 16000], audio: [3000, 3000, 3000, 3000] });
assert.equal(slow.hold.silenceMS, 0);
assert.deepEqual(slow.played.map(x => x.id), [0, 1, 2, 3]);
// The last part always releases, even when the estimate was far too long.
const early = simulate({ parts: [text(10), text(1000)], ready: [2000, 2500], audio: [500, 500] });
assert.equal(early.played[0].when, 2500);
// A part much slower than predicted leaves a gap, and it is measured.
const late = simulate({ parts: [text(50), text(50)], ready: [2000, 20000], audio: [3000, 3000] });
assert.ok(late.hold.silenceMS > 10000);
// Stop while holding: nothing plays later and no timer is left.
const stopped = simulate({ parts: [text(31), text(123)], ready: [1820, 8260], audio: [1920, 6720], stopAt: 3000 });
assert.equal(stopped.played.length, 0);
assert.equal(stopped.timers, 0);
// Nothing remaining, or no usable measurement: do not wait.
assert.equal(playbackDelay90({ elapsedMS: 1000, doneChars: 10, doneMS: 500, queuedMS: 500, remainingChars: [] }), 0);
assert.equal(playbackDelay90({ elapsedMS: 1000, doneChars: 10, doneMS: 0, queuedMS: 0, remainingChars: [10] }), 0);
console.log('PASS: playback hold');
