// Checks that docs/playground.wasm trains the same weights as the native build, and that the figures on the page have
// something to show.
//
//     node docs/source/playground/check.mjs [file.wasm]

import { readFileSync } from 'node:fs';

const file = process.argv[2] ?? new URL('../../playground.wasm', import.meta.url);
const { instance: { exports: wasm } } = await WebAssembly.instantiate(readFileSync(file));
const sample = JSON.parse(readFileSync(new URL('sample.json', import.meta.url)));

for (const [law, expected] of [[0, '68a13a73b9f2f741'], [1, 'aaa5b4e4b37b4130']]) {
  // The address comes first: asking for it can move the memory.
  const labels = wasm.labels();
  new Float32Array(wasm.memory.buffer, labels, sample.length).set(sample);
  const outcome = wasm.train(sample.length / 3, law);
  const [at, length] = [wasm.bytes(), wasm.bytes_len()];
  const checksum = new DataView(wasm.memory.buffer, at, length).getBigUint64(40, true);
  const actual = checksum.toString(16).padStart(16, '0');
  if (outcome !== 0 || actual !== expected) {
    throw new Error(`law ${law}: outcome ${outcome}, checksum ${actual}, expected ${expected}`);
  }
  console.log(`law ${law}: ${length} bytes, checksum ${actual}`);
}

const floats = (at, length) => [...new Float32Array(wasm.memory.buffer, at, length)];
function expect(what, found, right) {
  if (!right) throw new Error(`${what}: ${found}`);
  console.log(`${what}: ${found}`);
}

// An hour on the plate: worms that have found food in salt are there, the others aren't.
for (const starved of [0, 1]) {
  wasm.dish_start(7, 14);
  let last;
  for (let step = 0; step < 720; step++) last = wasm.dish_crawl(starved);
  const near = floats(last, 14 * 6).filter((salt, i) => i % 6 === 2 && salt > 50).length;
  expect(`${starved ? 'starved' : 'fed'} worms in the salt, of 14`, near, starved ? near === 0 : near > 11);
}

// A minute with a shove every two seconds. The network and its teacher keep the pole up, the obvious rule doesn't.
for (const [who, name] of ['network', 'planner', 'if'].entries()) {
  wasm.pole_start(1);
  let step = 0, up = 1;
  for (; up && step < 3000; step++) {
    if (step % 100 === 60) wasm.pole_shove(step % 200 === 60 ? 50 : -50);
    up = floats(wasm.pole_step(who), 6)[5];
  }
  expect(`the ${name} keeps the pole up for seconds`, step / 50, who === 2 ? step < 500 : step === 3000);
}

// A cold crystal and a hot one.
for (const heat of [0.6, 2.2]) {
  const atoms = wasm.crystal_start(7, 0.6);
  wasm.crystal_run(1500, heat);
  const at = wasm.crystal_look(0, atoms);
  const share = new Uint8Array(wasm.memory.buffer, at, atoms).reduce((sum, solid) => sum + solid, 0) / atoms;
  expect(`atoms in the crystal at ${heat}`, share.toFixed(2), heat < 1 ? share > 0.7 : share < 0.1);
}

// Two signs, drawn once each, and one of them again with another size and at another place.
const draw = points => {
  const ink = wasm.signs_ink();
  new Float32Array(wasm.memory.buffer, ink, 3 * points.length).set(points.flat());
  return points.length;
};
const square = [[0.2, 0.2, 1], [0.8, 0.2, 0], [0.8, 0.8, 0], [0.2, 0.8, 0], [0.2, 0.2, 0]];
const cross = [[0.2, 0.2, 1], [0.8, 0.8, 0], [0.8, 0.2, 1], [0.2, 0.8, 0]];
wasm.signs_keep(draw(square), 0);
wasm.signs_keep(draw(cross), 1);
if (!wasm.signs_learn()) throw new Error('two signs that differ were refused');
wasm.signs_look(draw(square.map(([x, y, down]) => [0.1 + x / 3, 0.5 + y / 3, down])));
const likely = floats(wasm.signs_read(), 3);
expect('a small square is the first sign', likely.map(value => value.toFixed(2)), likely[0] > 0.7 && likely[1] < 0.3);
