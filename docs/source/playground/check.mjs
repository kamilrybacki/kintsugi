// Checks that docs/playground.wasm trains the same weights as the native build.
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
