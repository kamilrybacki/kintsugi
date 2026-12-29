// Draws the two pictures at the top of the README: the worm from the start page, learning.
//
//     node docs/source/banner.mjs <EB Garamond as .ttf or .woff> <fonttools> [Chrome]
//
// GitHub shows no scripts in pictures, so every thread gets a CSS animation with what the network said about its ticket at each
// checkpoint. The letters become outlines, because a picture can't load a typeface. `fonttools` is a Python with fontTools.
// With Chrome it also makes card.png, which chats and social networks show next to a link to the website.
import {execFileSync} from 'node:child_process';
import {mkdtempSync, readFileSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

const [font, python = 'python3', chrome] = process.argv.slice(2);
const here = new URL('.', import.meta.url);
const page = readFileSync(new URL('template.html', here), 'utf8');
const part = (from, to) => page.slice(page.indexOf(from), page.indexOf(to));
const checkpoints = JSON.parse(readFileSync(new URL('training.json', here), 'utf8'));
// The same code as on the page: the network, its teacher and the worm.
const {threads, probability, teacher, LENGTH} = new Function(
  `${part('const INPUTS', '// ---- the dial').split('// ---- end of the worm')[0]}; return {threads, probability, teacher, LENGTH};`)();

const outline = `
import json, sys
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
font = TTFont(sys.argv[1]); glyphs = font.getGlyphSet(); names = font.getBestCmap(); scale = 63 / font["head"].unitsPerEm
pen = SVGPathPen(glyphs, lambda number: f"{number:.1f}".rstrip("0").rstrip("."))
for row, line in enumerate(["Describe a function", "in plain words.", "Ship it as 436 bytes."]):
    x = 2
    for letter in line:
        glyph = glyphs[names[ord(letter)]]
        glyph.draw(TransformPen(pen, (scale, 0, 0, -scale, x, 200 + 72 * row)))
        x += glyph.width * scale
print(pen.getCommands())
`;
const words = execFileSync(python, ['-c', outline, font], {encoding: 'utf8'}).trim();

const SECONDS = 11, FIRST = .09, EACH = .062;
const steps = (checkpoints.checkpoints ?? checkpoints);
const patterns = new Map();
const lines = threads.map((thread, i) => {
  const home = steps.map(c => (probability(c.params, thread.ticket) > .5) === teacher(thread.ticket));
  const key = home.map(Number).join('');
  if (!patterns.has(key)) patterns.set(key, `p${patterns.size}`);
  const [c, s] = [Math.cos(thread.angle), Math.sin(thread.angle)].map(n => n * LENGTH / 2);
  const [x, y, turned] = thread.away.map(n => n.toFixed(0));
  return `<path class="${patterns.get(key)}${thread.row ? '' : ' cord'}" style="--a:translate(${x}px,${y}px)rotate(${turned}deg)" d="M${(thread.x - c).toFixed(1)} ${(thread.y - s).toFixed(1)}l${(2 * c).toFixed(1)} ${(2 * s).toFixed(1)}"/>`;
});
const frames = [...patterns].map(([key, name]) => {
  const state = home => home === '1' ? 'transform:none;opacity:1' : 'transform:var(--a);opacity:.38';
  let css = `0%{${state(key[0])}}`;
  for (let k = 1; k < key.length; k++) if (key[k] !== key[k - 1]) {
    const at = 100 * (FIRST + (k - 1) * EACH);
    css += `${at.toFixed(1)}%{${state(key[k - 1])};animation-timing-function:cubic-bezier(.3,.05,.15,1)}${(at + 7.5).toFixed(1)}%{${state(key[k])}}`;
  }
  return `@keyframes ${name}{${css}100%{${state(key.at(-1))}}}.${name}{animation:${name} ${SECONDS}s linear both}`;
}).join('');
const title = 'Describe a function in plain words. Ship it as 436 bytes.';
for (const [name, ink, mark] of [['light', '#000', '#b88a1e'], ['dark', '#fff', '#d8b04a']]) {
  writeFileSync(new URL(`../images/banner-${name}.svg`, here), `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 520" role="img" aria-label="${title}"><title>${title}</title><style>.w path{fill:none;stroke:${ink};stroke-width:4.8;stroke-linecap:round;transform-box:fill-box;transform-origin:center}.w .cord{stroke:${mark}}${frames}@media(prefers-reduced-motion:reduce){.w path{animation:none}}</style><path fill="${ink}" d="${words}"/><g class="w" transform="translate(985 260) scale(.525)">${lines.join('')}</g></svg>\n`);
}
if (chrome) {
  const page = join(mkdtempSync(join(tmpdir(), 'card-')), 'card.html');
  const picture = readFileSync(new URL('../images/banner-light.svg', here), 'utf8');
  writeFileSync(page, `<!DOCTYPE html><style>body{margin:0;height:630px;display:grid;place-items:center;background:#fff}svg{width:1080px}</style>${picture}`);
  execFileSync(chrome, ['--headless', '--no-sandbox', '--hide-scrollbars', '--force-prefers-reduced-motion', '--window-size=1200,630',
    `--screenshot=${fileURLToPath(new URL('../images/card.png', here))}`, page], {stdio: 'ignore'});
}
console.log(patterns.size, 'ways to learn a ticket');
