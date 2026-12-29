// ---- figures that move. Each runs an example of the repository, compiled to WebAssembly: what moves and what decides comes
// from there, this only draws it. The markup is in live.html.
const still = matchMedia('(prefers-reduced-motion: reduce)');
let compiled;
const program = () => compiled ??= fetch('playground.wasm').then(reply => {
  if (!reply.ok) throw new Error(reply.status);
  return reply.arrayBuffer();
}).then(bytes => WebAssembly.compile(bytes)).catch(problem => { compiled = null; throw problem; });
// A program of its own for everyone who asks, so that two figures never share their memory.
const instance = async () => (await WebAssembly.instantiate(await program())).exports;
// The address comes first, because asking for it can move the memory.
const floats = (wasm, at, length) => new Float32Array(wasm.memory.buffer, at, length);
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const count = (n, one) => `${n} ${one}${n === 1 ? '' : 's'}`;
const took = ms => ms < 1e-3 ? Math.max(1, Math.round(ms * 1e6)) + ' ns' : ms < 1 ? Math.round(ms * 1e3) + ' µs' : ms < 10 ? ms.toFixed(1) + ' ms' : Math.round(ms) + ' ms';
const figures = {};

function bringToLife(root) {
  const find = name => root.querySelector(`[data-is="${name}"]`);
  const canvases = [...root.querySelectorAll('canvas')], [canvas] = canvases, pens = canvases.map(c => c.getContext('2d'));
  let figure, seen = false, running = !still.matches, asked = false, last = 0;
  const kit = {root, find, canvas, redraw: () => ask(), chosen: () => Number(root.querySelector(':checked')?.value)};

  // A canvas can't read `var()`, so these colours take the way through its own style.
  const colours = () => {
    const style = getComputedStyle(canvas);
    return {ink: style.color, paper: style.backgroundColor, soft: style.outlineColor, thread: style.borderTopColor, line: style.borderBottomColor};
  };
  const paint = () => canvases.forEach((surface, i) => {
    const {width, height} = surface.getBoundingClientRect(), sharp = Math.min(devicePixelRatio || 1, 2);
    if (!width) return;
    const [w, h] = [Math.round(width * sharp), Math.round(height * sharp)];
    if (surface.width !== w || surface.height !== h) [surface.width, surface.height] = [w, h];
    pens[i].setTransform(sharp, 0, 0, sharp, 0, 0);
    pens[i].clearRect(0, 0, width, height);
    pens[i].lineCap = pens[i].lineJoin = 'round';
    figure.draw[i](pens[i], width, height, colours());
  });
  const frame = now => {
    asked = false;
    if (!seen || !figure) return;
    if (running) figure.live(clamp((now - last) / 1000, 0, .06));
    last = now;
    paint();
    if (running && figure.live !== idle) ask();
  };
  const ask = () => { if (!asked) { asked = true; requestAnimationFrame(frame); } };
  const pause = find('pause');
  const say = () => { if (pause) pause.textContent = running ? 'Pause' : 'Let it run'; };
  pause?.addEventListener('click', () => { running = !running; say(); ask(); });
  say();

  // It starts when somebody comes near and rests when nobody looks.
  let started = false;
  new IntersectionObserver(async ([entry]) => {
    seen = entry.isIntersecting;
    if (seen && !started) {
      started = true;
      try { figure = figures[root.dataset.live]({...kit, wasm: await instance()}); } catch (problem) {
        console.error(problem);
        started = false;
        const words = find('say') ?? find('call');
        words.textContent = 'The program didn\'t load. It needs a browser with WebAssembly; reloading the page may help too.';
        return;
      }
      document.fonts.load('italic 20px "EB Garamond"').then(ask);
      new ResizeObserver(ask).observe(canvas);
      matchMedia('(prefers-color-scheme: dark)').addEventListener('change', ask);
      new MutationObserver(ask).observe(document.documentElement, {attributeFilter: ['data-theme']});
    }
    if (seen) ask();
  }, {rootMargin: '160px'}).observe(root);
}
const idle = () => {};

// Where a pointer is on a canvas, in its own pixels.
const spotOf = (canvas, event) => {
  const box = canvas.getBoundingClientRect();
  return [event.clientX - box.left, event.clientY - box.top];
};
const text = (pen, words, x, y, size = 19) => {
  pen.font = `italic 400 ${size}px "EB Garamond", serif`;
  pen.fillText(words, x, y);
};
// Lines under 45 degrees, the way an engraver makes something grey.
function hatch(pen, x, y, width, height, gap) {
  pen.beginPath();
  for (let at = -height; at < width; at += gap) { pen.moveTo(x + at, y + height); pen.lineTo(x + at + height, y); }
  pen.stroke();
}
// Dots the way an engraver sets them: one somewhere in every cell of a grid, so there are no rows and no holes.
function stipple(side) {
  let seed = 7;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  return Array.from({length: side * side}, (_, i) => [(i % side + random()) / side, (Math.floor(i / side) + random()) / side, random()]);
}

// ---- worms on a plate
figures.worm = ({wasm, find, canvas, root, redraw, chosen}) => {
  // How many steps of five seconds pass in one, and how long the worms are drawn, in millimetres. A real one measures 1.
  const WORMS = 14, SPEED = 12, BODY = 9, TAIL = 160, plate = wasm.dish_radius();
  const grains = stipple(120).map(([x, y, rank]) => [(2 * x - 1) * plate, (2 * y - 1) * plate, rank]).filter(([x, y]) => Math.hypot(x, y) < plate - 1.2);
  let worms, steps, part, plates = 7, salt, crumbs, drag = false, shown = 0, scale = 1, middle = [0, 0];
  const sand = document.createElement('canvas');

  const read = () => {
    const at = wasm.dish_crumbs(), size = wasm.dish_crumbs_len(), all = [...floats(wasm, at, size)];
    crumbs = Array.from({length: size / 3}, (_, i) => all.slice(3 * i, 3 * i + 3));
    salt = [wasm.dish_salt_x(), wasm.dish_salt_y()];
  };
  const crawl = () => {
    const report = floats(wasm, wasm.dish_crawl(chosen() === 1), WORMS * 6);
    worms.forEach((worm, i) => {
      const [x, y, tasted, change, touched, turned] = report.subarray(6 * i, 6 * i + 6), before = worm.way.at(-1);
      Object.assign(worm, {tasted, change, touched, turned, moved: !before || Math.hypot(x - before[0], y - before[1]) > .01});
      if (worm.moved) worm.way.push([x, y]);
      if (!before) worm.way.push([x, y]);
      if (worm.way.length > (i ? 2 : TAIL)) worm.way.shift();
    });
    steps++;
  };
  const stroll = (time, pieces = 1) => {
    for (let i = 0; i < pieces; i++) {
      part += time / pieces;
      while (part >= 1) { part--; crawl(); }
      worms.forEach(follow);
    }
  };
  const start = () => {
    wasm.dish_start(plates, WORMS);
    worms = Array.from({length: WORMS}, () => ({way: []}));
    [steps, part] = [0, 0];
    read(); crawl(); crawl();
    for (let i = 0; i < 24; i++) stroll(1, 5);
  };
  const report = () => {
    const near = worms.filter(worm => wasm.dish_salt_at(...worm.way.at(-1)) > 50).length;
    const {tasted, change, touched, turned} = worms[0], name = chosen() ? 'turn_when_starved' : 'turn_when_fed';
    find('near').textContent = `${near} of ${WORMS}`;
    find('time').textContent = Math.round(steps / 12) + ' min';
    find('call').innerHTML = `${name}(Sensed { salt: ${tasted.toFixed(1)}, change: ${change.toFixed(2)}, touched: ${!!touched} })\n<span class="c">// ${!!turned}, the golden worm ${turned ? 'turns around' : 'goes on'}</span>`;
  };
  // The nose goes where the program says, and every joint follows the one before it.
  const JOINTS = 18, LINK = BODY / JOINTS;
  const nose = worm => {
    const [from, to] = worm.way.slice(-2), share = worm.moved ? part : 1;
    return [from[0] + (to[0] - from[0]) * share, from[1] + (to[1] - from[1]) * share];
  };
  function follow(worm) {
    const at = nose(worm);
    worm.joints ??= Array.from({length: JOINTS + 1}, (_, k) => [at[0] - k * LINK, at[1]]);
    worm.joints[0] = at;
    for (let k = 1; k <= JOINTS; k++) {
      const [ahead, joint] = [worm.joints[k - 1], worm.joints[k]], gap = Math.hypot(ahead[0] - joint[0], ahead[1] - joint[1]) || 1;
      worm.joints[k] = joint.map((value, axis) => ahead[axis] + (value - ahead[axis]) * LINK / gap);
    }
  }
  // With the wriggle that a worm has.
  const body = worm => worm.joints.map((point, k, all) => {
    const [a, b] = [all[Math.max(0, k - 1)], all[Math.min(JOINTS, k + 1)]], long = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    const sway = .5 * Math.sin(k * .72 + (steps + part) * 1.5) * Math.min(1, k / 5);
    return [point[0] - (b[1] - a[1]) / long * sway, point[1] + (b[0] - a[0]) / long * sway];
  });

  start();
  // Whoever doesn't want things to move finds the worms where they are after half an hour.
  if (still.matches) for (let i = 0; i < 360; i++) stroll(1, 5);
  report();

  const draw = (pen, width, height, {ink, paper, soft, thread}) => {
    scale = Math.min(width, height) / 2 / (plate + 1.5);
    middle = [width / 2, height / 2];
    pen.translate(...middle);
    pen.scale(scale, scale);
    const px = 1 / scale;
    // The more salt, the more dots. They only move with the salt, so they are drawn once and kept.
    const key = [salt, width, height, ink].join();
    if (sand.key !== key) {
      const {a: sharp} = pen.getTransform(), dots = sand.getContext('2d');
      [sand.width, sand.height, sand.key] = [width * sharp * px, height * sharp * px, key];
      const zoom = sand.width / width;
      dots.scale(zoom, zoom);
      dots.fillStyle = ink;
      for (const [x, y, rank] of grains) {
        const share = wasm.dish_salt_at(x, y) / 100;
        if (share < .012 || rank > share * .85) continue;
        dots.beginPath(); dots.arc(middle[0] + x * scale, middle[1] + y * scale, .72, 0, 7); dots.fill();
      }
    }
    pen.drawImage(sand, -middle[0] * px, -middle[1] * px, width * px, height * px);
    const spot = salt, ring = 12 * px, arm = 5 * px;
    pen.strokeStyle = ink; pen.lineWidth = 1.5 * px; pen.fillStyle = paper;
    pen.beginPath(); pen.arc(...spot, drag ? ring * 1.25 : ring, 0, 7); pen.fill(); pen.stroke();
    pen.beginPath(); pen.moveTo(spot[0] - arm, spot[1]); pen.lineTo(spot[0] + arm, spot[1]); pen.moveTo(spot[0], spot[1] - arm); pen.lineTo(spot[0], spot[1] + arm); pen.stroke();
    pen.strokeStyle = ink;
    pen.lineWidth = 1.6 * px;
    pen.beginPath(); pen.arc(0, 0, plate + .9, 0, 7); pen.stroke();
    pen.lineWidth = .7 * px;
    pen.beginPath(); pen.arc(0, 0, plate - .1, 0, 7); pen.stroke();

    for (const [x, y, size] of crumbs) {
      pen.save();
      pen.beginPath(); pen.arc(x, y, size, 0, 7);
      pen.fillStyle = paper; pen.fill();
      pen.clip();
      pen.strokeStyle = ink; pen.lineWidth = .7 * px;
      hatch(pen, x - size, y - size * .1, 2 * size, 1.3 * size, Math.max(.8, 4 * px));
      pen.restore();
      pen.strokeStyle = ink; pen.lineWidth = 1.4 * px;
      pen.beginPath(); pen.arc(x, y, size, 0, 7); pen.stroke();
    }

    // Where the golden one has been.
    pen.strokeStyle = thread; pen.lineWidth = 1.4 * px;
    const {way} = worms[0];
    for (let from = 0; from < way.length - 2; from += 16) {
      pen.globalAlpha = .15 + from / way.length * .85;
      pen.beginPath();
      way.slice(from, from + 17).forEach((point, i) => pen[i ? 'lineTo' : 'moveTo'](...point));
      pen.stroke();
    }
    pen.globalAlpha = 1;
    const thick = Math.max(.72, 2.8 * px);
    worms.map((worm, i) => [worm, i]).reverse().forEach(([worm, i]) => {
      const points = body(worm);
      const wide = thick * (i ? 1 : 1.5);
      // A thin line of paper keeps it apart from what is below.
      pen.strokeStyle = paper; pen.lineWidth = wide + 2.2 * px;
      pen.beginPath(); points.forEach((point, k) => pen[k ? 'lineTo' : 'moveTo'](...point)); pen.stroke();
      pen.strokeStyle = i ? ink : thread;
      for (let k = JOINTS; k > 0; k--) {
        pen.lineWidth = wide * Math.min(1, .3 + (JOINTS - k) / 11, .6 + k / 6);
        pen.beginPath(); pen.moveTo(...points[k]); pen.lineTo(...points[k - 1]); pen.stroke();
      }
    });

    pen.setTransform(pen.getTransform().a / scale, 0, 0, pen.getTransform().d / scale, 0, 0);
    const [x, y] = [middle[0] + salt[0] * scale, middle[1] + salt[1] * scale];
    const right = x < width - 90;
    pen.textAlign = right ? 'left' : 'right';
    pen.strokeStyle = paper; pen.lineWidth = 6;
    pen.font = 'italic 400 21px "EB Garamond", serif';
    pen.strokeText('salt', x + (right ? 20 : -20), y + 6);
    pen.fillStyle = ink;
    text(pen, 'salt', x + (right ? 20 : -20), y + 6, 21);
  };

  const place = event => spotOf(canvas, event).map((value, axis) => (value - middle[axis]) / scale);
  const put = ([x, y]) => {
    const far = Math.max(1, Math.hypot(x, y) / (plate - 5));
    wasm.dish_put_salt(x / far, y / far);
    read(); redraw();
  };
  const touch = (x, y) => {
    if (Math.hypot(x, y) > plate - 1) return;
    wasm.dish_touch(x, y, 3.6);
    read(); redraw();
  };
  const onSalt = event => Math.hypot(...place(event).map((value, axis) => value - salt[axis])) * scale < 30;
  // A finger on the salt drags it. Anywhere else it may want to scroll the page.
  canvas.addEventListener('touchstart', event => { if (onSalt(event.touches[0])) event.preventDefault(); }, {passive: false});
  let dragged = false;
  canvas.addEventListener('pointerdown', event => {
    dragged = false;
    if (event.button || !onSalt(event)) return;
    drag = true;
    canvas.setPointerCapture(event.pointerId);
    redraw();
  });
  canvas.addEventListener('pointermove', event => {
    canvas.style.cursor = drag ? 'grabbing' : onSalt(event) ? 'grab' : 'crosshair';
    if (drag) { dragged = true; put(place(event)); }
  });
  const drop = () => { drag = false; redraw(); };
  canvas.addEventListener('pointerup', event => {
    // A touch on the salt never becomes a click, so it ends here.
    if (drag) dragged = true;
    drop();
  });
  canvas.addEventListener('pointercancel', drop);
  canvas.addEventListener('click', event => { if (!dragged && !onSalt(event)) touch(...place(event)); });
  canvas.addEventListener('keydown', event => {
    const step = {ArrowLeft: [-3, 0], ArrowRight: [3, 0], ArrowUp: [0, -3], ArrowDown: [0, 3]}[event.key];
    if (step) put(salt.map((value, axis) => value + step[axis]));
    else if (event.key === 'Enter' || event.key === ' ') {
      const [a, b] = worms[0].way.slice(-2), long = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      touch(...[0, 1].map(axis => b[axis] + (b[axis] - a[axis]) / long * 6));
    } else return;
    event.preventDefault();
  });
  root.addEventListener('change', () => { report(); redraw(); });
  find('again').addEventListener('click', () => { plates++; start(); report(); redraw(); });

  return {
    live(seconds) {
      stroll(seconds * SPEED);
      if ((shown += seconds) > .34) { shown = 0; report(); }
    },
    draw: [draw],
  };
};

// ---- a pole on a cart
figures.pole = ({wasm, find, canvas, root, redraw, chosen}) => {
  const track = wasm.pole_track(), rate = wasm.pole_rate(), limit = wasm.pole_fallen(), SHOVE = 50, STRIP = 260;
  let cart, before, late, steps, shoves, puff, fallen, history = [];
  const costs = [];
  const step = () => {
    const [position, speed, lean, falling, right, up] = floats(wasm, wasm.pole_step(chosen()), 6);
    before = cart;
    cart = {position, speed, lean, falling, right, up};
    history.push(right);
    if (history.length > STRIP) history.shift();
    steps++;
  };
  const start = () => {
    wasm.pole_start(1);
    cart = before = {position: 0, speed: 0, lean: 1, falling: 0, right: 1, up: 1};
    [late, steps, shoves, puff, fallen] = [0, 0, 0, null, 0];
  };
  const shove = way => {
    if (fallen) return;
    wasm.pole_shove(way * SHOVE);
    shoves++;
    puff = {way, age: 0};
    redraw();
  };
  const cost = () => {
    const who = chosen();
    if (costs[who]) return;
    const calls = who === 1 ? 100 : 5e4;
    // The browser makes a program faster while it runs.
    for (let i = 0; i < 4; i++) wasm.pole_decide_repeatedly(who, calls);
    const from = performance.now();
    wasm.pole_decide_repeatedly(who, calls);
    costs[who] = Math.max(performance.now() - from, .02) / calls;
  };
  const WORDS = [
    'It has watched its teacher decide 3,607 times. That fits into 436 bytes. Give it a shove.',
    'This one tries all 1,024 ways to push during the next 0.8 seconds, 50 times a second, and takes the best.',
    'If the pole leans right, push right. Everybody\'s first idea, and after one shove it\'s a matter of seconds.',
  ];
  const report = () => {
    const seconds = steps / rate, now = fallen ? `It fell after ${seconds.toFixed(1)} seconds.` : WORDS[chosen()];
    find('up').textContent = seconds.toFixed(0) + ' s';
    find('shoves').textContent = shoves;
    find('cost').textContent = took(costs[chosen()]);
    if (find('say').textContent !== now) find('say').textContent = now;
  };
  start(); cost(); report();
  if (still.matches) { shove(1); for (let i = 0; i < 12; i++) step(); }

  const draw = (pen, width, height, {ink, paper, soft, thread, line}) => {
    // All of the track if there is room, or a part of it that follows the cart.
    const unit = Math.max(width / (2 * track + .5), Math.min(150, height / 1.95)), ground = height - 74;
    const mix = (a, b) => a + (b - a) * clamp(late, 0, 1);
    const [position, lean] = [mix(before.position, cart.position), fallen ? cart.lean : mix(before.lean, cart.lean)];
    const room = Math.max(0, track + .25 - width / 2 / unit), eye = clamp(position, -room, room);
    const x = metres => width / 2 + (metres - eye) * unit;

    pen.strokeStyle = ink; pen.lineWidth = 1.5;
    pen.beginPath(); pen.moveTo(x(-track), ground); pen.lineTo(x(track), ground); pen.stroke();
    pen.lineWidth = .7; pen.strokeStyle = soft;
    pen.save(); pen.beginPath(); pen.rect(x(-track), ground, 2 * track * unit, 9); pen.clip();
    hatch(pen, x(-track), ground, 2 * track * unit, 9, 7);
    pen.restore();
    pen.strokeStyle = ink; pen.lineWidth = 1.5;
    for (const end of [-track, track]) { pen.beginPath(); pen.moveTo(x(end), ground - 26); pen.lineTo(x(end), ground + 9); pen.stroke(); }

    // As far as it may lean.
    const wide = .5 * unit, tall = .22 * unit, round = .085 * unit, top = ground - 2 * round - tall, pole = unit;
    const foot = [x(position), top];
    const angle = lean * Math.PI / 180, tip = [foot[0] + Math.sin(angle) * pole, foot[1] - Math.cos(angle) * pole];
    pen.strokeStyle = soft; pen.lineWidth = 1; pen.setLineDash([1, 6]);
    pen.beginPath(); pen.arc(...foot, pole + 12, -Math.PI / 2 - limit * Math.PI / 180, -Math.PI / 2 + limit * Math.PI / 180); pen.stroke();
    pen.setLineDash([]);

    // The cart, and wheels that turn as far as it rolls.
    pen.fillStyle = paper; pen.strokeStyle = ink; pen.lineWidth = 1.6;
    pen.beginPath(); pen.rect(foot[0] - wide / 2, top, wide, tall); pen.fill();
    pen.save(); pen.clip(); pen.lineWidth = .8;
    hatch(pen, foot[0] - wide / 2, top + tall * .42, wide, tall * .58, 4.5);
    pen.restore();
    pen.beginPath(); pen.rect(foot[0] - wide / 2, top, wide, tall); pen.stroke();
    for (const side of [-1, 1]) {
      const hub = [foot[0] + side * wide * .3, ground - round];
      pen.fillStyle = paper;
      pen.beginPath(); pen.arc(...hub, round, 0, 7); pen.fill(); pen.stroke();
      pen.lineWidth = .9;
      for (let k = 0; k < 3; k++) {
        const turn = position * unit / round + k * Math.PI / 3;
        pen.beginPath(); pen.moveTo(hub[0] - Math.cos(turn) * round, hub[1] - Math.sin(turn) * round); pen.lineTo(hub[0] + Math.cos(turn) * round, hub[1] + Math.sin(turn) * round); pen.stroke();
      }
      pen.lineWidth = 1.6;
    }
    pen.strokeStyle = ink; pen.lineWidth = Math.max(6, unit * .062);
    pen.beginPath(); pen.moveTo(...foot); pen.lineTo(...tip); pen.stroke();
    pen.strokeStyle = paper; pen.lineWidth = Math.max(1, unit * .012);
    pen.beginPath(); pen.moveTo(foot[0] + (tip[0] - foot[0]) * .12, foot[1] + (tip[1] - foot[1]) * .12); pen.lineTo(foot[0] + (tip[0] - foot[0]) * .96, foot[1] + (tip[1] - foot[1]) * .96); pen.stroke();
    pen.fillStyle = thread;
    pen.beginPath(); pen.arc(...foot, Math.max(4.5, unit * .045), 0, 7); pen.fill();

    // A shove, as a few quick strokes at the tip.
    if (puff) {
      pen.globalAlpha = clamp(1 - puff.age / .5, 0, 1);
      pen.strokeStyle = thread; pen.lineWidth = 2.4;
      for (const k of [-1, 0, 1]) {
        const from = tip[0] - puff.way * (14 + puff.age * 60 + Math.abs(k) * 5), y = tip[1] + 14 + k * 10;
        pen.beginPath(); pen.moveTo(from, y); pen.lineTo(from - puff.way * (26 - Math.abs(k) * 7), y); pen.stroke();
      }
      pen.globalAlpha = 1;
    }

    // Every decision leaves a stroke, up for right and down for left, like the drum in an old laboratory.
    const base = height - 26, gap = Math.max(2, Math.min(4, width / STRIP)), room2 = Math.floor(width / gap);
    pen.strokeStyle = line; pen.lineWidth = 1;
    pen.beginPath(); pen.moveTo(0, base); pen.lineTo(width, base); pen.stroke();
    pen.strokeStyle = ink; pen.lineWidth = 1.1;
    pen.beginPath();
    history.slice(-room2).forEach((right, i, all) => {
      const at = width - (all.length - i) * gap + gap / 2;
      pen.moveTo(at, base); pen.lineTo(at, base + (right ? -13 : 13));
    });
    pen.stroke();
  };

  canvas.addEventListener('click', event => {
    const [x] = spotOf(canvas, event), box = canvas.getBoundingClientRect();
    const unit = Math.max(box.width / (2 * track + .5), Math.min(150, box.height / 1.95)), room = Math.max(0, track + .25 - box.width / 2 / unit);
    shove(x < box.width / 2 + (cart.position - clamp(cart.position, -room, room)) * unit ? 1 : -1);
  });
  canvas.addEventListener('keydown', event => {
    const way = {ArrowLeft: -1, ArrowRight: 1}[event.key];
    if (way) { shove(way); event.preventDefault(); }
  });
  find('left').addEventListener('click', () => shove(-1));
  find('right').addEventListener('click', () => shove(1));
  root.addEventListener('change', () => { start(); cost(); report(); redraw(); });

  let told = 0;
  return {
    live(seconds) {
      if (puff && (puff.age += seconds) > .5) puff = null;
      if (fallen) {
        // It goes on falling, slowly enough to watch, and gets another chance.
        cart.lean += Math.sign(cart.lean) * seconds * (60 + 190 * fallen);
        cart.lean = clamp(cart.lean, -101, 101);
        if ((fallen += seconds) > 2) { start(); report(); }
        return;
      }
      late += seconds * rate;
      while (late >= 1 && !fallen) {
        late--; step();
        // It begins with a shove, so that there is something to see.
        if (steps === 60) shove(1);
        if (!cart.up) { fallen = .01; report(); }
      }
      if ((told += seconds) > .25) { told = 0; report(); }
    },
    draw: [draw],
  };
};

// ---- a crystal that melts
figures.crystal = ({wasm, find, canvas, redraw}) => {
  const slider = find('heat'), [COLD, HOT] = [+slider.min, +slider.max], COLDEST = .6;
  let atoms, places, ink = [], heat, share, trace, seed = 7, next = 0, speed = 4, said = '', molten = false, settled = 0;
  const start = () => {
    heat = COLDEST;
    slider.value = heat;
    slider.style.setProperty('--p', (heat - COLD) / (HOT - COLD));
    atoms = wasm.crystal_start(seed, heat);
    ink = new Float32Array(atoms).fill(1);
    for (let i = 0; i < 8; i++) { move(25); look(atoms, i ? .3 : 1); }
    trace = [[heat, share]];
    [molten, settled] = [false, 0];
  };
  const move = steps => { places = floats(wasm, wasm.crystal_run(steps, heat), 3 * atoms).slice(); };
  const look = (count, weight) => {
    const at = wasm.crystal_look(next, count), solid = new Uint8Array(wasm.memory.buffer, at, atoms);
    // A single look at a jittering atom is a guess. The drawing shows the last few.
    for (let i = next; i < next + count; i++) { const k = i % atoms; ink[k] += (solid[k] - ink[k]) * weight; }
    next = (next + count) % atoms;
    share = ink.reduce((sum, value) => sum + value, 0) / atoms;
  };
  const report = () => {
    find('now').textContent = heat.toFixed(2);
    find('share').textContent = Math.round(share * 100) + '%';
    molten ||= share < .12;
    const words = molten && heat < 1.1
      ? share < .35 ? 'Cold again, and still a liquid. A crystal has to start somewhere, and that can take a while.' : 'There it is. Some of the atoms have found their places again.'
      : share < .15 ? 'All of it has melted. Now cool it down and see whether it comes back.'
        : share < .6 ? 'It\'s coming apart. Watch where the rings show up first.'
          : heat > 1.15 ? 'Hot, but the neighbours still hold on to each other.' : 'Filled atoms belong to the crystal, rings don\'t. Turn up the heat.';
    if (words !== said) find('say').textContent = said = words;
  };
  start(); report();
  if (still.matches) redraw();

  // Atoms look alike, so each kind is drawn once: how far at the back it is, and how full.
  const DEPTHS = 9, LEVELS = 6, stamps = document.createElement('canvas');
  const cut = (radius, sharp, black, paper) => {
    const key = [radius, sharp, black].join(), cell = Math.ceil((radius * 1.12 + 3) * 2 * sharp);
    if (stamps.key === key) return cell;
    [stamps.width, stamps.height, stamps.key] = [cell * LEVELS, cell * DEPTHS, key];
    const pen = stamps.getContext('2d');
    for (let depth = 0; depth < DEPTHS; depth++) for (let level = 0; level < LEVELS; level++) {
      const share = depth / (DEPTHS - 1), r = radius * (.72 + .4 * share);
      pen.setTransform(sharp, 0, 0, sharp, (level + .5) * cell, (depth + .5) * cell);
      pen.globalAlpha = 1; pen.fillStyle = paper;
      pen.beginPath(); pen.arc(0, 0, r + 1, 0, 7); pen.fill();
      // Those at the back are paler.
      pen.globalAlpha = .28 + .72 * share; pen.strokeStyle = pen.fillStyle = black; pen.lineWidth = 1.3;
      pen.beginPath(); pen.arc(0, 0, r, 0, 7); pen.stroke();
      if (level) { pen.beginPath(); pen.arc(0, 0, r * Math.sqrt(level / (LEVELS - 1)), 0, 7); pen.fill(); }
    }
    return cell;
  };
  const draw = (pen, width, height, {ink: black, paper}) => {
    const size = Math.min(width, height), sharp = pen.getTransform().a, cell = cut(size * .031, sharp, black, paper), wide = cell / sharp;
    pen.save();
    pen.beginPath(); pen.rect(0, 0, size, size); pen.clip();
    const order = Array.from({length: atoms}, (_, i) => i).sort((a, b) => places[3 * a + 2] - places[3 * b + 2]);
    for (const i of order) {
      const [x, y, depth] = places.subarray(3 * i, 3 * i + 3), level = Math.round(clamp(ink[i] * 1.15, 0, 1) * (LEVELS - 1));
      const from = [level * cell, Math.round(depth * (DEPTHS - 1)) * cell, cell, cell];
      // An atom on the edge shows on both sides.
      for (const dx of x < .06 ? [0, 1] : x > .94 ? [0, -1] : [0]) for (const dy of y < .06 ? [0, 1] : y > .94 ? [0, -1] : [0])
        pen.drawImage(stamps, ...from, (x + dx) * size - wide / 2, (y + dy) * size - wide / 2, wide, wide);
    }
    pen.restore();
    pen.strokeStyle = black; pen.lineWidth = 1.5;
    pen.strokeRect(.75, .75, size - 1.5, size - 1.5);
  };
  // The slider is the axis of this curve: the dot is right above its knob.
  const curve = (pen, width, height, {thread, soft, line, paper, ink: black}) => {
    const at = ([warmth, solid]) => [11 + (warmth - COLD) / (HOT - COLD) * (width - 22), 8 + (1 - solid) * (height - 14)];
    pen.strokeStyle = line; pen.lineWidth = 1;
    for (const level of [0, 1]) { pen.beginPath(); pen.moveTo(0, at([COLD, level])[1]); pen.lineTo(width, at([COLD, level])[1]); pen.stroke(); }
    pen.fillStyle = soft; pen.textAlign = 'right';
    text(pen, 'all in the crystal', width, at([COLD, 1])[1] + 19, 17);
    pen.textAlign = 'left';
    text(pen, 'none', 0, at([COLD, 0])[1] - 7, 17);
    pen.strokeStyle = thread; pen.lineWidth = 2;
    pen.beginPath();
    trace.forEach((point, i) => pen[i ? 'lineTo' : 'moveTo'](...at(point)));
    pen.stroke();
    pen.fillStyle = thread;
    pen.beginPath(); pen.arc(...at(trace.at(-1)), 5, 0, 7); pen.fill();
  };
  slider.addEventListener('input', () => slider.style.setProperty('--p', (slider.value - COLD) / (HOT - COLD)));
  find('again').addEventListener('click', () => { seed++; start(); report(); redraw(); });

  let told = 0;
  return {
    live(seconds) {
      const from = performance.now(), gap = slider.value - heat;
      heat += clamp(gap, -.5 * seconds, .5 * seconds);
      move(speed);
      look(48, .22);
      // As many steps as this device can take without a stutter.
      const cost = performance.now() - from;
      speed = clamp(speed + (cost < 6 ? 1 : cost > 9 ? -1 : 0), 1, 10);
      // The curve begins when the atoms have found their pace.
      if ((settled += seconds) < 1.2 && Math.abs(gap) < .01) trace = [[heat, share]];
      const [warmth, solid] = trace.at(-1);
      if (Math.abs(heat - warmth) > .004 || Math.abs(share - solid) > .01) trace.push([heat, share]);
      if (trace.length > 900) trace.splice(0, 200);
      if ((told += seconds) > .2) { told = 0; report(); }
    },
    draw: [draw, curve],
  };
};

// ---- signs that visitors teach
figures.signs = ({wasm, find, canvas, redraw}) => {
  const turn = (x, y, by) => [.5 + x * Math.cos(by) - y * Math.sin(by), .5 + x * Math.sin(by) + y * Math.cos(by)];
  const line = (from, to, by = 0) => [from, to].map(([x, y], i) => [...turn(x, y, by), +!i]);
  const curve = (count, at, by = 0) => Array.from({length: count}, (_, i) => [...turn(...at(i / (count - 1)), by), +!i]);
  const SAMPLES = [
    ['ring', curve(30, t => [.26 * Math.sin(t * 6.1), -.3 * Math.cos(t * 6.1)]), curve(30, t => [-.31 * Math.sin(t * 6.4 + .5), -.25 * Math.cos(t * 6.4 + .5)], .3)],
    ['cross', [...line([-.25, -.28], [.27, .26]), ...line([.26, -.25], [-.24, .28])], [...line([-.3, -.2], [.28, .24], .1), ...line([.2, -.3], [-.22, .3], .1)]],
    ['wave', curve(30, t => [.7 * t - .35, .13 * Math.sin(t * 9.4)]), curve(30, t => [.64 * t - .32, -.17 * Math.sin(t * 8.6 + .3)], .12)],
  ];
  const MOST = 1900;
  let lessons, names, points = [], drawing = false, lifted = 0, likely = [0, 0, 0], pixels = null, taught = '', cost = 0, touched = false, clash = false;

  const send = list => { floats(wasm, wasm.signs_ink(), 3 * list.length).set(list.flat()); return list.length; };
  const keep = (list, sign) => { wasm.signs_keep(send(list), sign); lessons.push({list: list.map(point => [...point]), sign}); };
  const learn = () => {
    const from = performance.now();
    clash = lessons.length > 0 && !wasm.signs_learn();
    if (!lessons.length) wasm.signs_learn();
    cost = performance.now() - from;
  };
  const look = () => {
    if (!points.length) { likely = [0, 0, 0]; pixels = null; return; }
    pixels = floats(wasm, wasm.signs_look(send(points)), 64).slice();
    likely = lessons.length ? [...floats(wasm, wasm.signs_read(), 3)] : [0, 0, 0];
  };
  const forget = () => { while (lessons.length) { lessons.pop(); wasm.signs_forget(lessons.length); } };
  const begin = own => {
    lessons ??= [];
    forget();
    names = own ? ['first sign', 'second sign', 'third sign'] : SAMPLES.map(([name]) => name);
    if (!own) for (const k of [1, 2]) SAMPLES.forEach((sample, sign) => keep(sample[k], sign));
    learn();
  };

  // Every drawing of a sign on top of the others, all brought to one size as the network gets them.
  const sketch = sign => lessons.filter(lesson => lesson.sign === sign).map(({list}) => {
    const [xs, ys] = [0, 1].map(axis => list.map(point => point[axis]));
    const [left, right, top, bottom] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const scale = 40 / Math.max(right - left, bottom - top, .08);
    return `<path d="${list.map(([x, y, down], i) => `${down || !i ? 'M' : 'L'}${(30 + (x - (left + right) / 2) * scale).toFixed(1)} ${(30 + (y - (top + bottom) / 2) * scale).toFixed(1)}`).join('')}"/>`;
  }).join('');
  const slots = find('slots');
  slots.innerHTML = [0, 1, 2].map(sign => `<button type="button" data-sign="${sign}"><svg viewBox="0 0 60 60" aria-hidden="true"></svg><span class="bar"><i></i></span><span class="name"></span></button>`).join('');
  const best = () => likely.indexOf(Math.max(...likely)), sure = () => likely[best()] > .7;
  const report = () => {
    const known = names.filter((_, sign) => lessons.some(lesson => lesson.sign === sign)).length, top = Math.round(likely[best()] * 100);
    [...slots.children].forEach((slot, sign) => {
      const seen = lessons.filter(lesson => lesson.sign === sign).length;
      slot.querySelector('svg').innerHTML = sketch(sign);
      slot.querySelector('i').style.transform = `scaleX(${likely[sign].toFixed(3)})`;
      slot.querySelector('.name').textContent = names[sign];
      slot.classList.toggle('on', points.length > 0 && sure() && best() === sign);
      slot.classList.toggle('empty', !seen);
      slot.setAttribute('aria-label', `This is the ${names[sign]}. ${count(seen, 'drawing')} so far.`);
      slot.disabled = !points.length;
    });
    find('count').textContent = lessons.length;
    find('cost').textContent = lessons.length ? took(cost) : 'nothing yet';
    find('size').textContent = lessons.length ? wasm.signs_bytes().toLocaleString('en') + ' bytes' : 'none';
    find('clear').disabled = !points.length;
    find('undo').disabled = !lessons.length;
    const words = clash ? 'Two of the drawings contradict each other, so Nemalite keeps the old weights. Forget the last one.'
      : taught ? taught
        : !points.length ? (known ? (names[0] === 'ring' ? 'It knows a ring, a cross and a wave from two drawings each. Draw one of them.' : 'Draw one of your signs.') : 'It knows nothing now. Draw a sign and tap a box to say that it\'s this one.')
          : !known ? 'Tap a box to say that it\'s this one.'
            : sure() ? `That's the ${names[best()]}, it says, ${top}% sure. If it's wrong, tap the right box.`
              : likely[best()] > .3 ? `It isn't sure. The ${names[best()]}, perhaps? Tap the right box and it learns.`
                : 'None of the three, it says. Tap a box and it learns.';
    if (find('say').textContent !== words) find('say').textContent = words;
  };
  begin(false); report();

  const draw = (pen, width, height, {ink, paper, soft, thread, line: pale}) => {
    pen.strokeStyle = ink; pen.lineWidth = 1.5;
    pen.strokeRect(.75, .75, width - 1.5, height - 1.5);
    if (!points.length && !touched) {
      pen.fillStyle = soft; pen.textAlign = 'center';
      text(pen, 'draw here', width / 2, height / 2 + 8, 27);
    }
    pen.strokeStyle = ink; pen.lineWidth = Math.max(7, width * .024);
    pen.beginPath();
    points.forEach(([x, y, down], i) => { pen[down || !i ? 'moveTo' : 'lineTo'](x * width, y * height); if (down || !i) pen.lineTo(x * width + .1, y * height); });
    pen.stroke();
    // In the corner, all that the network gets to see.
    if (pixels) {
      const size = Math.max(54, width * .16), dot = size / 8, [left, top] = [width - size - 14, height - size - 14];
      pen.fillStyle = paper;
      pen.fillRect(left - 5, top - 5, size + 10, size + 10);
      pen.fillStyle = ink;
      pixels.forEach((value, i) => {
        if (value < .04) return;
        pen.beginPath(); pen.arc(left + (i % 8 + .5) * dot, top + (Math.floor(i / 8) + .5) * dot, dot * .56 * Math.sqrt(value), 0, 7); pen.fill();
      });
      pen.strokeStyle = pale; pen.lineWidth = 1;
      pen.strokeRect(left - 5, top - 5, size + 10, size + 10);
    }
  };

  const add = (event, down) => {
    const box = canvas.getBoundingClientRect(), [x, y] = spotOf(canvas, event), point = [clamp(x / box.width, 0, 1), clamp(y / box.height, 0, 1), +down], end = points.at(-1);
    if (!down && end && Math.hypot(point[0] - end[0], point[1] - end[1]) < .008 || points.length >= MOST) return;
    points.push(point);
  };
  canvas.addEventListener('pointerdown', event => {
    if (event.button) return;
    // After a second, the next stroke is a new sign.
    if (performance.now() - lifted > 1000) points = [];
    [drawing, touched, taught] = [true, true, ''];
    canvas.setPointerCapture(event.pointerId);
    add(event, true); look(); report(); redraw();
  });
  canvas.addEventListener('pointermove', event => {
    if (!drawing) return;
    for (const part of event.getCoalescedEvents?.() ?? [event]) add(part, false);
    look(); report(); redraw();
  });
  const lift = () => { if (drawing) { drawing = false; lifted = performance.now(); } };
  canvas.addEventListener('pointerup', lift);
  canvas.addEventListener('pointercancel', lift);
  slots.addEventListener('click', event => {
    const slot = event.target.closest('button');
    if (!slot || !points.length) return;
    const sign = +slot.dataset.sign, before = likely[sign];
    keep(points, sign); learn(); look();
    lifted = 0;
    taught = clash ? '' : before > .7 ? `Noted. That makes ${count(lessons.filter(lesson => lesson.sign === sign).length, 'drawing')} of the ${names[sign]}.` : `Learned in ${took(cost)}. Now it takes this for the ${names[sign]}, and what looks like it too. Draw another.`;
    report(); redraw();
  });
  const wipe = () => { points = []; taught = ''; look(); report(); redraw(); };
  find('clear').addEventListener('click', wipe);
  find('undo').addEventListener('click', () => { lessons.pop(); wasm.signs_forget(lessons.length); learn(); taught = ''; look(); report(); redraw(); });
  find('again').addEventListener('click', event => {
    const own = names[0] === 'ring';
    begin(own);
    event.currentTarget.textContent = own ? 'Bring back the ring' : 'Start from nothing';
    wipe();
  });
  return {live: idle, draw: [draw]};
};
document.querySelectorAll('.live').forEach(bringToLife);
