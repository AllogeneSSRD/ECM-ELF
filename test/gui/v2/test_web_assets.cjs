// Offline Edge tests for previews and generated asset inputs. One case per fresh directory.
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { parseArgs } = require('node:util');
const root = path.resolve(__dirname, '../../..');

async function icons(browser, out) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1080 } });
  const errors = [], network = [];
  page.on('pageerror', error => errors.push(String(error)));
  page.on('request', request => { if (/^https?:/.test(request.url())) network.push(request.url()); });
  await page.goto(pathToFileURL(path.join(root, 'docs/web/gui-v2-icons.html')).href);
  const source = fs.readFileSync(path.join(root, 'src/gui/v2/ui/icons.h'));
  const names = source.toString('utf8').match(/enum class Icon\s*\{([^}]+)\}/)[1].split(',').map(s => s.trim());
  const data = await page.locator('#icon-data').evaluate(e => JSON.parse(e.textContent));
  assert.deepEqual(data.map(i => i.name), names);
  assert.equal(names.length, 18);
  assert.equal(data.find(i => i.name === 'None').svg, '');
  assert.ok(data.filter(i => i.name !== 'None').every(i => i.svg.length));
  assert.equal(await page.locator('#source-sha').innerText(), createHash('sha256').update(source).digest('hex'));
  for (const name of names) {
    const button = page.locator(`[data-icon="${name}"]`);
    await button.click();
    assert.equal(await button.getAttribute('aria-pressed'), 'true');
    assert.equal(await page.locator('#identifier').innerText(), 'Icon::' + name);
    assert.equal(await page.locator('#code').inputValue(), 'Icon::' + name);
    assert.equal(await page.locator('#sizes .sample').count(), 5);
    assert.equal(await page.locator('#preview svg').count(), name === 'None' ? 0 : 1);
  }
  await page.locator('[data-group="操作"]').click();
  assert.deepEqual(await page.locator('.tile').evaluateAll(es => es.map(e => e.dataset.icon)), ['Play', 'Stop', 'Calculate']);
  await page.locator('[data-group="全部"]').click();
  await page.locator('#search').fill('paLETte');
  assert.equal(await page.locator('.tile').count(), 1);
  await page.locator('#search').fill('概率');
  assert.equal(await page.locator('.tile').getAttribute('data-icon'), 'Chart');
  await page.locator('#search').fill('no-such-icon');
  assert.equal(await page.locator('.tile').count(), 0);
  assert.equal(await page.locator('#empty').isVisible(), true);
  await page.locator('#search').fill('');
  await page.locator('[data-icon="Play"]').focus();
  await page.keyboard.press('Enter');
  assert.equal(await page.locator('#code').inputValue(), 'Icon::Play');
  // file:// or browser policy can block clipboard: selected text remains usable.
  await page.evaluate(() => {
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: undefined });
    document.execCommand = () => false;
  });
  await page.locator('#copy').click();
  assert.match(await page.locator('#status').innerText(), /Ctrl\+C/);
  assert.equal(await page.locator('#code').evaluate(e => e.value.slice(e.selectionStart, e.selectionEnd)), 'Icon::Play');
  await page.locator('[data-icon="Play"]').click();
  await page.screenshot({ path: path.join(out, 'desktop-dark.png'), fullPage: true });
  await page.locator('#theme').click();
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'light');
  await page.screenshot({ path: path.join(out, 'desktop-light.png'), fullPage: true });
  const widths = [];
  for (const width of [720, 390, 320]) {
    await page.setViewportSize({ width, height: 844 });
    widths.push(await page.evaluate(() => [innerWidth, document.documentElement.scrollWidth]));
    assert.ok(widths.at(-1)[1] <= width, JSON.stringify(widths));
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator('[data-icon="Pet"]').click();
  assert.equal(await page.locator('#identifier').innerText(), 'Icon::Pet');
  await page.screenshot({ path: path.join(out, 'mobile.png'), fullPage: true });
  assert.deepEqual(errors, []);
  assert.deepEqual(network, []);
  return { passed: true, icons: names.length - 1, none: true, selectedAll: true,
    keyboard: true, clipboardFallback: true, themes: 2, widths, errors, network };
}

async function preview(browser, out) {
  const errors = [];
  async function checkAtlas(url) {
    const size = await page.evaluate(src => new Promise(resolve => {
      const image = new Image();
      image.onload = () => resolve([image.naturalWidth, image.naturalHeight]);
      image.onerror = () => resolve([]);
      image.src = src;
    }), url);
    assert.deepEqual(size, [1792, 1736]);
  }
  async function selectMood(index) {
    const button = page.locator('[data-mood="' + index + '"]');
    await button.click();
    assert.equal(await button.getAttribute('aria-pressed'), 'true');
  }
  const page = await browser.newPage({ viewport: { width: 1440, height: 1060 } });
  page.on('pageerror', error => errors.push(String(error)));
  await page.goto(pathToFileURL(path.join(root, 'docs/web/ely-skins-20261022.html')).href);
  assert.equal(await page.locator('.card').count(), 3);
  assert.equal(await page.locator('[data-mood]').count(), 7);
  assert.equal(await page.locator('button[data-eyes]').count(), 2);
  assert.equal(await page.locator('body').getAttribute('data-eyes'), 'diamond');
  const atlasUrls = new Set();
  for (const mode of ['original', 'diamond']) {
    const button = page.locator('button[data-eyes="' + mode + '"]');
    await button.click();
    assert.equal(await button.getAttribute('aria-pressed'), 'true');
    assert.match(await page.locator('#variant-note').innerText(),mode==='diamond'?/仅 Web 演示，未接入程序/:/程序中已登记/);
    for (const card of await page.locator('.card').all()) {
      const sprite = card.locator('.sprite'), url = await sprite.getAttribute('data-' + mode);
      for (const layer of [sprite, card.locator('.eye-detail')]) {
        assert.equal(await layer.evaluate(n => n.style.backgroundImage), 'url("' + url + '")');
      }
      assert.equal(await card.locator('.atlas-link').getAttribute('href'), url);
      atlasUrls.add(new URL(url, page.url()).href);
    }
    for (let i = 0; i < 7; ++i) await selectMood(i);
  }
  assert.equal(atlasUrls.size, 6);
  for (const url of atlasUrls) await checkAtlas(url);
  await page.locator('#play').click();
  assert.equal(await page.locator('#play').getAttribute('aria-pressed'), 'false');
  for (let i = 0; i < 7; ++i) {
    await selectMood(i);
    const sprites = await page.locator('.sprite').evaluateAll(nodes =>
      nodes.map(n => ({ y: n.style.backgroundPositionY, h: n.style.height })));
    for (const sprite of sprites) assert.equal(parseFloat(sprite.y), i ? -i * parseFloat(sprite.h) : 0);
  }
  await page.locator('[data-mood="0"]').click();
  await page.locator('.gallery').screenshot({ path: path.join(out, 'three-skins.png') });
  await page.locator('.eye-detail').first().screenshot({ path: path.join(out, 'diamond-eye-detail.png') });
  await page.locator('button[data-eyes="original"]').click();
  await page.locator('.gallery').screenshot({ path: path.join(out, 'original-skins.png') });
  await page.locator('button[data-eyes="diamond"]').click();
  await page.screenshot({ path: path.join(out, 'desktop.png') });
  await page.locator('[data-mood="5"]').click();
  await page.locator('#theme').click();
  await page.locator('#bg').click();
  await page.locator('#scale').selectOption('1');
  assert.equal(await page.locator('.sprite').first().evaluate(n => n.style.width), '112px');
  await page.screenshot({ path: path.join(out, 'light-sleep-native-size.png') });
  await page.setViewportSize({ width: 390, height: 844 });
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
  await page.screenshot({ path: path.join(out, 'mobile.png'), fullPage: true });
  const urls = await page.locator('.sprite').evaluateAll(nodes =>
    nodes.map(n => getComputedStyle(n).backgroundImage.slice(5, -2)));
  for (const url of urls) await checkAtlas(url);
  assert.deepEqual(errors, []);
  return { passed: true, skins: 3, eye_versions: 2, atlas_files: atlasUrls.size, moods: 7,
    web_only_notice: true, eye_detail: true, play_pause: true, scales: true, light_dark: true,
    checkerboard: true, mobile_width: 390, consoleErrors: errors };
}

async function atlasPage(browser, html) {
  const page = await browser.newPage({ viewport: { width: 1792, height: 1736 }, deviceScaleFactor: 1 });
  await page.goto(pathToFileURL(html).href);
  const cells = page.locator('main > svg');
  const ids = await page.locator('[id]').evaluateAll(nodes => nodes.map(n => n.id));
  assert.equal(new Set(ids).size, ids.length, 'SVG clip IDs must be unique across atlas cells');
  return { page, cells, uniqueIds: ids.length };
}

async function checkBounds(cell, selector, count) {
  const bounds = await cell.evaluate((svg, selector) => {
    const box = svg.getBoundingClientRect();
    return [...svg.querySelectorAll(selector)].map(node => {
      const part = node.getBoundingClientRect();
      return [part.left - box.left, part.top - box.top, box.right - part.right, box.bottom - part.bottom];
    });
  }, selector);
  if (count) assert.equal(bounds.length, count);
  else assert.ok(bounds.length);
  for (const distances of bounds) assert.ok(distances.every(d => d >= 0), JSON.stringify(distances));
}

const sleepMarks = '[data-part="z1"],[data-part="z2"]';
const ornaments = '[data-part$="feather-mask"],[data-part$="white-crown"],[data-part$="beret"],[data-part$="rose-cluster"]';

async function petAtlas(browser, out, html) {
  const { cells, uniqueIds } = await atlasPage(browser, html);
  for (let frame = 0; frame < 8; ++frame) {
    const svg = cells.nth(40 + frame);
    assert.ok(await svg.evaluate(root => [...root.querySelectorAll('[clip-path]')].every(node => {
      const id = node.getAttribute('clip-path').match(/^url\(#(.+)\)$/)?.[1];
      return id && document.getElementById(id)?.ownerSVGElement === root;
    })), 'Clip masks must belong to this frame');
    await checkBounds(svg, sleepMarks, 2);
    await svg.screenshot({ omitBackground: true, path: path.join(out, 'doze-' + frame + '.png') });
  }
  return { passed: true, unique_clip_ids: uniqueIds, owning_svg_mask_frames: 8,
    complete_upstream_sleep_marks_per_frame: 2,
    limits: ['Cross-document screenshot bytes can vary with rounding. Native tile contamination has a separate test.'] };
}

async function skinAssets(browser, out, input) {
  const manifest = JSON.parse(fs.readFileSync(path.join(root, 'assets/gui_v2/skins/manifest.json'), 'utf8'));
  const hashes = new Set(), reports = [];
  for (const skin of manifest.skins) {
    const folder = path.join(input, skin.id);
    const png = fs.readFileSync(path.join(folder, skin.atlas));
    const meta = JSON.parse(fs.readFileSync(path.join(folder, skin.atlas.replace('.png', '.json')), 'utf8'));
    const hash = createHash('sha256').update(png).digest('hex');
    assert.equal(meta.png_sha256, hash);
    hashes.add(hash);
    assert.equal(png.readUInt32BE(16), 1792);
    assert.equal(png.readUInt32BE(20), 1736);
    assert.equal(png[25], 6);
    assert.equal(meta.english, skin.english);

    const { page, cells, uniqueIds } = await atlasPage(browser, path.join(folder, 'atlas.html'));
    assert.equal(await cells.count(), 56);
    assert.ok(await cells.evaluateAll(cells => cells.every(svg => [...svg.querySelectorAll('[fill]')].every(node => {
      const id = node.getAttribute('fill').match(/^url\(#(.+)\)$/)?.[1];
      return !id || document.getElementById(id)?.ownerSVGElement === svg;
    }))), 'Gradient definitions must belong to their own pose');
    for (let frame = 0; frame < 8; ++frame) {
      await checkBounds(cells.nth(40 + frame), sleepMarks, 2);
      await checkBounds(cells.nth(frame), ornaments);
    }
    for (const [mood, index] of [['calm', 0], ['doze', 40]]) {
      await cells.nth(index).screenshot({ path: path.join(out, skin.id + '-' + mood + '.png'), omitBackground: true });
    }
    reports.push({ skin: skin.id, english: skin.english, frames: 56, unique_ids: uniqueIds,
      sleep_marks_complete: true, accessories_complete: true, sha256: hash });
    await page.close();
  }
  assert.equal(hashes.size, 3);
  return { passed: true, skins: reports };
}

async function main() {
  const cases = new Map([
    ['icons', icons], ['skin-preview', preview], ['pet-atlas', petAtlas], ['skin-assets', skinAssets],
  ]);
  const { values } = parseArgs({ options: {
    case: { type: 'string' }, out: { type: 'string' }, input: { type: 'string' }, help: { type: 'boolean' },
  } });
  const usage = 'node test_web_assets.cjs --case <' + [...cases.keys()].join('|') + '> --out <new-directory>\n'
    + '  pet-atlas requires --input <atlas.html>, skin-assets requires --input <generated-skins-directory>';
  if (values.help) return console.log(usage);
  const run = cases.get(values.case);
  const needsInput = run === petAtlas || run === skinAssets;
  if (!run || !values.out || needsInput !== Boolean(values.input)) throw new Error(usage);
  const input = needsInput ? path.resolve(values.input) : undefined;
  const out = path.resolve(values.out);
  const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
  fs.mkdirSync(out);
  const browser = await chromium.launch({ channel: 'msedge', headless: true });
  try {
    const result = await run(browser, out, input);
    fs.writeFileSync(path.join(out, 'result.json'), JSON.stringify(result, null, 2));
    console.log(JSON.stringify(result));
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
