// SPDX-License-Identifier: Apache-2.0
const fs = require('fs');
const vm = require('vm');
const assert = require('assert/strict');
const path = require('path');
const root = path.resolve(__dirname, '..');
const context = {localStorage: {getItem: () => null}, window: {t: k => k}, console};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(root, 'omlx_web/static/js/dashboard.js'), 'utf8'), context);
const html = fs.readFileSync(path.join(root, 'omlx_web/templates/dashboard/_models.html'), 'utf8');
const nameHtml = fs.readFileSync(path.join(root, 'omlx_web/templates/dashboard/_manager_model_name.html'), 'utf8');

vm.runInContext(fs.readFileSync(path.join(root, 'omlx_web/static/js/active_models.js'), 'utf8'), context);
const app = context.dashboard();

const byName = ['Jundot/Qwen3.8-27B-oQ4e-mtp', 'KRLabsOrg/lettucedect-v2-qwen-2b', 'scottlowry/Ornith-1.5-35B-A3B-oQ6e-mtp']
    .map(display_name => ({display_name}))
    .sort((a, b) => app.managerSortName(a).localeCompare(app.managerSortName(b)))
    .map(m => app.managerSortName(m));
assert.deepEqual(byName, ['lettucedect-v2 2b', 'ornith-1.5 35b-a3b', 'qwen3.8 27b'], 'name sort follows the shown short name');
assert.ok(fs.readFileSync(path.join(root, 'omlx_web/static/js/dashboard.js'), 'utf8').includes('aVal = this.managerSortName(a);'),
    'the Model column sorts with managerSortName');
const models = [
    {name: 'chat', model_type: 'llm'},
    {name: 'chat-vision', model_type: 'vlm'},
    {name: 'embed', model_type: 'embedding'},
];

assert.ok(!app.managerTypeTabs.some(tab => tab.id === 'vlm'), 'no separate VLM tab');

const listExpr = html.match(/x-for="model in (sortedManagerModels\.filter\([^"]+\))"/)[1];
const names = tab => vm.runInNewContext(listExpr, {
    sortedManagerModels: models,
    managerTypeTab: tab,
    managerTypeMatches: app.managerTypeMatches.bind(app),
}).map(m => m.name);
assert.deepEqual(names('llm'), ['chat', 'chat-vision']);
assert.deepEqual(names('embedding'), ['embed']);
assert.deepEqual(names('all'), ['chat', 'chat-vision', 'embed']);

assert.ok(html.includes("{% include 'dashboard/_manager_model_name.html' %}"), 'rows render the fork name partial');
assert.ok(nameHtml.includes('x-text="info.shortName"') && nameHtml.includes("{% include 'dashboard/_model_logo.html' %}"),
    'rows show the vendor logo and the spoken short name');
assert.ok(nameHtml.includes('ActiveModels.precision(model.name)'), 'rows show the precision tag');

const row = html.split('<!-- Name -->')[1];
const [nameCol, rest] = row.split('<!-- Type -->');
const actionsCol = rest.split('<!-- Actions')[1];
assert.ok(!nameCol.includes('is_favorite'), 'the star left the name column');
assert.ok(actionsCol.indexOf("_manager_model_favorite.html") < actionsCol.indexOf('openModelSettingsFromManager'),
    'the star sits right before the settings button');
assert.ok(html.includes('<div class="w-24 text-center"></div>') && actionsCol.includes('min-width: 6rem'),
    'header and rows give the three action buttons the same 6rem');

const badge = nameHtml.match(/<template x-if="([^"]+)">\s*<span[^>]*>(?:(?!<\/span>)[\s\S])*Vision<\/span>/);
assert.ok(badge, 'vision-capable models carry a Vision badge');
assert.equal(vm.runInNewContext(badge[1], {model: models[1]}), true);
assert.equal(vm.runInNewContext(badge[1], {model: models[0]}), false);

const typeExpr = html.match(/x-text="(model\.model_format === 'lora' \? 'lora' : [^"]+)"/)[1];
const typeOf = modelType => vm.runInNewContext(typeExpr, {
    model: {name: 'x'},
    managerModelInfo: () => ({model_type: modelType}),
});
assert.equal(typeOf('vlm'), 'llm');
assert.equal(typeOf('embedding'), 'embedding');
const read = f => fs.readFileSync(path.join(root, 'omlx_web', f), 'utf8');
const toggles = read('templates/dashboard/_manager_model_favorite.html');
const shown = info => Object.fromEntries([...toggles.matchAll(/<template x-if="([^"]+)">\s*<button\s+@click\.stop="updateModelSetting\(model\.name, '(\w+)'/g)]
    .map(([, expr, field]) => [field, Boolean(vm.runInNewContext(expr, {model: {name: 'x'}, managerModelInfo: () => info}))]));
assert.deepEqual(shown({model_type: 'vlm'}), {is_pinned: true, is_hidden: true, is_default: true, is_favorite: true});
assert.deepEqual(shown({model_type: 'embedding'}), {is_pinned: true, is_hidden: true, is_default: false, is_favorite: true},
    'only chat models can be the default');
assert.deepEqual(shown(undefined), {is_pinned: false, is_hidden: false, is_default: false, is_favorite: false},
    'LoRA rows have no toggles');

const css = read('static/css/fork.css');
const entry = css.match(/button\[\\@click\^="([^"]+)"\]/)[1];
assert.ok(read('templates/dashboard/_navbar.html').includes(`@click="${entry}`), 'fork.css still matches the Model Settings menu entry');
assert.ok(css.includes('[style*="min-width: 6rem"]') && css.includes(`[\\@click="toggleManagerSort('name')"]`)
    && html.includes(`@click="toggleManagerSort('name')"`), 'fork.css still matches the action column of rows and header');
console.log('PASS: one LLM tab holds vision models, marked with a Vision badge');
