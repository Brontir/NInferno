// ninferno-ui's page: the plan helpers (the block between "// ---- plan helpers (tested) ----" and
// "// ---- end plan helpers ----" in src/ui/page.html) over synthetic ninferno-dry-plan/1 documents
// (round 2: states, the pick, codes), the page's English and Russian words for every code, and the
// whole page script parses.
// Usage: node test_page_plan.mjs [path/to/page.html]
import {readFileSync} from "node:fs";
import {fileURLToPath} from "node:url";
import {dirname, join} from "node:path";
import vm from "node:vm";
import assert from "node:assert/strict";

const page = process.argv[2] || join(dirname(fileURLToPath(import.meta.url)), "../../src/ui/page.html");
const html = readFileSync(page, "utf8");

// Every inline script of the page parses.
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
assert.ok(scripts.length >= 1, "the page has its script");
for (const body of scripts) new vm.Script(body, {filename: "page.html <script>"});

const BEGIN = "// ---- plan helpers (tested) ----", END = "// ---- end plan helpers ----";
const from = html.indexOf(BEGIN), to = html.indexOf(END);
assert.ok(from >= 0 && to > from, "the plan helpers block is marked in the page");
const NAMES = ["parseCtxText", "planTok", "ctxInput", "ctxNoteText", "planSpecOf", "planQuery", "catalogQuery", "planStateOf",
               "planRowOf", "launchContextOf", "reasonText", "unsupportedText", "cardGbOf", "cardGbText", "ruleText", "planRowState",
               "runGate", "rowEstimate", "choiceFor", "choiceRows", "quantChangeNotice", "busyGpuModels", "planMemory", "planSpecSummary", "specVariantsLine", "specBasisText", "launchSettingsOf", "actOptions", "actAskOf", "ACT_MODES", "artifactPlanQuery", "replayDiff", "nowLine", "nowHoldOf", "nowReasonText", "kvOptionsOf", "kvWhyText", "KV_CODECS", "KV_WHY_CODES",
               "gateTexts", "decidedOnText", "decidedChunkText", "decidedText", "bandText", "answerText", "qualityText", "GATE_CODES", "GATE_OPENS", "QUALITY_AUTHORITIES", "GEN_LABELS", "PREFILL_WHY",
               "REASON_CODES", "UNSUPPORTED_CODES", "RULE_TIERS", "SPEC_BASES", "picksFirst", "firstStartOf"];
NAMES.push("hostRamOf"); // #1373
NAMES.push("modelFamily", "pollDelay", "splitProjectors", "defaultQuantOf", "gatedOf", "fitWordOf"); // owner's review 08.12
const ctx = vm.createContext({});
vm.runInContext(html.slice(from, to) + `\n;globalThis.H = {${NAMES.join(", ")}};`, ctx);
const H = ctx.H;

// The page's words: the dictionary block (T, from "const T = {" to "const LANGS = ["), run alone.
const wFrom = html.indexOf("const T = {"), wTo = html.indexOf("const LANGS = [");
assert.ok(wFrom >= 0 && wTo > wFrom, "the words block is in the page");
const wctx = vm.createContext({});
vm.runInContext(html.slice(wFrom, wTo).replace("const T = {", "globalThis.T = {"), wctx);
const T = wctx.T;
const fill = (s, v) => s.replace(/\{(\w+)\}/g, (m, k) => v[k] ?? m);
const words = lang => (k, v) => {
  const s = T[lang][k] ?? T.en[k];
  assert.ok(typeof s === "string", `a word for ${k}`);
  return fill(s, v || {});
};
const EN = words("en"), RU = words("ru");
// Keys only: a test sees which text and with what.
const tr = (k, v) => v ? k + JSON.stringify(v) : k;
let checks = 0;
const plain = v => v === undefined ? v : JSON.parse(JSON.stringify(v));
const eq = (a, b, what) => { assert.deepEqual(plain(a), plain(b), what); checks++; };
const ok = (v, what) => { assert.ok(v, what); checks++; };
// A rendered text is whole: no {placeholder} left, no key in place of words, no letter x for ×.
const whole = (s, what) => {
  ok(typeof s === "string" && s.length > 0, what + ": not empty");
  ok(!/\{\w+\}/.test(s), what + ": no placeholder left: " + s);
  ok(!/\d x \d|\bauto x\b/.test(s), what + ": × not x: " + s);
};
const cyr = s => /[а-яё]/i.test(s);

// ---- picksFirst (#1393): a matched catalog pick the hub did not return leads the list ----
{
  const hub = [{id: "someone/Qwen-4B-GGUF", downloads: 900}, {id: "unsloth/Qwen3.8-27B-GGUF", downloads: 8e6}];
  const picks = [{name: "Qwen4 35B-A3B", repos: ["unsloth/Qwen4-35B-A3B-GGUF", "unsloth/Qwen4-35B-A3B-GGUF"]},
                 {name: "Qwen3.8 27B", repos: ["unsloth/Qwen3.8-27B-GGUF"]}];
  const list = H.picksFirst(hub, picks);
  eq(list.map(h => h.id), ["unsloth/Qwen4-35B-A3B-GGUF", "someone/Qwen-4B-GGUF", "unsloth/Qwen3.8-27B-GGUF"],
     "the missing pick first, once; a pick the hub returned keeps its place");
  eq([list[0].support, list[0].gguf, list[0].downloads], ["full", true, null], "a pick's row: supported, GGUF, no counts");
  eq(H.picksFirst(hub, undefined).length, 2, "no picks: the hub's list");
}

// ---- parseCtxText, ctxInput ----
eq(H.parseCtxText(""), 0, "empty is auto");
eq(H.parseCtxText("auto"), 0, "auto");
eq(H.parseCtxText(" Auto "), 0, "Auto with spaces");
eq(H.parseCtxText("авто"), 0, "Russian auto");
eq(H.parseCtxText("32k"), 32768, "32k");
eq(H.parseCtxText("128K"), 131072, "128K");
eq(H.parseCtxText("1M"), 1048576, "1M");
eq(H.parseCtxText("1.5k"), 1536, "1.5k");
eq(H.parseCtxText("32 768"), 32768, "grouped by a space");
eq(H.parseCtxText("32,768"), 32768, "grouped by a comma");
eq(H.parseCtxText("64к"), 65536, "Cyrillic k");
eq(H.parseCtxText("abc"), null, "not a context");
eq(H.parseCtxText("32kk"), null, "two units");
eq(H.parseCtxText("-5"), null, "negative");
eq(H.parseCtxText("99M"), null, "above the server's 16M");
// Typed context against a 262K model: above native is taken down and said, below 1K raised, nonsense refused.
eq(H.ctxInput("1M", 262144), {ctx: 262144, note: "max"}, "1M on a 262K model");
eq(H.ctxInput("100", 262144), {ctx: 1024, note: "min"}, "100 is raised to 1K");
eq(H.ctxInput("abc", 262144), {ctx: null, note: "bad"}, "nonsense");
eq(H.ctxInput("", 262144), {ctx: 0, note: ""}, "empty is Auto");
eq(H.ctxInput("128k", 262144), {ctx: 131072, note: ""}, "a plain value");
eq(H.ctxNoteText("max", 262144, tr), 'ctxMaxNote{"max":"256K"}', "the max note");
eq(H.ctxNoteText("min", 262144, tr), 'ctxMinNote{"min":"1K"}', "the min note");
eq(H.ctxNoteText("bad", 262144, tr), "ctxTypeBad", "the bad note");
eq(H.ctxNoteText("", 262144, tr), "", "no note");
eq(H.ctxNoteText("max", 262144, RU), "для этой модели максимум 256K: взято 256K", "RU max note");
eq(H.ctxNoteText("max", 262144, EN), "max 256K for this model: taken as 256K", "EN max note");
whole(H.ctxNoteText("min", 262144, RU), "RU min note");
whole(H.ctxNoteText("bad", 262144, RU), "RU bad note");

// ---- planTok, spec, queries ----
eq(H.planTok(32768), "32K", "32K");
eq(H.planTok(1048576), "1M", "1M");
eq(H.planTok(500), "500", "below 1K");
// The page sends auto; the server decides (no page-side plain verdict).
eq(H.planSpecOf("off"), "none", "off is none");
eq(H.planSpecOf("auto"), "auto", "auto stays auto");
eq(H.planSpecOf("dflash2"), "dflash2", "manual kind");
eq(H.planQuery({repo: "unsloth/Qwen3.6-27B-GGUF", hub: "huggingface", gpu: 1, ctx: 0, par: 2, kv: "auto", spec: "auto"}),
   "/api/plan?repo=unsloth%2FQwen3.6-27B-GGUF&hub=huggingface&gpu=1&ctx=auto&par=2&kv=auto&spec=auto", "auto context");
eq(H.planQuery({repo: "a/b", gpu: 0, quant: "UD-Q4_K_XL", ctx: 32768, par: 16, kv: "fp8", spec: "none", precision: "exact"}),
   "/api/plan?repo=a%2Fb&hub=huggingface&gpu=0&quant=UD-Q4_K_XL&ctx=32768&par=8&kv=fp8&spec=none&precision=exact",
   "explicit context, par clamped to 8, quant and precision");
eq(H.catalogQuery(1, 0, 4), "/api/catalog?gpu=1&ctx=auto&par=4", "catalog at the user's auto × 4");
eq(H.catalogQuery(0, 131072, 20), "/api/catalog?gpu=0&ctx=131072&par=8", "catalog at 128K × 8 (clamped)");

// ---- a synthetic round-2 document: a 24 GB card, Auto × 4 ----
const spec = {served: "mtp:3", backend: "mtp", depth: 3, basis: "own", depth_at_concurrency: 2};
const chosen = {context: 49152, kv_tokens: 200000, survival: false, needed_bytes: 6e9,
                bytes: {kv: 4e9, states: 5e8, rings: 1e8, workspace: 3e8, graphs: 3.2e7, fixed: 0, total: 4.932e9}};
const plan = o => ({planned: true, fits: true, kv_dtype: "int8", context: 49152, pool_contexts: 4.1, private_contexts: true,
  description: "48K x 4", weights_bytes: 16e9, free_bytes: 23e9, free_after_weights_bytes: 7e9, class_reserve_bytes: 3e9,
  chosen, reason: "", reason_code: "", reason_params: {}, fits_instead: [], speculation: spec, ...o});
const row = o => ({supported: true, why_unsupported: "", unsupported_code: "", largest: false, below_floor: false, low_quality: false,
                   own_context: 0, launch_context: 0, drafter_bytes: 0, weights_basis: "gguf_tensors", ...o});
const shortP = {weights_bytes: 21e9, needed_bytes: 3.5e9, free_after_weights_bytes: 2.1e9, short_bytes: 1.4e9, context: 8192, concurrency: 4};
const doc = {schema: "ninferno-dry-plan/1", ask: {context: "auto", concurrency: 4},
  device: {name: "NVIDIA GeForce RTX 4090", card_gb: 24, free_basis: "idle_card"},
  pick: {quant: "Q4_K_M", tier: "own", target_context: 32768, context: 49152, concurrency: 4, card_gb: 24, below_floor: false, low_quality: false},
  rule: "quant | Q4_K_M: the largest that fits auto x 4 on NVIDIA GeForce RTX 4090 (23.75 GiB class)",
  rule_code: "largest_fits",
  rule_params: {quant: "Q4_K_M", tier: "own", context: 49152, concurrency: 4, card_gb: 24, automatic: true},
  quants: [
    row({quant: "UD-IQ2_M", state: "own", own_context: 98304, launch_context: 98304, below_floor: true, low_quality: true,
         fits: true, plan: plan({context: 98304})}),
    row({quant: "Q4_K_M", state: "own", own_context: 49152, launch_context: 49152, fits: true, largest: false, plan: plan({})}),
    row({quant: "Q6_K", state: "shared", fits: false, fits_shared: true,
         plan: plan({private_contexts: false, pool_contexts: 1.2, context: 32768, chosen: {...chosen, kv_tokens: 9216}})}),
    row({quant: "Q8_0", state: "desktop", fits: false,
         plan: plan({chosen: {...chosen, survival: true}, reason_code: "survival_only",
                     reason_params: {context: 16384, reserve_bytes: 3221225472}, reason: "fits only on a survival rung"})}),
    row({quant: "UD-Q8_K_XL", state: "no", fits: false,
         plan: plan({fits: false, context: 0, chosen: null, reason_code: "smallest_plan_short", reason_params: shortP,
                     reason: "the weights leave 2.1 GiB, a context needs 3.5 GiB",
                     fits_instead: [{concurrency: 1, context: 65536}, {concurrency: 2, context: 32768}, {concurrency: 2, context: 32768},
                                    {concurrency: 16, context: 4096}, {concurrency: 4, context: 0}]})}),
    row({quant: "Q2_K", state: "unknown", fits: false,
         plan: {planned: false, fits: false, context: 0, chosen: null, reason_code: "shape_unknown", reason_params: {},
                reason: "the model's shape is unknown"}}),
    row({quant: "BF16", state: "unsupported", supported: false, unsupported_code: "above_8_bits", why_unsupported: "above 8 bits per weight",
         fits: false, plan: null}),
  ],
  chosen: "Q4_K_M", plan: plan({})};

// planRowOf: the pick decides the star (the row's own `largest` is overridden by doc.pick).
eq(H.planRowOf(doc, "Q4_K_M").largest, true, "the pick is starred");
eq(H.planRowOf(doc, "UD-IQ2_M").largest, false, "only the pick");
eq(H.planRowOf(doc, "Q2_K_XL"), null, "no row for an unlisted label");
eq(H.planRowOf(null, "Q4_K_M"), null, "no document");
eq(H.planRowOf({...doc, pick: null}, "Q4_K_M").largest, false, "nothing fits: no star");
// An older document (no pick key) keeps the row's own largest.
eq(H.planRowOf({quants: [{quant: "A", largest: true, fits: true}]}, "A").largest, true, "an older document");

// Each state.
const ask4 = {ctx: 0, par: 4};
const S = q => H.planRowState(H.planRowOf(doc, q), ask4, tr);
let s = S("Q4_K_M");
eq([s.state, s.cls, s.star, s.run, s.label, s.ctxText, s.ctxOut],
   ["own", "full", true, true, "fitsYes", 'ctxAutoWord → ctxEach{"ctx":"48K"}', 'ctxAuto → ctxEach{"ctx":"48K"}'], "own, Auto × 4");
eq(s.tip, 'fitsYesTip{"ctx":"48K","par":4}', "own tooltip");
eq(s.ctxTip, 'poolHolds{"n":4.1,"ctx":"48K"}', "the cache holds, not the C++ description");
eq(H.planRowState(H.planRowOf(doc, "Q4_K_M"), {ctx: 0, par: 1}, tr).tip, 'fitsYesTip1{"ctx":"48K","par":1}', "one request");
s = S("Q6_K");
eq([s.state, s.cls, s.run, s.label, s.ctxText], ["shared", "tight", true, "fitsShared", 'ctxAutoWord → ctxShared{"ctx":"9K","n":4}'],
   "shared: 9K shared by 4, never ×4");
eq(s.warn, 'fitsSharedTip{"n":4,"pool":"9K"}', "shared warning");
s = S("Q8_0");
eq([s.state, s.cls, s.run, s.label], ["desktop", "desk", true, "fitsDesktop"], "desktop: yellow, Run enabled");
eq(s.tip, 'fitsDesktopTip{"reserve":"3.0 GiB"}', "desktop: the reserve given up");
s = S("UD-Q8_K_XL");
eq([s.state, s.cls, s.run, s.star, s.ctxText], ["no", "no", true, false, "—"], "no: red, Run enabled (M3)");
eq(s.warn, "noFitRun", "no: the start may fail");
eq(s.instead, [{ctx: 65536, par: 1, text: "64K × 1"}, {ctx: 32768, par: 2, text: "32K × 2"}], "fits instead");
ok(s.why.startsWith("reason_smallest_plan_short"), "no: the reason from its code");
eq(H.planRowState(H.planRowOf(doc, "UD-Q8_K_XL"), {...ask4, picked: true}, tr).warn, "pickedNoFit", "an explicit pick that no longer fits warns");
s = S("Q2_K");
eq([s.state, s.cls, s.run, s.label, s.ctxText], ["unknown", "unknown", true, "fitUnknown", "ctxAutoWord × 4"], "unknown: not planned, Run enabled");
ok(s.why.startsWith("reason_shape_unknown"), "unknown: why from its code");
s = S("BF16");
eq([s.state, s.cls, s.run, s.star], ["unsupported", "off", false, false], "unsupported: Run off");
eq(s.why, "unsup_above_8_bits", "unsupported: the code's words");
eq(H.planRowState(null, ask4, tr).state, "unknown", "no row: not planned");
// No fit without a reason code or text: the asked context × streams.
eq(H.planRowState({supported: true, state: "no", plan: {fits: false}}, {ctx: 131072, par: 3}, tr).why,
   'noFitAt{"ctx":"128K","par":3}', "no reason at all");
// An unknown code: the server's text is the fallback.
eq(H.planRowState({supported: true, state: "no", plan: {fits: false, reason_code: "new_thing", reason: "server words"}}, ask4, tr).why,
   "server words", "unknown reason code");
// A pinned context, own: "128K each"; shared: the pool shared.
s = H.planRowState(row({state: "own", plan: plan({context: 131072})}), {ctx: 131072, par: 2}, tr);
eq([s.ctxText, s.ctxOut], ['ctxEach{"ctx":"128K"}', 'ctxEach{"ctx":"128K"}'], "pinned, own");
eq(H.planRowState(row({state: "own", plan: plan({context: 131072})}), {ctx: 131072, par: 1}, tr).ctxText, "128K", "pinned, one request");
// Pick tiers and floors: low_quality warns on the row.
s = S("UD-IQ2_M");
eq([s.lowq, s.lowTip], [true, "lowQuality"], "below 3 bits warns");
eq(S("Q4_K_M").lowq, false, "no warning above 3 bits");
// The stale flag rides along (the page greys the star and the dots).
eq(H.planRowState(H.planRowOf(doc, "Q4_K_M"), {...ask4, stale: true}, tr).stale, true, "stale");

// Older documents and one model: the state from fits / fits_shared / the plan.
eq(H.planStateOf({supported: true, fits: true, plan: {}}), "own", "legacy fits");
eq(H.planStateOf({supported: true, fits_shared: true, plan: {}}), "shared", "legacy shared");
eq(H.planStateOf({supported: true, plan: {planned: true, fits: true, chosen: {survival: true}}}), "desktop", "legacy survival");
eq(H.planStateOf({supported: true, plan: {planned: false}}), "unknown", "legacy not planned");
eq(H.planStateOf({supported: false}), "unsupported", "legacy unsupported");
let r = H.planRowOf({quants: [], plan: plan({}), pick: {quant: "", tier: "own", low_quality: true}}, "");
eq([r.state, r.largest, r.low_quality], ["own", true, true], "one model, own");
eq(H.planRowOf({quants: [], plan: plan({private_contexts: false})}, "").state, "shared", "one model, shared");
eq(H.planRowOf({quants: [], plan: plan({chosen: {...chosen, survival: true}})}, "").state, "desktop", "one model, desktop");
eq(H.planRowOf({quants: [], plan: plan({fits: false, chosen: null})}, "").state, "no", "one model, no");
eq(H.planRowOf({quants: [], plan: {planned: false}}, "").state, "unknown", "one model, not planned");

// launch_context under Auto.
eq(H.launchContextOf(H.planRowOf(doc, "Q4_K_M"), {ctx: 0, par: 4}), 49152, "Auto × 4: the row's launch_context");
eq(H.launchContextOf(row({state: "own", launch_context: 0, plan: plan({})}), {ctx: 0, par: 1}), 0, "Auto × 1: automatic");
eq(H.launchContextOf(H.planRowOf(doc, "Q6_K"), {ctx: 0, par: 4}), 0, "shared: automatic");
eq(H.launchContextOf(H.planRowOf(doc, "Q4_K_M"), {ctx: 65536, par: 4}), 65536, "typed context wins");
eq(H.launchContextOf({state: "own", plan: plan({context: 40960})}, {ctx: 0, par: 3}), 40960, "no launch_context: own context at C > 1");
eq(H.launchContextOf({state: "own", plan: plan({context: 40960})}, {ctx: 0, par: 1}), 0, "no launch_context: automatic at 1");
eq(H.launchContextOf(null, {ctx: 0, par: 4}), 0, "no plan: automatic");

// Run: never disabled on an estimate; only unsupported, a bad typed context, or a plan in flight.
const gate = (q, f) => H.runGate(S(q), f, tr);
eq(gate("UD-Q8_K_XL", {}), {disabled: false, why: "noFitRun"}, "no: Run enabled, warned");
eq(gate("Q8_0", {}).disabled, false, "desktop: Run enabled");
eq(gate("Q2_K", {}).disabled, false, "unknown: Run enabled");
eq(gate("Q4_K_M", {}), {disabled: false, why: ""}, "own: Run enabled");
eq(gate("BF16", {}), {disabled: true, why: "unsup_above_8_bits"}, "unsupported: Run off");
eq(gate("Q4_K_M", {unsupported: true}), {disabled: true, why: "unsupportedRun"}, "the architecture is not run");
eq(gate("Q4_K_M", {ctxBad: true}), {disabled: true, why: "ctxTypeBad"}, "invalid typed context: Run off");
eq(gate("Q4_K_M", {busy: true}), {disabled: true, why: "planning"}, "a stale plan: Run off until the plan for the ask is in");

// The quant-changed notice.
const prev = {quant: "Q5_K_M", bytes: 19.1}, next = {quant: "IQ4_XS", bytes: 14.9};
eq(H.quantChangeNotice(prev, next, {ctx: 131072, par: 2}, tr),
   'quantChanged{"from":"Q5_K_M","to":"IQ4_XS","why":"quantWhyMore{\\"ask\\":\\"2 × 128K\\"}"}', "smaller: needs more memory");
eq(H.quantChangeNotice(next, prev, {ctx: 0, par: 1}, tr),
   'quantChanged{"from":"IQ4_XS","to":"Q5_K_M","why":"quantWhyRoom{\\"ask\\":\\"ctxAutoWord\\"}"}', "larger: room for a larger one");
eq(H.quantChangeNotice(next, prev, {ctx: 0, par: 4, rule: "best_worth"}, tr),
   'quantChanged{"from":"IQ4_XS","to":"Q5_K_M","why":"quantWhyWorth{\\"ask\\":\\"4 × ctxAutoWord\\"}"}', "by worth: the trade, not the memory");
eq(H.quantChangeNotice(prev, next, {ctx: 0, par: 4, rule: "best_worth"}, RU),
   "Выбран другой квант: Q5_K_M → IQ4_XS (при 4 × авто это лучший баланс скорости и точности)", "RU by worth: smaller, still the trade");
eq(H.quantChangeNotice(prev, next, {ctx: 131072, par: 2, picked: true}, tr), "", "never for an explicit pick");
eq(H.quantChangeNotice(prev, next, {ctx: 131072, par: 2, stale: true}, tr), "", "never from a stale plan");
eq(H.quantChangeNotice(prev, {...prev}, {ctx: 0, par: 2}, tr), "", "no change");
eq(H.quantChangeNotice(null, next, {ctx: 0, par: 2}, tr), "", "nothing before");
eq(H.quantChangeNotice(prev, next, {ctx: 131072, par: 2}, RU), "Выбран другой квант: Q5_K_M → IQ4_XS (для 2 × 128K нужно больше памяти)",
   "RU notice");
eq(H.quantChangeNotice(prev, next, {ctx: 131072, par: 2}, EN), "A different quantization was picked: Q5_K_M → IQ4_XS (2 × 128K needs more memory)",
   "EN notice");

// card_gb and the rule line.
eq(H.cardGbOf(doc), 24, "card_gb from device");
eq(H.cardGbOf({pick: {card_gb: 16}}), 16, "card_gb from the pick");
eq(H.cardGbOf({}), 0, "no card_gb");
eq(H.cardGbText(24, EN), "24 GB", "EN 24 GB");
eq(H.cardGbText(24, RU), "24 ГБ", "RU 24 ГБ");
const aCtx = {ctx: 0, par: 4, native: 262144};
eq(H.ruleText(doc, aCtx, EN), "Q4_K_M, the largest that fits this 24 GB card at auto context (≈ 48K) × 4: each request has its own 48K", "EN rule");
eq(H.ruleText(doc, aCtx, RU), "Q4_K_M — самый большой квант, который влезает на эту карту на 24 ГБ при авто-контексте (≈ 48K) × 4: у каждого запроса свои 48K",
   "RU rule");
ok(!H.ruleText(doc, aCtx, RU).includes("GiB class"), "RU rule: not the C++ text");
{ // #368: the rule's pick without measured accuracy for its files: the page says no trade was weighed.
  const withheld = {...doc, rule_params: {...doc.rule_params, quality_withheld: true, quality_estimates: ["Q4_K_M"]}};
  ok(H.ruleText(withheld, aCtx, EN).endsWith("; its accuracy was not measured on these files, so speed is not traded for it"), "EN rule: quality withheld");
  ok(H.ruleText(withheld, aCtx, RU).endsWith("; его точность не измерена на этих файлах, поэтому скорость на неё не меняется"), "RU rule: quality withheld");
  eq(H.ruleText(doc, aCtx, EN).includes("not measured"), false, "EN rule: nothing said where nothing was withheld");
}
{ // A larger quantization passed over for one that drafts: why, and how much slower it is.
  const drafting = (more) => ({...doc, rule_code: "largest_drafting", rule_params: {...doc.rule_params, plain_largest: "Q5_K_M", ...more}});
  const room = drafting({plain_no_room: true, plain_times_slower: 2.1});
  ok(H.ruleText(room, aCtx, EN).includes("with speculation (the larger Q5_K_M has no room for its drafter, about 2.1 times slower): "),
     "EN rule: no room for the drafter: " + H.ruleText(room, aCtx, EN));
  ok(H.ruleText(room, aCtx, RU).includes("со спекуляцией (более крупный Q5_K_M не вмещает черновик, примерно в 2.1 раза медленнее): "),
     "RU rule: no room for the drafter: " + H.ruleText(room, aCtx, RU));
  ok(H.ruleText(drafting({plain_each: 9728}), aCtx, EN).includes("(the larger Q5_K_M leaves each request 10K tokens beside its drafter): "),
     "EN rule: less for each beside its drafter");
  ok(H.ruleText(drafting({plain_each: 0}), aCtx, EN).includes("(the larger Q5_K_M needs a rougher KV cache beside its drafter): "),
     "EN rule: a rougher KV cache beside its drafter");
  ok(H.ruleText(drafting({}), aCtx, EN).includes("(Q5_K_M would decode plainly): "), "EN rule: plain, its speed unknown");
}
eq(H.ruleText({...doc, rule_code: "brand_new"}, aCtx, RU), doc.rule, "an unknown rule code: the server's text");
eq(H.ruleText(null, aCtx, EN), "", "no document");

// Every rule code, tier, reason code and unsupported code, in both languages: whole words, RU in Russian.
const tierDoc = tier => ({...doc, pick: {...doc.pick, tier, target_context: 16384},
                          rule_params: {...doc.rule_params, tier, context: tier.startsWith("shared") || tier === "desktop" ? 9216 : 16384}});
for (const tier of H.RULE_TIERS) {
  for (const [name, W] of [["EN", EN], ["RU", RU]]) {
    const text = H.ruleText(tierDoc(tier), aCtx, W);
    whole(text, `${name} rule, tier ${tier}`);
    ok(text.includes(":"), `${name} rule, tier ${tier}: the tier's words`);
    if (name === "RU") ok(cyr(text), `RU rule, tier ${tier}: Russian`);
  }
}
// A pool without a ceiling: what all have at once, and what one may take.
const pooledDoc = {...tierDoc("own_stepped"), rule_params: {...tierDoc("own_stepped").rule_params, longest_context: 131072}};
ok(H.ruleText(pooledDoc, aCtx, EN).endsWith("room for 16K for each request at once, up to 128K for one; 32K each fits no quantization"),
   "EN rule: a pool without a ceiling: " + H.ruleText(pooledDoc, aCtx, EN));
whole(H.ruleText(pooledDoc, aCtx, RU), "RU rule: a pool without a ceiling");
ok(cyr(H.ruleText(pooledDoc, aCtx, RU)), "RU rule: a pool without a ceiling: Russian");
// A shared pool the rule kept long: the larger quantization it passed over, and what that one holds.
const passedDoc = {...tierDoc("shared"), rule_params: {...tierDoc("shared").rule_params, larger: "Q6_K", larger_context: 1024}};
ok(H.ruleText(passedDoc, aCtx, EN).endsWith("no quantization gives each request its own 32K; the larger Q6_K would hold only 1K"),
   "EN rule: a larger one passed over: " + H.ruleText(passedDoc, aCtx, EN));
whole(H.ruleText(passedDoc, aCtx, RU), "RU rule: a larger one passed over");
ok(cyr(H.ruleText(passedDoc, aCtx, RU).split(";").pop()), "RU rule: a larger one passed over: Russian");
const noneDoc = {...doc, pick: null, rule_code: "none_fits",
  rule_params: {context: 0, concurrency: 4, card_gb: 24, automatic: true, smallest: "UD-Q8_K_XL", reason_code: "smallest_plan_short", fits_instead: []}};
for (const [name, W] of [["EN", EN], ["RU", RU]]) {
  const text = H.ruleText(noneDoc, aCtx, W);
  whole(text, name + " none_fits");
  if (name === "RU") ok(cyr(text) && !text.includes("the weights leave"), "RU none_fits in Russian");
}
eq(H.ruleText(noneDoc, aCtx, EN),
   "Nothing fits this 24 GB card at auto context × 4 (not even UD-Q8_K_XL): after the weights 2.0 GiB is left, and even 8K × 4 needs 3.3 GiB (1.3 GiB short)",
   "EN none_fits");
eq(H.ruleText({...doc, rule_code: "none_served", rule_params: {}}, aCtx, RU), "Движок не запускает ни один квант этого репозитория", "RU none_served");
whole(H.ruleText({...doc, rule_code: "none_served", rule_params: {}}, aCtx, EN), "EN none_served");
// A pinned ask: "128K × 2".
eq(H.ruleText({...doc, rule_params: {...doc.rule_params, automatic: false, context: 131072, concurrency: 2}}, {ctx: 131072, par: 2}, EN),
   "Q4_K_M, the largest that fits this 24 GB card at 128K × 2: each request has its own 128K", "EN pinned rule");
const reasonParams = {shape_unknown: {}, weights_too_big: {weights_bytes: 30e9, free_bytes: 22e9}, smallest_plan_short: shortP,
                      survival_only: {context: 16384, reserve_bytes: 3221225472},
                      host_ram_short: {host_bytes: 11.5 * 2 ** 30, pin_limit_bytes: 6 * 2 ** 30}};
for (const code of H.REASON_CODES) {
  for (const [name, W] of [["EN", EN], ["RU", RU]]) {
    const text = H.reasonText({reason_code: code, reason_params: reasonParams[code], reason: "C++ english"}, W);
    whole(text, `${name} reason ${code}`);
    ok(!text.includes("C++ english"), `${name} reason ${code}: from the code`);
    if (name === "RU") ok(cyr(text), `RU reason ${code}: Russian`);
  }
}
eq(H.reasonText({reason_code: "weights_too_big", reason_params: reasonParams.weights_too_big}, RU),
   "одни веса (27.9 GiB) больше, чем свободно на карте (20.5 GiB)", "RU weights_too_big");
eq(H.reasonText({reason_code: "", reason: "older server text"}, RU), "older server text", "no code: the server's text");
ok(H.reasonText({reason_code: "host_ram_short", reason_params: reasonParams.host_ram_short}, EN).includes("(11.5 GiB)") &&
   H.reasonText({reason_code: "host_ram_short", reason_params: reasonParams.host_ram_short}, EN).includes("pin 6.0 GiB now"),
   "EN host_ram_short names the table and the limit (#1373)");
for (const code of H.UNSUPPORTED_CODES) {
  for (const [name, W] of [["EN", EN], ["RU", RU]]) {
    const text = H.unsupportedText({unsupported_code: code, why_unsupported: "C++ english"}, W);
    whole(text, `${name} unsupported ${code}`);
    ok(!text.includes("C++ english"), `${name} unsupported ${code}: from the code`);
    if (name === "RU") ok(cyr(text), `RU unsupported ${code}: Russian`);
  }
}
eq(H.unsupportedText({unsupported_code: "", why_unsupported: "server words"}, RU), "server words", "no code: the server's text");
eq(H.unsupportedText({}, tr), "unsupportedRun", "nothing at all");
// The row words of every state, both languages.
for (const q of ["UD-IQ2_M", "Q4_K_M", "Q6_K", "Q8_0", "UD-Q8_K_XL", "Q2_K", "BF16"]) {
  for (const [name, W] of [["EN", EN], ["RU", RU]]) {
    const st = H.planRowState(H.planRowOf(doc, q), ask4, W);
    for (const k of ["label", "tip", "ctxText", "ctxOut", "why", "warn", "lowTip", "ctxTip"]) {
      if (st[k] && st[k] !== "—") whole(st[k], `${name} ${q} ${k}`);
    }
    if (name === "RU") ok(cyr(st.label), `RU ${q}: Russian label`);
  }
}
eq(H.planRowState(H.planRowOf(doc, "Q6_K"), ask4, RU).ctxOut, "Авто → 9K на всех 4", "RU shared box");
eq(H.planRowState(H.planRowOf(doc, "Q6_K"), ask4, EN).ctxOut, "Auto → 9K shared by 4", "EN shared box");
eq(H.planRowState(H.planRowOf(doc, "Q4_K_M"), ask4, RU).ctxOut, "Авто → 48K на каждый", "RU own box");
eq(H.planRowState(H.planRowOf(doc, "Q4_K_M"), ask4, EN).ctxOut, "Auto → 48K each", "EN own box");
eq(H.planRowState(H.planRowOf(doc, "Q8_0"), ask4, RU).label, "Влезает, но рабочий стол может подтормаживать", "RU desktop label");
eq(H.planRowState(H.planRowOf(doc, "UD-Q8_K_XL"), ask4, RU).warn, "По расчёту не влезает; запуск может не стартовать", "RU no warning");
eq(H.planRowState(H.planRowOf(doc, "UD-IQ2_M"), ask4, EN).lowTip, "⚠︎ quality drops below 3 bits", "EN low quality");
// The words that changed meaning: Auto is "each its own at least 32K", the streams do not promise own caches.
ok(T.en.ctxAutoTip.includes("32K") && T.ru.ctxAutoTip.includes("32K"), "ctxAutoTip names the 32K target");
ok(!/each takes its own cache/.test(T.en.parTip) && !/у каждого свой кеш/.test(T.ru.parTip) && !/у кожного свій кеш/.test(T.uk.parTip),
   "parTip does not promise each its own cache");
for (const code of ["de", "fr", "es", "it", "pl", "zh", "ja"]) ok(T[code].parTip === undefined, code + " parTip falls back to English");
// No jargon in the words this page shows for the plan.
for (const lang of ["en", "ru"]) {
  for (const [k, v] of Object.entries(T[lang])) {
    if (/survival rung|graphs CUDA|графы CUDA/i.test(v)) assert.fail(`${lang}.${k}: jargon: ${v}`);
  }
  const shared = H.planRowState(H.planRowOf(doc, "Q6_K"), ask4, words(lang));
  ok(!/pool/i.test(shared.label + shared.tip + shared.ctxText), lang + ": no 'pool' in the shared words");
}
checks++;

// The busy GPU.
const procs = [{kind: "serve", state: "ready", gpu: 0, model: "/m/hub/Qwen3.6-27B-Q4_K_M.ninferno"},
               {kind: "serve", state: "exited", gpu: 0, model: "old"}, {kind: "prepare", state: "running", gpu: 0, model: "dl"},
               {kind: "serve", state: "starting", gpu: 1, model: "other/repo"}];
eq(H.busyGpuModels(procs, 0), ["Qwen3.6-27B-Q4_K_M"], "the model running on GPU 0");
eq(H.busyGpuModels(procs, 1), ["repo"], "starting counts");
eq(H.busyGpuModels(procs, 2), [], "an idle GPU");

// planMemory
const m = H.planMemory(H.planRowOf(doc, "Q4_K_M").plan);
eq([m.weights, m.kv, m.states, m.rings, m.workspace, m.graphs, m.need, m.free, m.freeAfter, m.reserve],
   [16e9, 4e9, 5e8, 1e8, 3e8, 3.2e7, 22e9, 23e9, 7e9, 3e9], "memory parts");
eq(H.planMemory(H.planRowOf(doc, "UD-Q8_K_XL").plan), null, "no step, no memory");

// planSpecSummary and the basis words.
const sp = H.planSpecSummary(spec);
// The variants by the thinking flag: both, with the second's distance from the first; none when one.
{
  const both = H.planSpecSummary({served: "dflash:15", backend: "dflash", basis: "measured",
    by_thinking: {thinking: {config: "dflash:15", speedup: 3.86}, non_thinking: {config: "dflash:7", speedup: 2.22}, per_request: true}});
  const line = H.specVariantsLine(both, EN);
  ok(line.includes("dflash:15 ×3.86") && line.includes("dflash:7 ×2.22 (−1.64)"), "both variants with the delta: " + line);
  const same = H.planSpecSummary({served: "mtp:4", backend: "mtp", basis: "measured",
    by_thinking: {thinking: {config: "mtp:4", speedup: 2}, non_thinking: {config: "mtp:4", speedup: 1.8}, per_request: false}});
  eq(H.specVariantsLine(same, EN), "", "one configuration for both: no line");
  eq(H.specVariantsLine(H.planSpecSummary({served: "plain", backend: "none", basis: "none"}), EN), "", "no profile: no line");
}
eq([sp.served, sp.kind, sp.basis, sp.depth], ["mtp:3", "mtp", "own", 2], "served speculation");
eq(H.planSpecSummary({served: "plain", backend: "none", depth: 0, basis: "none"}).kind, "", "plain decode");
eq(H.planSpecSummary(null), null, "no SPEC");
const plainMeasured = H.planSpecSummary({served: "plain", backend: "none", depth: 0, basis: "measured_plain"});
eq(H.specBasisText(plainMeasured, "auto", EN), "measured faster without it here", "EN measured_plain");
eq(H.specBasisText(plainMeasured, "auto", RU), "здесь без ускорения замерено быстрее", "RU measured_plain");
eq(H.specBasisText(plainMeasured, "off", tr), "specOffChosen", "Off chosen");
ok(!/profile/i.test(H.specBasisText(H.planSpecSummary({served: "plain", basis: "none"}), "auto", EN)), "no 'no profile' mislabel");
for (const b of H.SPEC_BASES) {
  whole(H.specBasisText({basis: b}, "auto", EN), "EN basis " + b);
  ok(cyr(H.specBasisText({basis: b}, "auto", RU)), "RU basis " + b);
}
ok(T.en.specAutoRuns === "Auto runs this" && T.ru.specAutoRuns === "Запустится в Авто", "the served-kind badge words");

// My models → Run: the model's own saved settings, with defaults.
eq(H.launchSettingsOf(null), {ctx: 0, cap: 0, par: 1, kv: "", spec: "auto", act: "", drafter: ""}, "defaults");
eq(H.launchSettingsOf({ctx: 49152, par: 4, kv: "fp8", spec: "none"}), {ctx: 49152, cap: 0, par: 4, kv: "fp8", spec: "none", act: "", drafter: ""}, "saved");
eq(H.launchSettingsOf({ctx: -1, par: 99, kv: 5, spec: ""}), {ctx: 0, cap: 0, par: 8, kv: "", spec: "auto", act: "", drafter: ""}, "bad saved values");
// A saved Auto x 4 launch runs again with its planned context as the ceiling (max_context_cap),
// never as a pool the streams silently share; a typed context wins over a stale cap.
eq(H.launchSettingsOf({ctx: 0, cap: 49152, par: 4, kv: "", spec: "auto"}), {ctx: 0, cap: 49152, par: 4, kv: "", spec: "auto", act: "", drafter: ""}, "saved Auto x 4 keeps its cap");
eq(H.launchSettingsOf({ctx: 65536, cap: 49152, par: 4}), {ctx: 65536, cap: 0, par: 4, kv: "", spec: "auto", act: "", drafter: ""}, "a typed context drops the cap");

// The page no longer decides speculation itself (P7): no autoVerdict, no spec=none from it.
ok(!/autoVerdict/.test(html), "autoVerdict is gone");
ok(!/sp\.config\)\}\$\{sp\.speedup/.test(html), "the old registry auto line is gone");

// The speeds are the server's choice model's (src/product/choice): the page keeps no model of its own.
ok(!/function genTps|KIND_LOAD|function calibOf|function prefillTps/.test(html), "the page's own speed model is gone");
eq(H.rowEstimate({estimate: {decode_tok_s: 80.5, prefill_tok_s: 5700, depth: 8192}}), {decode_tok_s: 80.5, prefill_tok_s: 5700, depth: 8192}, "a row's estimate");
eq(H.rowEstimate({estimate: null}), null, "no estimate");
eq(H.rowEstimate(null), null, "no row");
// The choice's alternatives as deltas against the chosen.
const choiceDoc = {choice: {chosen: {kv: "int8", activations: "fast", own_context: 65536, decode_tok_s: 80, prefill_tok_s: 5700, request_seconds: 6.6, kld: 0.0044},
  alternatives: [{axis: "kv", value: "bf16", fits: true, own_context: 40960, decode_tok_s: 79.2, prefill_tok_s: 5700, request_seconds: 6.65, kld: 0.0043, why_code: "lower_worth"},
                 {axis: "activations", value: "exact", fits: true, own_context: 61440, decode_tok_s: 70, prefill_tok_s: 1567, request_seconds: 8.3, kld: 0, why_code: "lower_worth"},
                 {axis: "kv", value: "nvfp4", fits: false, own_context: 0, why_code: "no_fit"}]}};
const cr = H.choiceRows(choiceDoc);
eq(cr.length, 3, "one row an alternative");
eq(cr[0].dctx, -24576, "BF16 KV holds less context each");
ok(Math.abs(cr[0].ddecode + 0.01) < 1e-9 && Math.abs(cr[1].dtime - (8.3 / 6.6 - 1)) < 1e-9, "decode and time as ratios");
ok(Math.abs(cr[1].dkld + 0.0044) < 1e-12, "exact: the KLD difference");
eq([cr[2].fits, cr[2].ddecode, cr[2].dkld, cr[2].why], [false, null, null, "no_fit"], "an alternative that does not fit has no speeds");
eq(H.choiceRows({choice: {chosen: null}}), [], "no choice: no rows");
eq(H.choiceRows(null), [], "no document");
// The worth's pick within the rule's tier: its own words, naming the largest that fits.
{
  const doc = {rule_code: "best_worth", rule_params: {quant: "Q6_K", largest: "Q8_0", tier: "own", automatic: true, concurrency: 1, card_gb: 24},
               pick: {quant: "Q6_K", tier: "own", target_context: 32768}};
  const en = H.ruleText(doc, {ctx: 0, par: 1, native: 262144}, words("en"));
  ok(en.startsWith("Q6_K, the best balance of speed and accuracy") && en.includes("the largest that fits is Q8_0"), "best_worth in words");
  ok(!en.includes("λ"), "no trade without its numbers");
  const auto = {...doc, rule_params: {...doc.rule_params, context: 0, planned_context: 262144}};
  const autoText = H.ruleText(auto, {ctx: 0, par: 1, native: 262144}, words("en"));
  ok(autoText.includes("has its own 256K") && !autoText.includes("its own ."), "auto: the context the plan reached: " + autoText);
  const traded = {...doc, rule_params: {...doc.rule_params, time_ratio: 1.26, kld_delta: -0.003, accuracy_weight: 25}};
  const said = H.ruleText(traded, {ctx: 0, par: 1, native: 262144}, words("en"));
  ok(said.includes("Q8_0: 26 % more time per request for 0.0030 less KLD; λ 25: 0.001 KLD is worth 2.5 % of a request's time"), "the trade in words: " + said);
}
// The choice belongs to the quantization it was made at: the panel and the pick's speed only there.
const atQ4 = {choice: {chosen: {quant: "Q4_K_M"}}};
ok(H.choiceFor(atQ4, "Q4_K_M") && !H.choiceFor(atQ4, "Q8_0") && H.choiceFor(atQ4, ""), "a choice is for its quantization");
ok(!H.choiceFor({choice: {chosen: null}}, "Q4_K_M") && !H.choiceFor(null, "Q4_K_M"), "no choice: for none");
for (const lang of ["en", "ru"]) for (const k of ["choiceHead", "choiceLine", "choiceAlt", "estBasis", "why_no_fit", "why_lower_worth", "why_within_resolution", "why_outside_resolution", "ax_kv", "ax_activations", "ax_drafter", "choiceDrafter", "why_default_drafter", "why_unmeasured"])
  ok(typeof T[lang][k] === "string" && T[lang][k].length > 0, `${lang}: ${k}`);

// ---- activation precision (--activations): the selector from the plan's choice ----
eq(H.launchSettingsOf({act: "int8"}).act, "int8", "a saved mode");
eq(H.launchSettingsOf({act: "fp2"}).act, "", "a bad saved mode: Auto");
ok(H.planQuery({repo: "a/b", ctx: 0, par: 1, act: "exact"}).endsWith("&act=exact"), "a pinned mode is asked");
ok(!H.planQuery({repo: "a/b", ctx: 0, par: 1, act: "auto"}).includes("act="), "Auto asks no mode");
eq(H.actAskOf("int8", ["fast", "exact"]), "auto", "a mode the model does not run: Auto");
eq(H.actAskOf("int8", ["fast", "exact", "int8"]), "int8", "a mode the model runs");
eq(H.actAskOf("exact", null), "exact", "before a plan: as chosen");
{
  const autoDoc = {choice: {activations_allowed: ["fast", "exact", "int8"],
    chosen: {activations: "int8", decode_tok_s: 100, prefill_tok_s: 4000, request_seconds: 10, kld: 0.01, own_context: 32768},
    alternatives: [{axis: "activations", value: "fast", fits: true, decode_tok_s: 100, prefill_tok_s: 3000, request_seconds: 11, kld: 0.008, own_context: 32768},
                   {axis: "activations", value: "exact", fits: true, decode_tok_s: 90, prefill_tok_s: 2000, request_seconds: 12.5, kld: 0.005, own_context: 32768},
                   {axis: "kv", value: "bf16", fits: true, decode_tok_s: 95, request_seconds: 10.5, kld: 0.009, own_context: 16384}]}};
  const o = H.actOptions(autoDoc, autoDoc, "auto");
  eq(o.auto, "int8", "Auto's mode is the choice's");
  eq(o.options.map(x => x.value), ["exact", "fast", "int8"], "every mode, in order");
  const exact = o.options.find(x => x.value === "exact");
  ok(exact.allowed && !exact.on && Math.abs(exact.delta.dtime - 0.25) < 1e-9 && Math.abs(exact.delta.dkld + 0.005) < 1e-9,
     "exact: +25 % time, 0.005 less KLD against Auto");
  eq(o.options.find(x => x.value === "int8").delta, null, "Auto's own mode has no delta");
  // Pinned exact: the pinned plan's choice has no activation alternatives; the deltas stay Auto's.
  const pinned = {choice: {activations_allowed: ["fast", "exact", "int8"], chosen: {activations: "exact"}, alternatives: []}};
  const p = H.actOptions(pinned, autoDoc, "exact");
  ok(p.auto === "int8" && p.options.find(x => x.value === "exact").on && p.options.find(x => x.value === "exact").delta, "pinned: Auto's deltas kept");
  // A family without int8 (Gemma): the button is not offered.
  const gemma = {choice: {activations_allowed: ["fast", "exact"], chosen: {activations: "fast"}, alternatives: []}};
  ok(!H.actOptions(gemma, gemma, "auto").options.find(x => x.value === "int8").allowed, "int8 not offered where the family does not run it");
}
for (const lang of ["en", "ru", "uk"]) for (const k of ["actType", "actTip", "act_exact", "act_fast", "act_int8", "actTip_exact", "actTip_fast", "actTip_int8", "actNotHere", "actAgainst"])
  ok(typeof T[lang][k] === "string" && T[lang][k].length > 0, `${lang}: ${k}`);
whole(EN("actAgainst", {v: "int8", d: "-10 %", t: "+25 %", k: "-0.0050"}), "actAgainst en");
whole(RU("actAgainst", {v: "int8", d: "-10 %", t: "+25 %", k: "-0.0050"}), "actAgainst ru");

// ---- the KV selector from the server's options (choice.kv_options), no rule of the page's ----
eq(H.kvOptionsOf(null), null, "no document: no options (nothing guessed)");
eq(H.kvOptionsOf({choice: {}}), null, "an older document without kv_options");
{
  const doc = {choice: {kv_options: [{codec: "bf16", allowed: true, why_code: "", why: "", slow_on_card: false},
    {codec: "int8", allowed: false, why_code: "family_codec", why: "this model (gemma4_text) keeps ...", slow_on_card: false},
    {codec: "fp8", allowed: true, why_code: "", why: "", slow_on_card: true},
    {codec: "nvfp4", allowed: false, why_code: "head_width", why: "heads are 128 wide", slow_on_card: false},
    {codec: "k8v4", allowed: false, why_code: "new_code", why: "an English reason", slow_on_card: true}]}};
  const o = H.kvOptionsOf(doc);
  ok(o.bf16.allowed && !o.int8.allowed && o.fp8.allowed && o.fp8.slow, "allowed, refused and slow as the server says");
  eq(H.kvWhyText(o.int8, tr), "kvWhy_family_codec", "a known code in the page's words");
  eq(H.kvWhyText(o.k8v4, tr), "an English reason", "an unknown code: the server's words");
  eq(H.kvWhyText(o.fp8, tr), "", "an allowed codec: no reason");
  eq(H.KV_CODECS, ["bf16", "int8", "fp8", "nvfp4", "k8v4"], "every --kv-dtype codec");
}
for (const lang of ["en", "ru", "uk"]) for (const k of ["kvWhy_family_codec", "kvWhy_head_width", "kvWhy_shape_unknown", "kvNotRead", "kvSlowCard", "kvPinRefused", "kvUseAuto"])
  ok(typeof T[lang][k] === "string" && T[lang][k].length > 0, `${lang}: ${k}`);
whole(EN("kvPinRefused", {kv: "INT8", why: "x"}), "kvPinRefused en");

// ---- what a start right now would get (/api/plan "now"), said where it differs from the idle card ----
eq(H.nowLine(null, null, tr), null, "no document: nothing");
eq(H.nowLine({now: undefined}, {context: 65536}, tr), null, "no now view (NVML silent): nothing");
eq(H.nowLine({now: {free_now_bytes: 8 * 2 ** 30, fits_now: true, context_now: 65536}}, {context: 65536}, tr), null,
   "the same as the idle card: nothing");
{
  const less = H.nowLine({now: {free_now_bytes: 5 * 2 ** 30, fits_now: true, context_now: 32768}}, {context: 65536}, tr);
  ok(less && less.cls === "lowq" && less.text.startsWith("nowLess"), "less context now: said");
  const none = H.nowLine({now: {free_now_bytes: 2 ** 30, fits_now: false, context_now: 0, reason_code_now: "weights_too_big", reason_now: "x"}}, {context: 65536}, tr);
  ok(none && none.cls === "err" && none.text.startsWith("nowNoStart"), "no start now: said with the reason");
  const why = H.nowReasonText({reason_code_now: "weights_too_big", reason_now: "x", reason_params_now: {weights_bytes: 6 * 2 ** 30, free_bytes: 2 ** 30}}, (k, v) => k + JSON.stringify(v || {}));
  ok(why.includes("6.0") && why.includes("1.0"), "the now reason keeps its numbers");
  whole(EN("nowLess", {free: "5.0 GiB", ctx: "32K", was: "64K"}), "nowLess en");
  whole(RU("nowNoStart", {free: "1.0 GiB", why: "x"}), "nowNoStart ru");
  // A card that refused a context otherwise than for memory (#891): the refusal, not "0 free".
  const refused = H.nowLine({now: {free_now_bytes: 0, fits_now: false, context_now: 0, reason_code_now: "card_refused",
    reason_params_now: {message: "all CUDA-capable devices are busy or unavailable"}, reason_now: "y"}}, {context: 65536}, tr);
  ok(refused && refused.cls === "err" && refused.text.startsWith("nowRefused") && refused.text.includes("busy or unavailable"),
     "a refusing card: said with the CUDA message");
  whole(RU("nowRefused", {why: "x"}), "nowRefused ru");
}
// Only what refusal_now reads moves the hold (#891, #1135 review): a mode change; in an exclusive mode
// the card becoming held or free, or held by the MPS server. In the default mode no process does, the
// plan's own serve child among them.
{
  const g = {compute_mode: 0, processes: [{pid: 7}]};
  ok(H.nowHoldOf(g) === H.nowHoldOf({compute_mode: 0, processes: [{pid: 7}, {pid: 9}]}), "default mode: a process starting (a plan's own child) leaves the hold");
  ok(H.nowHoldOf(g) === H.nowHoldOf({compute_mode: 0, processes: []}), "default mode: a process stopping leaves the hold");
  ok(H.nowHoldOf(g) !== H.nowHoldOf({compute_mode: 1, processes: [{pid: 7}]}), "a mode change moves the hold");
  ok(H.nowHoldOf({compute_mode: 2, processes: [{pid: 7}]}) === H.nowHoldOf({compute_mode: 2, processes: []}), "prohibited: the processes do not matter");
  const held = {compute_mode: 3, processes: [{pid: 7}]};
  ok(H.nowHoldOf(held) !== H.nowHoldOf({compute_mode: 3, processes: []}), "exclusive: the holder stopping moves the hold");
  ok(H.nowHoldOf(held) !== H.nowHoldOf({compute_mode: 3, processes: [{pid: 9, mps_server: true}]}), "exclusive: the holder replaced by the MPS server at the same count moves the hold");
  ok(H.nowHoldOf(held) === H.nowHoldOf({compute_mode: 3, processes: [{pid: 9}]}), "exclusive: another ordinary holder leaves the hold (still refused)");
  ok(H.nowHoldOf({compute_mode: 1, processes: [{pid: 1}]}) !== H.nowHoldOf({compute_mode: 1, processes: []}), "exclusive thread: held and free differ");
  ok(H.nowHoldOf({}) === H.nowHoldOf({processes: []}), "no mode and no processes read alike");
}
for (const lang of ["en", "ru", "uk"]) for (const k of ["nowNoStart", "nowRefused", "nowLess", "nowTip"])
  ok(typeof T[lang][k] === "string" && T[lang][k].length > 0, `${lang}: ${k}`);

// ---- a start again from My models, planned first (/api/plan?artifact=) ----
ok(H.artifactPlanQuery("/hf/m/Q4.ninferno", {gpu: 1, ctx: 0, par: 2, kv: "fp8", spec: "auto", act: "auto"})
   .startsWith("/api/plan?artifact=%2Fhf%2Fm%2FQ4.ninferno&gpu=1&ctx=auto&par=2&kv=fp8&spec=auto"), "the artifact's plan query");
{
  const fits = {plan: {planned: true, fits: true, context: 49152, private_contexts: true, reason_code: ""}};
  eq(H.replayDiff({ctx: 0, cap: 49152, par: 2}, fits, tr).changes, [], "the same ceiling: nothing to say");
  const moved = H.replayDiff({ctx: 0, cap: 131072, par: 2}, fits, tr);
  eq(moved.changes, [{field: "context", was: 131072, now: 49152}], "another card: the ceiling planned again, said");
  eq(moved.cap, 49152, "the start passes the new ceiling");
  eq(H.replayDiff({ctx: 65536, par: 1}, fits, tr).changes, [], "a typed context is the user's: kept");
  const refused = H.replayDiff({ctx: 0, par: 1, kv: "int8"}, {plan: {planned: true, fits: false, reason_code: "kv_not_run", reason: "x"}}, tr);
  ok(refused.refused && refused.refused.code === "kv_not_run", "a refused pin: said, never relaxed by itself");
  const nofit = H.replayDiff({ctx: 262144, par: 1}, {plan: {planned: true, fits: false, reason_code: "weights_too_big", reason_params: {}}}, tr);
  ok(!nofit.refused && nofit.nofit.length > 0, "no fit: the reason");
  const busy = H.replayDiff({ctx: 0, par: 1}, {...fits, now: {free_now_bytes: 2 ** 30, fits_now: false, reason_code_now: "weights_too_big", reason_now: "x"}}, tr);
  ok(!busy.refused && busy.nofit.length > 0, "the card fits but not with what another model holds now: said");
  ok(!busy.busy, "a memory shortfall is not a refusing card");
  // serve's card_refused reaches the page here, in My models' start again (#891): the refusal in
  // words with the CUDA message, never a fit reason.
  const held = H.replayDiff({ctx: 0, par: 1}, {...fits, now: {free_now_bytes: 0, fits_now: false, reason_code_now: "card_refused",
    reason_params_now: {message: "all CUDA-capable devices are busy or unavailable"}, reason_now: "y"}}, tr);
  ok(!held.refused && held.busy && held.nofit.startsWith("nowRefused") && held.nofit.includes("busy or unavailable"),
     "a refusing card on a start again: said as a refusal, with the CUDA message");
  const less = H.replayDiff({ctx: 0, cap: 49152, par: 2}, {...fits, now: {free_now_bytes: 9 * 2 ** 30, fits_now: true, context_now: 16384}}, tr);
  eq(less.cap, 16384, "a start now gets less: the ceiling now, said");
}
for (const lang of ["en", "ru", "uk"]) for (const k of ["replayContext", "replayNoFit", "replayRun", "replayAnyway", "replayAuto"])
  ok(typeof T[lang][k] === "string" && T[lang][k].length > 0, `${lang}: ${k}`);

// ---- the choice's gate, reference card, estimate bands and answer scale (#618 step 11) ----
{
  const open = {model: {source: "Qwen/Qwen3.5-9B-GGUF"}, choice: {by_worth: true, gate_code: "open", gates_closed: [], why: "x",
    decided_on: {generation: "ada", cards: "RTX 4070 Ti, RTX 4090", lent: false, decides: true},
    answer_scale: {calibrated: true, family: "qwen3_5_text", model: "Qwen3.5-9B", benchmark: "mmlu_pro", points_per_kld: 40}}};
  eq(H.gateTexts(open, tr), [], "the worth decided: no gate to say");
  eq(H.decidedOnText(open, tr), 'decidedOn{"gen":"Ada (RTX 40)","cards":"RTX 4070 Ti, RTX 4090"}', "decided on the reference card, by its generation's name");
  eq(H.decidedOnText({choice: {decided_on: null}}, tr), "", "no reference card: nothing");
  eq(H.decidedOnText({choice: {decided_on: {generation: "gb20x", cards: "", lent: true}}}, tr), "", "a lent generation decides nothing: its gate says so");
  const closed = {model: {source: "google/gemma-4-12b-it-GGUF"}, choice: {by_worth: false, gate_code: "no_reference_card", why: "turing has no reference card", decided_on: null,
    gates_closed: [{axis: "switches", code: "no_reference_card", opens_with: "reference_factors", generation: "turing", family: "", cards: 0},
                   {axis: "quant", code: "quant_switches_closed", opens_with: "", generation: "turing", family: "gemma4_text", cards: 0}],
    answer_scale: {calibrated: false, family: "gemma4_text", why_code: "family_not_calibrated"}}};
  const vars = '{"gen":"Turing (RTX 20)","family":"gemma-4-12b-it-GGUF"}';
  eq(H.gateTexts(closed, tr), [`gate_no_reference_card${vars}. gateOpens{"what":${JSON.stringify("gateOpens_reference_factors" + vars)}}`,
                                `gate_quant_switches_closed${vars}`],
     "every closed gate in the page's words, no raw key, each with what opens it");
  eq(H.gateTexts({choice: {gate_code: "family_unmeasured", gates_closed: [{code: "family_unmeasured", opens_with: "family_kld_terms", generation: "", family: "gemma4_text"}]}}, tr),
     ['gate_family_unmeasured{"gen":"genOther","family":"thisModel"}. gateOpens{"what":"gateOpens_family_kld_terms{\\"gen\\":\\"genOther\\",\\"family\\":\\"thisModel\\"}"}'],
     "no model name: this model");
  // Several closed switches gates (Turing Gemma, #836): the family's defaults once, "needs" for each.
  const turing = {model: {source: "google/gemma-4-12b-it-GGUF"}, choice: {by_worth: false, gate_code: "reference_one_card", why: "x", decided_on: null,
    gates_closed: [{axis: "switches", code: "reference_one_card", opens_with: "reference_factors", generation: "turing", family: "", cards: 1},
                   {axis: "switches", code: "kv_terms_one_card", opens_with: "kv_kld_second_card", generation: "turing", family: "gemma4_text", cards: 1},
                   {axis: "switches", code: "int8_unmeasured", opens_with: "int8_kld", generation: "turing", family: "gemma4_text", cards: 0},
                   {axis: "quant", code: "quant_curve_unmeasured", opens_with: "quant_curve", generation: "turing", family: "gemma4_text", cards: 0}]}};
  for (const [lang, T] of [["en", EN], ["ru", RU], ["uk", words("uk")]]) {
    const lines = H.gateTexts(turing, T), lead = T("gateDefaultsPrefix");
    // Every switches gate's text starts with the language's lead, no quantization gate's does.
    for (const code of H.GATE_CODES)
      ok(T("gate_" + code, {gen: "g", family: "f"}).startsWith(lead) === !code.startsWith("quant_"), `${lang}: ${code} and the lead`);
    eq(lines.length, 4, `${lang}: every closed gate, one line each`);
    eq(lines.filter(l => l.startsWith(lead)).length, 1, `${lang}: the family's defaults said once`);
    ok(lines.slice(0, 3).every(l => l.includes(T("gateNeeds", {what: ""}).trim())), `${lang}: the switches gates say what they need`);
    ok(!lines.slice(0, 3).some(l => l.includes(T("gateOpens", {what: ""}).trim())), `${lang}: not that one measurement opens them`);
    ok(lines[3].includes(T("gateOpens", {what: ""}).trim()), `${lang}: the quantization's gate keeps its own words`);
  }
  eq(H.gateTexts({choice: {gate_code: "new_gate", why: "an English why", gates_closed: []}}, tr), ["an English why"], "an unknown gate: the server's words");
  eq(H.gateTexts({choice: {gate_code: "family_unmeasured", gates_closed: []}}, tr), ['gate_family_unmeasured{"gen":"genOther","family":"thisModel"}'],
     "the switches' gate missing from the list: said all the same");
  eq(H.gateTexts({choice: {gate_code: "open", why: "x", gates_closed: [{code: "new_quant_gate", opens_with: "x"}]}}, tr), [], "an unknown gate on another axis: nothing invented");
  // The switches open, the quantization's gate closed (Ada, Qwen 3.5 MoE): the quantization's gate
  // and what opens it are said, beside the reference card the switches were decided on.
  const moe = {model: {source: "Qwen/Qwen3.6-35B-A3B-GGUF"}, choice: {by_worth: true, gate_code: "open", why: "x",
    gates_closed: [{axis: "quant", code: "quant_curve_unmeasured", opens_with: "quant_curve", generation: "ada", family: "qwen3_5_moe_text", cards: 0}],
    decided_on: {generation: "ada", cards: "RTX 4070 Ti, RTX 4090", lent: false, decides: true}}};
  const mvars = '{"gen":"Ada (RTX 40)","family":"Qwen3.6-35B-A3B-GGUF"}';
  eq(H.gateTexts(moe, tr), [`gate_quant_curve_unmeasured${mvars}. gateOpens{"what":${JSON.stringify("gateOpens_quant_curve" + mvars)}}`],
     "an open switches gate: the quantization's closed gate still said, with what opens it");
  eq(H.decidedText(moe, tr), 'decidedOn{"gen":"Ada (RTX 40)","cards":"RTX 4070 Ti, RTX 4090"}', "and the reference card beside it");
  eq(H.decidedText({choice: {decided_on: null, by_worth: true}}, tr), "", "decided by worth without a reference card: nothing");
  // A reference card that decides nothing (Turing / Ampere: reference_one_card) is not said; an
  // older document without the field still shows it.
  eq(H.decidedOnText({choice: {decided_on: {generation: "ga10x", cards: "RTX 3060", lent: false, decides: false}}}, tr), "",
     "a reference card that decides nothing: not said");
  eq(H.decidedOnText({choice: {decided_on: {generation: "ada", cards: "RTX 4090", lent: false}}}, tr), 'decidedOn{"gen":"Ada (RTX 40)","cards":"RTX 4090"}',
     "an older document without decides: said");
  // Blackwell (#618 step 1): the KV codec decided there, the activations not weighed: said so.
  eq(H.decidedOnText({choice: {decided_on: {generation: "gb20x", cards: "RTX 5070 Ti, RTX 5090", lent: false, decides: true, activations_decide: false}}}, tr, true).startsWith("decidedOnKvPinned"), true,
     "activations the user pinned: the KV line says they are the user's, not the family's default");
  eq(H.decidedOnText({choice: {decided_on: {generation: "gb20x", cards: "RTX 5070 Ti, RTX 5090", lent: false, decides: true, activations_decide: false}}}, tr),
     'decidedOnKv{"gen":"Blackwell (RTX 50)","cards":"RTX 5070 Ti, RTX 5090"}', "the KV codec alone decided on the reference card");
  eq(H.decidedOnText({choice: {decided_on: {generation: "ada", cards: "RTX 4090", lent: false, decides: true, activations_decide: true}}}, tr),
     'decidedOn{"gen":"Ada (RTX 40)","cards":"RTX 4090"}', "both decided: the plain line");
  // A value the user pinned is never the reference card's (codex on #861).
  const gbOn = {choice: {decided_on: {generation: "gb20x", cards: "RTX 5070 Ti, RTX 5090", lent: false, decides: true, activations_decide: false}}};
  const adaOn = {choice: {decided_on: {generation: "ada", cards: "RTX 4090", lent: false, decides: true, activations_decide: true}}};
  eq(H.decidedOnText(gbOn, tr, false, true), "", "gb20x, the KV codec pinned: nothing was decided on the reference card");
  eq(H.decidedOnText(gbOn, tr, true, true), "", "gb20x, both pinned: nothing");
  eq(H.decidedOnText(adaOn, tr, false, true).startsWith("decidedOnActKvPinned"), true, "Ada, the KV codec pinned: the activations decided there, the codec the user's");
  eq(H.decidedOnText(adaOn, tr, true, false).startsWith("decidedOnKvPinned"), true, "Ada, the activations pinned: the KV codec decided there, the activations the user's");
  eq(H.decidedOnText(adaOn, tr, true, true), "", "Ada, both pinned: nothing");
  eq(H.decidedText({choice: {...adaOn.choice, by_worth: true}}, tr, false, true).startsWith("decidedOnActKvPinned"), true, "decidedText passes the KV pin");
  whole(EN("decidedOnActKvPinned", {gen: "Ada (RTX 40)", cards: "RTX 4090"}), "act-only en");
  whole(RU("decidedOnActKvPinned", {gen: "Ada (RTX 40)", cards: "RTX 4090"}), "act-only ru");
  whole(EN("decidedOnKv", {gen: "Blackwell (RTX 50)", cards: "RTX 5070 Ti, RTX 5090"}), "kv-only en");
  whole(RU("decidedOnKv", {gen: "Blackwell (RTX 50)", cards: "RTX 5070 Ti, RTX 5090"}), "kv-only ru");
  ok(!/exact-route/.test(EN("gate_reference_one_card", {gen: "Turing (RTX 20)"})) &&
     !/exact-route/.test(EN("gateOpens_reference_factors", {gen: "Turing (RTX 20)"})), "the reference gate is the KV factors' alone");
  // The switches closed (Ada, Gemma MoE) while the chunk is decided on the reference card: the gate
  // and the chunk's line, independently.
  const gemma = {model: {source: "google/gemma-4-26B-A4B-it-GGUF"}, choice: {by_worth: false, chunk_by_speed: true, gate_code: "kv_terms_one_card", why: "x",
    gates_closed: [{axis: "switches", code: "kv_terms_one_card", opens_with: "kv_kld_second_card", generation: "ada", family: "gemma4_text", cards: 1}],
    decided_on: {generation: "ada", cards: "RTX 4070 Ti, RTX 4090", lent: false, decides: true}}};
  ok(H.gateTexts(gemma, tr).length === 1 && H.gateTexts(gemma, tr)[0].startsWith("gate_kv_terms_one_card"), "a closed switches gate");
  eq(H.decidedText(gemma, tr), 'decidedOnChunk{"gen":"Ada (RTX 40)","cards":"RTX 4070 Ti, RTX 4090"}', "and the chunk decided on the reference card");
  // A dense Gemma on Ada: the switches closed, no chunk decided: nothing was decided on the card.
  const dense = {...gemma, choice: {...gemma.choice, chunk_by_speed: false}};
  eq(H.decidedText(dense, tr), "", "the family's defaults, no chunk decided: no reference-card line");
  whole(EN("decidedOnChunk", {gen: "Ada (RTX 40)", cards: "RTX 4070 Ti, RTX 4090"}), "chunk en");
  whole(RU("decidedOnChunk", {gen: "Ada (RTX 40)", cards: "RTX 4070 Ti, RTX 4090"}), "chunk ru");
  whole(EN("gate_no_reference_card", {gen: "Turing (RTX 20)"}) + ". " + EN("gateOpens", {what: EN("gateOpens_reference_factors", {gen: "Turing (RTX 20)"})}), "gate en");
  whole(RU("gate_family_unmeasured", {family: "gemma-4-12b-it-GGUF"}) + ". " + RU("gateOpens", {what: RU("gateOpens_family_kld_terms", {family: "gemma-4-12b-it-GGUF"})}), "gate ru");
  whole(RU("gate_quant_switches_closed", {gen: "Turing (RTX 20)"}), "quant gate ru");
  for (const g of ["gb20x", "ada", "ga10x", "turing", "volta", "ga100", "hopper", "gb100", "thor"])
    ok(typeof H.GEN_LABELS[g] === "string" && !H.GEN_LABELS[g].includes(g), `a name for ${g}, not its key`);
  const est = {answer_points_lost: 0.69, quality_authority: "direct",
    band: {decode: {basis: "own", rms: 0.0226, decides: true, floor: 0.0226},
           prefill: {kind: "dense", prompt: 2048, from_prompt: 3122, to_prompt: 21928, rms: null, worst: null, why_code: "short_prompt", stated_rms: 0.048, stated_worst: 0.152, cards: 3}}};
  eq(H.bandText(est, tr), 'bandDecode{"pct":"2.3"}; bandPrefillNo_short_prompt{"from":"3K","to":"21K"}', "the bands: decode measured, no prefill number below the measured prompts");
  eq(H.bandText({band: {decode: {basis: "transferred", rms: 0.2151, decides: false}, prefill: {rms: 0.048, worst: 0.152, why_code: ""}}}, tr),
     'bandDecodeRough{"pct":"21.5"}; bandPrefill{"pct":"4.8","worst":"15.2"}', "a carried decode band, a prefill that holds");
  eq(H.bandText({band: {prefill: {rms: null, why_code: "not_fast_route"}}}, tr), 'bandPrefillNo_not_fast_route{"from":"0","to":"0"}', "the exact route: none, and why");
  eq(H.bandText({band: {prefill: {rms: null, why_code: "odd"}}}, tr), "bandPrefillNone", "an unknown why: none");
  eq(H.bandText({}, tr), "", "an older document: no bands");
  eq(H.answerText(open, est, tr), 'answersPoints{"pts":"0.69"}', "the quantization's KLD in points lost where calibrated");
  eq(H.answerText(closed, est, tr), "answersNot", "not calibrated elsewhere");
  eq(H.qualityText(est, tr), "quality_direct", "the quantization's authority");
  eq(H.qualityText({quality_authority: "odd"}, tr), "", "an unknown authority: nothing");
  ok(EN("answersPoints", {pts: "0.69"}).includes("lost"), "points read as a loss (en)");
  ok(!/may decide/.test(EN("quality_transfer")), "a transferred term decides nothing");
  ok(!/±/.test(EN("bandDecode", {pct: "2.3"})) && !/±/.test(RU("bandPrefill", {pct: "4.8", worst: "15.2"})), "rms, not ±");
  ok(!/\d+ ?%/.test(EN("estBasis")) && !/\d+ ?%/.test(RU("estBasis")), "the tooltip's basis carries no numbers of its own: the band does");
  whole(RU("answersPoints", {pts: "0.69"}), "answersPoints ru");
}
for (const lang of ["en", "ru", "uk"]) {
  for (const code of H.GATE_CODES) ok(typeof T[lang]["gate_" + code] === "string" && T[lang]["gate_" + code].length > 0, `${lang}: gate_${code}`);
  for (const m of H.GATE_OPENS) ok(typeof T[lang]["gateOpens_" + m] === "string" && T[lang]["gateOpens_" + m].length > 0, `${lang}: gateOpens_${m}`);
  for (const a of H.QUALITY_AUTHORITIES) ok(typeof T[lang]["quality_" + a] === "string", `${lang}: quality_${a}`);
  for (const w of H.PREFILL_WHY) ok(typeof T[lang]["bandPrefillNo_" + w] === "string", `${lang}: bandPrefillNo_${w}`);
  for (const k of ["gateOpens", "decidedOn", "decidedOnKv", "decidedOnChunk", "genOther", "thisModel", "bandDecode", "bandDecodeRough", "bandPrefill", "bandPrefillNone", "bandHead", "answersPoints", "answersNot"])
    ok(typeof T[lang][k] === "string" && T[lang][k].length > 0, `${lang}: ${k}`);
  ok(T[lang].decidedLent === undefined, `${lang}: no dead decidedLent`);
}
// ---- firstStartOf (#1375): a first start needs about twice the download free ----
{
  const GB = 1e9;
  eq(H.firstStartOf(0, 100 * GB), null, "no download: no first-start line");
  const f = H.firstStartOf(23.4 * GB, 66 * GB);
  eq(f.need, 46.8 * GB, "the peak is twice the download (the conversion beside it)");
  eq(f.short, false, "66 GB free holds a 23.4 GB download's start");
  eq(H.firstStartOf(35.2 * GB, 50 * GB).short, true, "50 GB free does not hold a 35.2 GB download's start");
  const unknown = H.firstStartOf(35.2 * GB, 0);
  eq([unknown.free, unknown.short], [0, false], "unknown free disk: said without a warning");
  for (const k of ["firstStart", "firstStartDrafter", "firstStartFree", "firstStartShort", "firstStartTip"]) {
    assert.ok(T.en[k] && T.ru[k] && T.uk[k], "words for " + k); ++checks;
  }
}
// ---- hostRamOf (#1373): a host table the plan pins against what the machine may pin now ----
{
    const GiB   = 2 ** 30;
    const table = {placement : "host", host_bytes : 11.52e9};
    eq(H.hostRamOf(null, 20 * GiB), null, "no host table: no RAM line");
    eq(H.hostRamOf({placement : "device", host_bytes : 11.52e9}, 4 * GiB), null,
       "a table on the card pins no host memory");
    eq(H.hostRamOf(table, null), null, "the pin limit not known: no warning");
    eq(H.hostRamOf(table, undefined), null, "an older server sends no limit: no warning");
    eq(H.hostRamOf(table, 0).short, true,
       "0 pinnable (available within the headroom): the start refuses");
    eq(H.hostRamOf(table, 20 * GiB).short, false, "20 GiB pinnable holds the 11.5 GB table");
    const r = H.hostRamOf(table, 6 * GiB);
    eq([ r.short, r.need, r.limit ], [ true, 11.52e9, 6 * GiB ],
       "6 GiB pinnable (a 16 GB machine) refuses the table");
    assert.ok(T.en.hostTableShort && T.ru.hostTableShort && T.uk.hostTableShort,
              "words for hostTableShort");
    ++checks;
}

// ---- the owner's review (08.12): families, polling, projectors, the default pick, gated ----
{
  // The family a person knows, not the engine's architecture id (qwen3_5 serves 3.5 to 3.8).
  eq(H.modelFamily("Qwen3.8-27B Qwen3.8-27B-UD-Q4_K_XL.qwen3_5_gguf.ninferno", "qwen3_5"), "Qwen3.8", "Qwen3.8, not qwen3_5");
  eq(H.modelFamily("Qwen3.5-9B-MTP", "qwen3_5"), "Qwen3.5", "Qwen3.5");
  eq(H.modelFamily("Qwen3.6-35B-A3B", "qwen3_5moe"), "Qwen3.6", "Qwen3.6 MoE");
  eq(H.modelFamily("gpt-oss-20b", "moedecoder"), "gpt-oss", "gpt-oss, not moedecoder");
  eq(H.modelFamily("gemma-4-26B-A4B-it", "gemma4"), "Gemma 4", "Gemma 4");
  eq(H.modelFamily("my-own-model", "mixtral"), "mixtral", "an unknown name keeps the architecture");
  eq(H.modelFamily("", ""), "", "nothing known: empty");
  // Polling: 1 s while a job runs, 5 s idle (a serving model is not a job), none hidden.
  eq(H.pollDelay([], false, null), 5000, "idle: 5 s");
  eq(H.pollDelay([{state: "ready"}], false, null), 5000, "a model that serves: 5 s");
  eq(H.pollDelay([{state: "ready"}, {state: "running"}], false, null), 1000, "a download or a calibration: 1 s");
  eq(H.pollDelay([{state: "starting"}], false, null), 1000, "a start: 1 s");
  eq(H.pollDelay([], false, {job: 3, job_state: "running"}), 1000, "an update under way: 1 s");
  eq(H.pollDelay([{state: "running"}], true, null), null, "a hidden tab: no polling");
  // Projectors leave the rows: one line names the smallest.
  const qs = [{quant: "Q4_K_M", size_gib: 5}, {quant: "mmproj-F32.gguf", drafter: true, size_gib: 1.7, files: ["mmproj-F32.gguf"]},
              {quant: "mmproj-F16.gguf", drafter: true, size_gib: 0.9, files: ["mmproj-F16.gguf"]}, {quant: "Q8_0", size_gib: 9}];
  const sp = H.splitProjectors(qs);
  eq(sp.rows.map(x => x.quant), ["Q4_K_M", "Q8_0"], "the projectors are not rows");
  eq([sp.projector.quant, sp.projectors], ["mmproj-F16.gguf", 2], "the line names the smallest projector");
  eq(H.splitProjectors([{quant: "Q4_K_M"}]).projector, null, "no projector: no line");
  // The default pick: on disk first, then the plan's ★, then the listing's; never the largest.
  const rows = [{quant: "Q3", size_gib: 3}, {quant: "Q4", size_gib: 4, recommended: true}, {quant: "Q8", size_gib: 8}];
  eq(H.defaultQuantOf(rows, x => x.quant === "Q3", x => x.quant === "Q4").quant, "Q3", "on disk first");
  eq(H.defaultQuantOf(rows, x => x.quant !== "Q4", () => false).quant, "Q8", "the largest of those on disk");
  eq(H.defaultQuantOf(rows, () => false, x => x.quant === "Q4").quant, "Q4", "else the plan's pick");
  eq(H.defaultQuantOf(rows, () => false, () => false).quant, "Q4", "else the listing's recommended one");
  eq(H.defaultQuantOf([{quant: "Q3"}, {quant: "Q8"}], () => false, () => false), null, "never merely the largest");
  // Gated: the hub's word or a 401 / 403 answer.
  ok(H.gatedOf({support: "token"}, ""), "the hub says gated");
  ok(H.gatedOf(null, "HTTP 401 Unauthorized"), "a 401 answer");
  ok(H.gatedOf({support: "full"}, "403: access to model google/x is restricted"), "a 403 answer");
  ok(!H.gatedOf({support: "full"}, "HTTP 404"), "a missing repository is not gated");
  eq([H.fitWordOf("full").word, H.fitWordOf("tight").word, H.fitWordOf("desk").word, H.fitWordOf("no").word, H.fitWordOf("unknown").word],
     ["fitYes", "fitTight", "fitTight", "fitNo", "fitUnk"], "the fit column's words");
  // Every new word in English and Russian, whole.
  for (const k of ["familyCol", "legSpec", "specIcon", "tuneBtn", "tuneTitle", "tuneBody1", "tuneBody2", "tuneBody3", "tuneRunning",
                   "tuneDoneFrom", "tuneDone", "tuneStopped", "tuneFailed", "origTip", "delOrigOne", "delOrigAll", "delOrigWhat",
                   "delOrigGo", "hfOpen", "gatedHead", "gatedCopy", "colDisk", "colFits", "colQuality", "projLine", "dlFolder",
                   "dlNone", "dlRecent", "kvx_auto", "kvx_bf16", "kvx_int8", "kvx_fp8", "kvx_nvfp4", "kvx_k8v4", "actx_auto",
                   "actx_exact", "actx_fast", "actx_int8", "specChipTip", "fitYes", "fitTight", "fitNo"]) {
    ok(typeof T.en[k] === "string" && typeof T.ru[k] === "string", "words for " + k);
    ok(cyr(T.ru[k]) || /^[?✓]$/.test(T.ru[k]), "Russian words for " + k);
  }
  whole(EN("tuneDoneFrom", {a: "1.70", b: "1.92"}), "the calibration's result");
  whole(RU("delOrigOne", {repo: "org/m", files: 3, gib: "16.4"}), "the originals' confirmation");
}

// Every gate code the server sends (choice.h ClosedGate) has words here.
eq([...H.GATE_CODES].sort(), ["accuracy_gate_closed", "family_unmeasured", "int8_one_card", "int8_unmeasured", "kv_terms_one_card",
   "lent_generation", "no_reference_card", "quant_curve_one_card", "quant_curve_unmeasured", "quant_switches_closed", "reference_one_card", "reference_other_capability"], "the gate codes");

console.log(`test_page_plan: ${checks} checks passed`);
