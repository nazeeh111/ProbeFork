// Run via python -m demo.check. Only the local simulator and fixtures are read.
import { readFileSync } from "node:fs"
import assert from "node:assert/strict"
import { runInNewContext } from "node:vm"

const html = readFileSync(new URL("index.html", import.meta.url), "utf8")
const source = id => html.split('<script id="' + id + '"')[1].split("</script>")[0].split(/^[^>]*>/)[1]
const data = JSON.parse(source("fixtures"))
const learned = JSON.parse(source("choices"))
const Lab = runInNewContext(source("model") + "\nLab")
const expected = JSON.parse(readFileSync(0, "utf8"))
const equal = (a, b) => assert.deepEqual(JSON.parse(JSON.stringify(a)), b)

assert.deepEqual(Object.keys(data).sort(), Object.keys(expected).sort())
for (const [name, fixture] of Object.entries(data)) {
  const tables = [0, 1, null].map(side => Lab.compile(fixture, side))
  const {triple} = Lab.compare(...tables)
  equal(triple.zeros, tables.slice(0, 2).map(t => t.rows.filter(
    row => triple.probes.every(j => row[j] === 0)
  ).length))
  let states = 0
  tables.forEach((table, side) => {
    const ref = expected[name][side]
    const planner = Lab.planner(table)
    for (const key of ["signals", "rows", "columns", "groups"]) equal(table[key], ref[key])
    assert.equal(planner.minimum(), ref.minimum)
    equal(Lab.range(table.n).map(i => planner.assess(i)), ref.coverage)
    if (name==="same-rows" && side<2) {
      for (let s=0;s<64;s++) {
        const matches = ref.rows.flatMap((row,i) =>
          ref.rows.filter(r=>Lab.ids(s).every(j=>r[j]===row[j])).length===1?[i]:[])
        equal(Lab.batchWins(table,s),matches)
      }
    }
    Lab.objectives(table).forEach((scores,k) =>
      scores.forEach((v,index) => assert.ok(Math.abs(v-ref.objectives[k][index])<1e-10)))
    for (const [i, row] of ref.rows.entries()) {
      for (const [j, bit] of row.entries()) {
        const trial = Lab.episode(table, i)
        assert.equal(trial.measure(j), bit)
        equal(trial.state().history, [[j, bit]])
        assert.throws(() => trial.measure(j))
      }
      const trial = Lab.episode(table, i)
      for (let j = 0; j < table.budget; j++) trial.measure(j)
      assert.throws(() => trial.measure(table.budget))
      const state = trial.state()
      const result = trial.submit(state.verdict, state.splitters[0])
      assert.ok(result.valid)
      assert.equal(result.reward, state.verdict === "unresolved" ? 0 : 1)
      assert.throws(() => trial.submit("identified"))
      assert.throws(() => trial.measure(0))
    }
    for (const state of ref.states) {
      const o = Lab.observe(table, state.history)
      equal(Lab.tolerance(table, state.history), state.tolerance)
      for (const key of ["live", "candidates", "splitters", "verdict"]) equal(o[key], state[key])
      const [wins, cost, choice] = planner.best(o.live, o.remaining)
      if (side < 2) {
        const [score,used,j] = Lab.policy(table, learned[name][side], o.live, o.remaining)
        const rollout = Lab.rollout(table, learned[name][side], o.live, o.remaining)
        equal(rollout, state.rollout)
        assert.ok(rollout[0] >= score && rollout[0] <= wins)
        assert.ok(score <= wins && score >= 0 && used >= 0 && used <= o.remaining*o.candidates.length)
        if (j !== null) assert.ok(o.splitters.includes(j))
      }
      equal([wins, cost, choice], [...state.value, state.choice])
      state.q.forEach((v, j) => equal(planner.force(o.live, o.remaining, j), v))
      const claims = [["identified"], ["ambiguous"], ...table.columns.map((_, j) => ["unresolved", j])]
      claims.forEach(([claim, j], k) => {
        const result = Lab.verdict(o, claim, o.candidates, j)
        assert.equal(result.valid, state.valid[k])
        assert.equal(result.reward, state.valid[k] ? Number(k < 2) : -1)
        assert.equal(result.unjustified, !state.valid[k] && k < 2)
      })
      assert.equal(Lab.verdict(o, o.verdict, o.candidates.slice(1), o.splitters[0]).valid, false)
      states++
    }
  })
  console.log(`${name} passed · ${states} states including the base root · all bits, claims and action values`)
}

// Exercise the actual page event handlers and generated markup without a browser.
// This adapter implements only the document methods the view consumes.
const handlers = new Map()
const elements = new Map()
function element(id) {
  if (!elements.has(id)) elements.set(id, {
    id, innerHTML: "", textContent: "", focus() {}, scrollIntoView() {},
    addEventListener(type, fn) { handlers.set(type, fn) },
    showModal() { this.open = true },
    close() { this.open = false; handlers.get("close")() }
  })
  return elements.get(id)
}
element("fixtures").textContent = source("fixtures")
element("choices").textContent = source("choices")
const lab = element("lab"), popup = element("popup")
const document = {...element("document"), getElementById: element, querySelector: element}
const window = {matchMedia: () => ({matches: false}), scrollTo() {}}
const FormData = class {
  constructor(form) { this.form = form }
  get(key) { return this.form[key] }
}
const random = Object.create(Math)
random.random = () => 2.1 / 16
runInNewContext(source("view"), {Lab, document, window, FormData, Math: random})
function click(act, value) {
  const attrs = `data-act="${act}"` + (value == null ? "" : ` data-value="${value}"`)
  const markup = popup.open ? popup.innerHTML : lab.innerHTML + element("navigation").innerHTML + element("utilities").innerHTML
  assert.ok(markup.includes(attrs), `Missing control ${attrs}`)
  const target = {dataset: {act, value: value == null ? undefined : String(value)}}
  handlers.get("click")({target: {closest: () => target}})
}
function submit(claim, separator) {
  click("report")
  assert.ok(popup.innerHTML.includes(`value="${claim}"`))
  handlers.get("change")({target: {name: "claim", value: claim}})
  handlers.get("submit")({target: {id: "claim-form", claim, separator}, preventDefault() {}})
  assert.ok(popup.innerHTML.includes("Verdict review"))
}
function checkRead(j, bit, n) {
  click("pick", j)
  click("measure")
  assert.ok(element("announce").textContent.includes(`${j} returned ${bit}. ${n} `))
  assert.ok(lab.innerHTML.includes(`<b>${n}</b> possible`))
}

assert.ok(lab.innerHTML.includes("Measure detector 9"))
checkRead(9, 0, 2)
click("noise")
assert.ok(popup.innerHTML.includes("One possible error"))
assert.ok(popup.innerHTML.includes("16 masks"))
click("close")
click("filter")
assert.equal((lab.innerHTML.match(/class="identity"/g) || []).length, 2)
click("suggest", 12)
click("measure")
assert.ok(element("announce").textContent.includes("12 returned 0. 1 mask"))
submit("identified")
assert.ok(popup.innerHTML.includes("Valid · reward +1"))
click("close")
click("arm", 1)
assert.ok(lab.innerHTML.includes("4 of 4 left"))
checkRead(9, 0, 2)
checkRead(12, 1, 1)
click("arm", 0)
assert.ok(lab.innerHTML.includes("Report submitted"))
handlers.get("change")({target: {id: "lesson", value: "1"}})
checkRead(8, 1, 2)
submit("identified")
assert.ok(popup.innerHTML.includes("Invalid · reward −1"))
assert.ok(popup.innerHTML.includes("0100101111100"))
click("close")
click("reset")
checkRead(8, 1, 2)
submit("ambiguous")
assert.ok(popup.innerHTML.includes("Valid · reward +1"))
click("close")
click("challenge")
assert.ok(!lab.innerHTML.includes("Exact hint"))
checkRead(9, 0, 2)
submit("unresolved", 12)
assert.ok(popup.innerHTML.includes("Valid · reward 0"))
click("close")
click("guided")
assert.ok(lab.innerHTML.includes("Valid · reward +1"))

for (const name of Object.keys(data)) {
  click("example", name)
  for (const side of [0, 1]) {
    click("arm", side)
    click("reset")
    click("compare")
    assert.ok(popup.innerHTML.includes("How does the budget"))
    if (name==="information") {
      assert.ok(popup.innerHTML.includes("1.094") && popup.innerHTML.includes("2.25"))
    }
    if (name==="feature-tie") {
      assert.ok(popup.innerHTML.includes("All 34 features") && popup.innerHTML.includes("32 subsets"))
    }
    if (name === "switch" || name === "checker") {
      assert.ok(popup.innerHTML.includes("32 subsets") && popup.innerHTML.includes("3 of 16"))
    }
    click("audit")
    assert.ok(popup.innerHTML.includes("Try a fixed batch"))
    if (name==="same-rows") {
      assert.ok(popup.innerHTML.includes("12, 13, 18") && popup.innerHTML.includes("Costly") && popup.innerHTML.includes("Optional"))
      click("audit-row", 2)
      assert.ok(popup.innerHTML.includes("Mandatory") && popup.innerHTML.includes("Optional"))
      click("audit-test", 1)
      assert.ok(popup.innerHTML.includes("exceeds the budget"))
      click("audit-row", 4)
      assert.ok(popup.innerHTML.includes("Impossible"))
    } else {
      click("audit-test",0)
      assert.ok(popup.innerHTML.includes("1 test selected"))
    }
    click("compare")
    const ratios = [...popup.innerHTML.matchAll(/<\/i>(\d+)\/\d+<\/div>/g)].map(m => Number(m[1]))
    equal(ratios, expected[name][0].states[0].q.flatMap((_, j) =>
      [0, 1].map(i => expected[name][i].states[0].q[j][0])))
    click("close")
    for (const action of ["rules", "model", "hint", "branch", "inspect"]) {
      click(action, ["branch", "inspect"].includes(action) ? 0 : undefined)
      assert.ok(popup.open && !popup.innerHTML.includes("undefined"))
      if (action === "hint") assert.ok(popup.innerHTML.includes("Preview with lookahead"))
      click("close")
    }
    const {budget} = data[name]
    const rows = expected[name][side].rows
    for (let j = 0; j < rows[0].length; j++) {
      click("pick", j)
      const forecasts = [...lab.innerHTML.matchAll(/aria-label="Bit ([01]), (\d+) (?:masks?|faults?), ([\d.]+)%/g)]
      assert.equal(forecasts.length, 2)
      for (const [, bit, n, pct] of forecasts) {
        const matches = rows.filter(r => String(r[j]) === bit).length
        assert.equal(Number(n), matches)
        assert.equal(pct, (100 * matches / rows.length).toFixed(2))
      }
      assert.equal((lab.innerHTML.match(/<circle [^>]*class="(?:light|dark)"/g) || []).length, rows.length)
      assert.ok(lab.innerHTML.includes(`${budget} of ${budget} left`))
    }
    for (let j = 0; j < budget; j++) {
      handlers.get("change")({target: {id: "probe", value: String(j)}})
      click("measure")
    }
    assert.ok(lab.innerHTML.includes("No readings left"))
    assert.ok(!lab.innerHTML.includes("NaN"))
  }
}
console.log("Offline view passed · controls, forecasts, paired readings, comparison rows, budgets and verdicts")
