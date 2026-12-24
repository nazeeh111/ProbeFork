// Run with python -BS -m demo.calibration. No browser libraries or external calls.
import assert from "node:assert/strict"
import {readFileSync} from "node:fs"
import {runInNewContext} from "node:vm"

const html = readFileSync(new URL("./calibration.html",import.meta.url),"utf8")
const reference = JSON.parse(readFileSync(0,"utf8"))
const script = id => html.split('<script id="'+id+'"')[1].split("</script>")[0].replace(/^[^>]*>/,"")
const data = JSON.parse(script("design"))
const engine = runInNewContext(script("engine")+"\nCalibration")
const same = (actual, expected) => assert.deepEqual(JSON.parse(JSON.stringify(actual)),expected)
assert.equal(reference.length,2187)
// Matrix rows are instruments. Columns are the two candidate policies.
same(engine.matrix(data),[[6,5],[4,5]])
let supported=0
for (const [h,counts,forecast] of reference) {
  const pair=data.words.map(rows=>engine.model(rows,h))
  same(pair.map(x=>x.n),counts)
  same(pair.map(x=>x.forecast),forecast)
  if (h.length<=3) assert.equal(counts[0],counts[1])
  if (h.length<3) assert.deepEqual(forecast[0],forecast[1])
  if (Math.max(...counts)) {
    supported++
    const e=engine.evidence(data,h,false)
    same(e.weights,counts)
    assert.equal(e.witness,null)
  } else assert.throws(()=>engine.evidence(data,h,false))
}
for (const bad of [[[1,0],[1,1]],[[2,2]],[[-1,0]],[[true,0]]]) {
  assert.throws(()=>engine.model(data.words[0],bad))
}
for (const [arm,words] of data.words.entries()) for (const r of words.keys()) {
  for (const omit of [3,4,5,6]) {
    const probes=[3,4,5,6].filter(j=>j!==omit)
    const {history,reported}=engine.record(words,r,probes)
    const raw=engine.evidence(data,history,false)
    same(raw.chance,[.5,.5])
    const extra=engine.evidence(data,history,true,reported)
    assert.equal(extra.chance[arm],1)
    assert.equal(extra.witness.test,omit)
    assert.equal(extra.witness.step,3)
  }
  const late=engine.record(words,r,[3,4,5,0,1,2])
  const lateEvidence=engine.evidence(data,late.history,true,late.reported)
  assert.equal(lateEvidence.chance[arm],1)
  const low=engine.record(words,r,[0,1,2])
  same(engine.evidence(data,low.history,true,low.reported).chance,[.5,.5])
}
const handles=new Map()
for (const [,id] of html.matchAll(/\sid="([\w-]+)"/g)) {
  assert(!handles.has(id))
  handles.set(id,{style:{},events:{},textContent:id==="design"?script(id):"",
    addEventListener(k,f){this.events[k]=f},setAttribute(k,v){this[k]=v},
    querySelector(){return null},focus(){}})
}
const get=id=>handles.get(id)
const fake={document:{getElementById:get},crypto:{getRandomValues(buffer){buffer[0]=0;return buffer}}}
runInNewContext(script("engine")+"\n"+script("interface"),fake)
const change=(id,v)=>get(id).events.change({target:{value:v}})
const click=id=>get(id).events.click()
const probe=j=>get("sensors").events.click({target:{closest(){return {dataset:{probe:j}}}}})
const text=id=>get(id).textContent
assert.equal(text("meter"),"0 / 3")
assert.equal(text("pa"),"50%")
click("guided")
assert.equal(text("meter"),"3 / 3")
assert.equal(text("pa"),"50%")
assert.ok(get("comparison").innerHTML.includes("Hidden"))
click("extra")
assert.equal(text("pa"),"100%")
assert.ok(text("reading-note").includes("detector 6"))
click("raw")
assert.equal(text("pa"),"50%")
click("undo")
assert.equal(text("meter"),"2 / 3")
probe(4)
assert.equal(text("meter"),"2 / 3")
probe(5)
change("budget",7)
for (const j of [0,2,1,6]) probe(j)
assert.equal(text("meter"),"7 / 7")
assert.equal(get("forecast").disabled,true)
change("budget",2)
assert.equal(text("meter"),"2 / 2")
click("pickB")
assert.ok(text("answer").includes("5 of 54"))
assert.ok(text("answer").includes("one more"))
click("pickA")
assert.ok(text("answer").includes("5 of 54"))
click("next")
assert.equal(text("answer"),"")
click("pickA")
assert.ok(text("answer").includes("6 of 54"))
assert.ok(text("answer").includes("optimal"))
console.log(reference.length, "partial assignments,",supported,"supported, 432 forecast disclosures, both grading decisions passed")
