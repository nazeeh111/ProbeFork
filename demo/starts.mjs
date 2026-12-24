// Run via python -BS -m demo.starts. No browser dependencies or network access.
import assert from "node:assert/strict"
import {readFileSync} from "node:fs"
import {runInNewContext} from "node:vm"

const html=readFileSync(new URL("starts.html",import.meta.url),"utf8")
function script(id) {
  const parts=html.split('<script id="'+id+'"')
  assert.equal(parts.length,2)
  return parts[1].split("</script>")[0].replace(/^[^>]*>/,"")
}
const input=JSON.parse(script("masks"))
const equal=(a,b)=>assert.deepEqual(JSON.parse(JSON.stringify(a)),b)
const {truth,tables}=JSON.parse(readFileSync(0,"utf8"))
const T=runInNewContext(script("engine")+"\nTrees")
const models=input.detectors.map(ps=>T.table(input.sites,ps))
for (let i=0;i<2;i++) {
  equal(models[i].power,tables[i].power)
  equal(models[i].bits,tables[i].bits)
}
const book=T.catalogue(models)
assert.equal(book.count,157500)
assert.equal(book.count,truth.complete_trees)
equal(book.frequencies,truth.common_tree_frequencies)
equal(book.changed,truth.different_labeled_triples)
assert.equal(book.fixed.length,35)
for (const {tests,names} of book.fixed)
  equal(names,truth.best_batches[tests.join("")]||[])
for (const [i,key] of ["A","B"].entries()) {
  const top=truth[key]
  equal(book.openings.map(o=>o[i].score),top.forced)
  equal(T.inspect(models[i],book.best[i].plan).names,top.optimal_sets[0])
  assert.equal(book.best[i].score,Math.max(...top.forced))
  for(const [root,row] of book.openings.entries()) {
    assert.equal(row[i].plan[0],root)
    assert.equal(T.inspect(models[i],row[i].plan).names.length,top.forced[root])
  }
}
assert.throws(()=>T.table(Array(38).fill(input.sites[0]),input.detectors[0]))
assert.throws(()=>T.inspect(models[0],Array(7).fill(0)))
assert.throws(()=>T.change(book.best[0].plan,0,8))
assert.throws(()=>T.change(book.best[0].plan,3,book.best[0].plan[1]))
const elements=new Map(), handlers={}
let active=""
function element(id) {
  if (!elements.has(id)) elements.set(id,{
    innerHTML:"", textContent:"", disabled:false, value:"",
    addEventListener(type,f){handlers[id+"-"+type]=f},
    focus(){active=id}
  })
  return elements.get(id)
}
element("masks").textContent=script("masks")
const document={getElementById:element,addEventListener(type,f){handlers[type]=f}}
const app=runInNewContext(script("engine")+"\n"+script("app")+"\nEditor",{document})
const state=()=>JSON.parse(JSON.stringify(app.state()))
function click(command,id,label="action") {
  handlers.click({target:{closest:()=>({dataset:{command,id},id:label})}})
}
function verify() {
  const plan=state().plan
  const scores=models.map(t=>T.inspect(t,plan).names.length)
  assert.ok(element("comparison").innerHTML.includes("<b>"+scores[0]+"</b>"))
  assert.ok(element("comparison").innerHTML.includes("<b>"+scores[1]+"</b>"))
  const n=truth.common_tree_frequencies[scores.join(",")]
  assert.ok(n>0)
  assert.ok(element("frequency").textContent.startsWith(n.toLocaleString("en-US")+" of 157,500 "))
  assert.equal((element("routes").innerHTML.match(/<button/g)||[]).length,15)
  assert.equal((element("routes").innerHTML.match(/<line /g)||[]).length,14)
}
verify()
assert.equal(state().plan[0],6)
assert.ok(element("readout").innerHTML.includes("Mask 36 identified"))
click("best",0)
assert.equal(state().plan[0],4)
click("undo")
assert.equal(state().plan[0],6)
assert.equal(element("undo").disabled,true)
assert.equal(active,"node-0")
click("fixed")
verify()
for (let n=0;n<35;n++) {
  click("triple",n)
  verify()
  for (const t of models) equal(T.inspect(t,state().plan).names,[...book.fixed[n].names])
}
let edits=0
for (let i=0;i<7;i++) {
  click("node",i)
  for (let j=0;j<7;j++) {
    const start=state()
    if (T.path(i).some(p=>start.plan[p.node]===j)) {
      assert.throws(()=>T.change(start.plan,i,j))
      continue
    }
    click("change",j)
    verify()
    assert.equal(state().plan[i],j)
    if (start.plan[i]!==j) click("undo")
    equal(state(),start)
    edits++
  }
}
for (let i=7;i<15;i++) {
  click("node",i)
  assert.ok(element("selection").innerHTML.includes("Masks still possible"))
  verify()
}
for (let root=0;root<7;root++) {
  click("node",0)
  click("change",root)
  for (let k=0;k<2;k++) {
    click("complete",k)
    verify()
    assert.equal(state().plan[0],root)
    for(let i=0;i<38;i++) {
      handlers["mask-change"]({target:{value:String(i)}})
      assert.equal(state().mask,i)
      assert.ok(element("readout").innerHTML.includes("Power B"))
      for (let m=0;m<2;m++) {
        const t=tables[m], bits=t.bits[i], p=state().plan
        const j=p[0], l=p[1+bits[j]], h=p[3+2*bits[j]+bits[l]]
        const tag=[j,l,h].map(a=>a+"→"+bits[a]).join(" / ")
        const addresses=t.bits.filter(b=>[j,l,h].every(a=>b[a]===bits[a]))
        const label=addresses.length===1?"Mask "+i+" identified":addresses.length+" masks remain"
        assert.ok(element("readout").innerHTML.includes("AB"[m]+" · "+tag))
        assert.ok(element("readout").innerHTML.includes(">"+label+"</span>"))
      }
    }
  }
}
console.log("Matched 128 batches, 157,500 strategies, 14 optimal completions,",
  edits,"legal edits and 1,064 individual mask traces.")

// Evaluate the score rule directly and through the buttons that load its plans.
for (const mode of [0,1,0,1]) {
  click("scope",mode,"scope-"+mode)
  assert.equal(active,"scope-"+mode)
  assert.equal(element("signal-total").textContent,(mode ? 7 : 6)+" of 76 cases identified")
  assert.ok(element("signal-mode").innerHTML.includes('aria-pressed="true"'))
  for (const [i,t] of models.entries()) {
    const candidate=T.contextual(t,Boolean(mode))
    assert.equal(candidate.clue,13-i)
    assert.equal(candidate.plan[0],mode && i ? 6 : 4)
    assert.equal(candidate.solved,mode && i ? 4 : 3)
    assert.equal(candidate.signal,Boolean(mode && i))
    assert.ok(element("signal-result").innerHTML.includes("Sum "+(13-i)+" · "))
    click("signal",i,"load-signal-"+i)
    equal(candidate.plan,state().plan)
    assert.equal(active,"node-0")
    verify()
    const changed={bits:t.bits.slice().reverse().map(row=>row.slice().reverse().map(bit=>1-bit))}
    const swapped=T.contextual(changed,Boolean(mode))
    assert.equal(swapped.clue,candidate.clue)
    assert.equal(swapped.plan[0],6-candidate.plan[0])
    assert.equal(swapped.solved,candidate.solved)
  }
}
assert.throws(()=>T.contextual({bits:Array(38).fill(Array(7).fill(0))},true))
console.log("Verified both context policies and all four tree-loading controls.")
