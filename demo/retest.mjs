// Run the page verbatim in Node. The document adapter dispatches real events,
// but has no layout, native widgets or browser navigation.
import assert from "node:assert/strict"
import {readFileSync} from "node:fs"
import {createContext,runInContext} from "node:vm"

const html=readFileSync(new URL("./retest.html",import.meta.url),"utf8")
const oracle=JSON.parse(readFileSync(0,"utf8"))
const script=id=>html.split('id="'+id+'">')[1].split("</script>")[0]
const same=(x,y)=>assert.deepEqual(JSON.parse(JSON.stringify(x)),y)
assert.doesNotMatch(html,/https?:\/\/|\b(?:fetch|XMLHttpRequest)\b/)
same(JSON.parse(script("seeds")),oracle.seeds)
const context=createContext({})
runInContext(script("engine"),context)
const {instrument,specimen}=context
let states=0, runs=0, outputs=0
for(const [i,versions] of oracle.rows.entries()){
  const model=instrument(i+2)
  for(const [v,rows] of versions.entries())for(const [row,word] of rows.entries()){
    assert.equal(model.e+1,word.length)
    for(const [j,actual] of word.entries()){
      assert.equal(model.read(row,j,v),actual)
      outputs++
    }
  }
}
const small=instrument(2)
for(const [mode,records] of oracle.states.entries()){
  const fresh=Boolean(mode)
  for(const [h,counts,denominator,options] of records){
    for(const [budget,verdict,choice] of options){
      same(small.prove(h,budget,fresh),{counts,denominator,verdict})
      assert.equal(small.choose(h,budget,fresh),choice)
      states++
    }
  }
}
assert.throws(()=>small.prove([[small.e,0],[small.e,1]],5,false),/Impossible/)
for(const ref of oracle.runs){
  const {k,budget,redraw}=ref, model=instrument(k)
  same(model.optima(budget,redraw),ref.plans)
  for(const [seed,[history,report,reward]] of ref.runs.entries()){
    const trial=specimen(oracle.seeds,seed,model.names)
    const paid=model.adaptive(trial,budget,redraw)
    const readings=model.replay(trial,paid,redraw)
    same(readings,history)
    same(model.prove(readings,budget,redraw),report)
    assert.equal(Number(report.verdict!=="unresolved"),reward)
    runs++
  }
}
// Independently score the actual policies over every setting stream, including
// unused suffixes. The best forced guess chooses the larger mass in each leaf.
let paths=0
for(const {k,budget,redraw,plans} of oracle.runs){
  const model=instrument(k)
  for(const plan of [plans.adaptive,...plans.fixed]){
    const leaves=new Map()
    const draws=redraw?1<<budget:2
    for(const side of [0,1])for(let row=0;row<model.names;row++)for(let w=0;w<draws;w++){
      const trial={side,row,draws:w.toString(2).padStart(redraw?budget:1,"0")}
      const tests=plan.tests??model.adaptive(trial,budget,redraw)
      assert.ok(tests.length<=budget)
      const key=JSON.stringify(model.replay(trial,tests,redraw))
      if(!leaves.has(key))leaves.set(key,[0,0])
      leaves.get(key)[side]++
      paths++
    }
    const total=2*model.names*draws
    let proofs=0,correct=0
    for(const [a,b] of leaves.values()){
      if(!a||!b)proofs+=a+b
      correct+=Math.max(a,b)
    }
    assert.equal(proofs/total,plan.identified)
    assert.equal(correct/total,plan.guessing)
  }
}

const nodes=new Map()
function parse(fragment){
  const ids=[]
  for(const [,id] of fragment.matchAll(/ id="([^"]+)"/g)){
    assert.ok(!nodes.has(id),"Duplicate id "+id)
    nodes.set(id,new Element(id))
    ids.push(id)
  }
  return ids
}
class Element extends EventTarget {
  constructor(id){
    super()
    this.id=id
    this.value=this.textContent=this.html=""
    this.disabled=false
    this.children=[]
    this.attrs={}
    this.style={setProperty(k,v){this[k]=v}}
    for(const type of ["click","change"])this.addEventListener(type,event=>{
      try{this["on"+type](event)}catch(error){this.failure=error}
    })
  }
  setAttribute(k,v){this.attrs[k]=String(v)}
  scrollIntoView(){this.scrolled=true}
  set innerHTML(text){
    for(const id of this.children)nodes.delete(id)
    this.children=parse(text)
    this.html=text
  }
  get innerHTML(){return this.html}
}
parse(html.split('<script id="engine">')[0])
function el(id){assert.ok(nodes.has(id),"Missing control "+id);return nodes.get(id)}
el("seeds").textContent=script("seeds")
context.document={getElementById:el}
runInContext(script("app"),context)
const read=expression=>runInContext(expression,context)
function click(id){
  const node=el(id)
  assert.ok(!node.disabled,"Disabled control "+id)
  assert.equal(typeof node.onclick,"function",id)
  node.dispatchEvent(new Event("click"))
  if(node.failure)throw node.failure
}
function change(id,n){
  el(id).value=String(n)
  el(id).dispatchEvent(new Event("change"))
  if(el(id).failure)throw el(id).failure
}
function checkHidden(){
  assert.ok(el("truth").hidden)
  for(const id of ["command","answer"])assert.equal(el(id).textContent,"")
}
const [cmd,cli]=oracle.cli
checkHidden()
assert.equal(el("credit").textContent,"5 / 6 spent")
assert.equal(el("pa").textContent,"33.33%")
assert.equal(el("pb").textContent,"66.67%")
assert.equal(el("countA").textContent,"2 / 128 cases")
assert.equal(el("countB").textContent,"4 / 128 cases")
assert.match(el("explain").textContent,/6 matching cases, 4 support B/)
assert.equal(el("addressLabel").textContent,"101 = 5")
assert.match(el("test9").className,/match/)
assert.match(el("plans").innerHTML,/1\/64/)
assert.match(el("plans").innerHTML,/11\/16/)
click("test9")
assert.equal(el("verdict").textContent,"Setup B proved")
assert.ok(el("read").disabled)
assert.equal(el("credit").textContent,cli.result.spent+" / 6 spent")
same(read("model.replay(trial,tests,redraw)"),cli.history)
same(read("model.prove(model.replay(trial,tests,redraw),budget,redraw)"),cli.report)
checkHidden()
click("reveal")
assert.equal(el("command").textContent,cmd)
assert.equal(el("truth").hidden,false)
assert.ok(el("undo").disabled)
click("clear")
checkHidden()
assert.equal(el("credit").textContent,"0 / 6 spent")
click("read");click("read");click("test0");click("test1");click("test2")
assert.equal(el("test0").disabled,true)
click("test4")
assert.equal(el("pb").textContent,"66.67%")
click("undo");click("advance")
assert.equal(el("pb").textContent,"100%")
click("limit2")
assert.match(el("verifier").textContent,/Proof impossible/)
assert.equal(el("pb").textContent,"66.67%")
click("limit1")
assert.equal(el("pa").textContent,"50%")
assert.match(el("verifier").textContent,/Equal laws/)
click("limit3")
assert.equal(el("pb").textContent,"100%")
click("frozen")
assert.equal(el("trace").attrs["aria-label"],"Sensor e returned 0, 0")
assert.equal(el("pa").textContent,"50%")
click("fresh")
assert.equal(el("pb").textContent,"100%")
click("limit2");click("undo");click("test3");click("limit3")
assert.equal(el("credit").textContent,"5 / 6 spent")
click("example")
click("run1")
assert.equal(el("credit").textContent,"6 / 6 spent")
assert.equal(el("pb").textContent,"66.67%")
click("run2")
assert.match(el("tape").innerHTML,/F0/)
assert.equal(el("pb").textContent,"66.67%")
click("run0")
assert.equal(el("pb").textContent,"100%")
assert.ok(el("evidence").scrolled)
click("next")
assert.equal(el("seed").value,"11")
for(const n of ["","x",-1,2.5,128]){
  change("seed",n)
  assert.equal(el("seed").value,"11")
}
// Public controls, hints and evidence must agree for a blank record on every seed.
function snapshot(){
  return [...nodes].filter(([id])=>id!=="seed"&&id!=="seeds").map(([id,element])=>
    [id,element.textContent,element.innerHTML,element.value,element.disabled,element.attrs])
}
const blank=snapshot()
for(let seed=0;seed<oracle.seeds.length;seed++){
  change("seed",seed)
  checkHidden()
  assert.deepEqual(snapshot(),blank)
}
click("next")
assert.equal(el("seed").value,"0")
for(const ref of oracle.runs){
  const {k,budget,redraw,plans}=ref
  change("order",k)
  click(redraw?"fresh":"frozen")
  click("limit"+(budget-k))
  assert.equal(el("limit"+(budget-k)).attrs["aria-pressed"],"true")
  assert.equal(el(redraw?"fresh":"frozen").attrs["aria-pressed"],"true")
  for(const n of [0,10,24,86,127]){
    change("seed",n)
    checkHidden()
    for(const [i,plan] of [plans.adaptive,...plans.fixed].entries()){
      click("run"+i)
      const tests=plan.tests??ref.runs[n][0].map(([j])=>j)
      same(read("tests"),tests)
      assert.equal(el("credit").textContent,tests.length+" / "+budget+" spent")
      assert.match(el("plans").innerHTML,new RegExp(read("fraction("+plan.guessing+")")))
      checkHidden()
    }
  }
}
click("example")
assert.equal(el("credit").textContent,"5 / 6 spent")
console.log(outputs,"response bits,",states,"two-bit states,",runs,"seeded adaptive replays,",
  paths,"policy paths, the CLI example and controls verified in Node.")
