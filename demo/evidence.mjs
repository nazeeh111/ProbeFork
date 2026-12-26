// Cross-check every reachable public observation against the Python engine.
import {readFileSync} from "node:fs"
import {runInNewContext, createContext, runInContext} from "node:vm"
import assert from "node:assert/strict"
const html=readFileSync(new URL("./evidence.html", import.meta.url),"utf8")
const expected=JSON.parse(readFileSync(0,"utf8"))
const script=id=>html.split('id="'+id+'">')[1].split("</script>")[0]
const same=(actual,target)=>assert.deepEqual(JSON.parse(JSON.stringify(actual)),target)
const config=JSON.parse(script("fixture"))
same(config,expected.config)
const Lab=runInNewContext(script("engine")+"\napparatus(config)",{config})
Lab.settings.forEach((model,i)=>{
  same(model.power,expected.power[i])
  same(model.bits,expected.bits[i])
})
let cells=0,claims=0
for (const side of [0,1]){
  const device=Lab.devices[side],ref=expected.devices[side]
  same(device.openings,ref.openings)
  for(const row of ref.cells){
    const {history,values,...truth}=row
    const live=device.keep(history)
    const evidence=device.report(live)
    same(evidence,truth)
    for(const k of [0,1,2])same(device.best(live,3-history.length,k),values[k])
    const messages=["tie","open",...Lab.names.map(i=>"mask-"+i)]
    const correct=truth.public?"mask-"+truth.names[0]:truth.report==="ambiguous"?"tie":"open"
    assert.deepEqual(messages.filter(x=>Lab.grade(evidence,x)),[correct])
    claims+=messages.length;cells++
  }
}
const nodes=new Map()
function element(id){
  return {id,attrs:{},hidden:false,disabled:false,value:id==="objective"?"0":"",
    textContent:"",innerHTML:"",focus(){},setAttribute(k,v){this.attrs[k]=v}}
}
for(const tag of html.split('<script type="application/json"')[0].matchAll(/ id="([^"]+)"/g)){
  assert.ok(!nodes.has(tag[1]),tag[1])
  nodes.set(tag[1],element(tag[1]))
}
for(const id of ["fixture",...Lab.tests.map(k=>"detector"+k)])nodes.set(id,element(id))
nodes.get("fixture").textContent=script("fixture")
const node=id=>{assert.ok(nodes.has(id),id);return nodes.get(id)}
const click=id=>{assert.ok(!node(id).disabled,id);node(id).onclick()}
const sandbox=createContext({document:{getElementById:node}})
runInContext(script("engine")+"\n"+script("app"),sandbox)
const read=expr=>runInContext(expr,sandbox)
function report(value){
  node("answer").value=value;node("answer").onchange();click("submit")
  assert.ok(!node("review").hidden)
}
same(read("current().names"),[1,4])
click("measure")
same(read("trial.history"),[[1,1],[4,0],[2,0]])
same(read("current().names"),[1])
report("mask-1")
assert.match(node("review").innerHTML,/Report verified/)
click("b")
same(read("current().names"),[1,4])
report("mask-1")
assert.match(node("review").innerHTML,/insufficient proof/)
click("undo")
click("measure")
report("tie")
assert.match(node("review").innerHTML,/Report verified/)
click("example")
click("suggest")
assert.equal(read("trial.selected"),2)
for(const k of [0,1,2]){
  node("objective").value=String(k);node("objective").onchange()
  assert.equal(node("bars").innerHTML.match(/class="pair"/g).length,7)
}
assert.equal(html.includes("http://")||html.includes("https://"),false)
let executions=0
for(const side of [0,1])for(let world=0;world<32;world++){
  read("Math.random=()=>("+world+"+.1)/32")
  click("blind");click(side===0?"a":"b")
  assert.equal(read("trial.hidden"),world)
  assert.ok(node("undo").hidden)
  const dev=Lab.devices[side], history=[]
  for(let d=0;d<3;d++){
    const live=dev.keep(history)
    const j=dev.best(live,3-d)[2]
    click("suggest")
    if(j===null)break
    assert.equal(read("trial.selected"),j)
    click("measure")
    history.push([j,dev.response[world][j]])
    same(read("trial.history"),history)
    assert.ok(node("a").disabled&&node("b").disabled)
  }
  const e=dev.report(dev.keep(history))
  report(e.public?"mask-"+e.names[0]:e.separator===null?"tie":"open")
  assert.match(node("review").innerHTML,/Report verified/)
  executions++
}
console.log("All 336 detector powers and bits agree across three configurations.")
console.log(cells,"distinct nonempty cells,",claims,"verdicts and",executions,"blind trials verified.")
