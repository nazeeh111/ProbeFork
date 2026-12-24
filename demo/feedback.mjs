// Run python -BS -m demo.feedback from the project root.
import assert from "node:assert/strict"
import {readFileSync} from "node:fs"
import {runInNewContext} from "node:vm"

const html=readFileSync(new URL("./feedback.html",import.meta.url),"utf8")
const expected=JSON.parse(readFileSync(0,"utf8"))
const part=id=>html.split('<script id="'+id+'">')[1].split("</script>")[0]
const engine=runInNewContext(part("engine")+"\nBench")
const same=(x,y)=>assert.deepEqual(JSON.parse(JSON.stringify(x)),y)
same(engine.cases,expected.cases)
let count=0
for(const [i,mask] of expected.cases.entries()){
  for(const test of ["x","y"]){
    const live=expected.cases.filter(x=>x.arm===mask.arm&&x[test]===mask[test])
    same(engine.buy(i,test),{arm:mask.arm,bit:mask[test],names:live.map(x=>x.name),
      reward:Number(live.length===1)})
  }
  for(let t=0;t<=60;t++)for(const mode of ["flip","erase"]){
    let correct=0,missing=0
    for(let coin=0;coin<120;coin++){
      const result=engine.message(i,mode,t,coin)
      const chance=engine.posterior(mode,t,result)
      assert.ok(chance>=0&&chance<=1)
      if(result===null){missing++;assert.equal(chance,.5)}
      else{
        if(result===1-mask.arm)correct++
        const posterior=mode==="flip"?(result===1?60+t:60-t)/120:result
        assert.ok(Math.abs(posterior-chance)<1e-14)
      }
      count++
    }
    assert.equal(correct,mode==="flip"?60+t:2*t)
    assert.equal(missing,mode==="flip"?0:120-2*t)
  }
}
for(const [key,curve] of Object.entries(expected.curves)){
  const k=Number(key)
  same(engine.design(k),{n:curve.n,rows:curve.rows})
  for(let t=0;t<=60;t++){
    const value=engine.value(k,t)
    assert.equal(value.best,curve.values[t])
    assert.ok(value.chord>=value.best)
    assert.ok(Number.isSafeInteger(value.best))
    same(value.cost,expected.costs[t])
    for(const [r,s] of value.lines)assert.equal(60*r+t*s,value.best)
    const label=engine.fraction(value.best,60)
    assert.doesNotMatch(label,/NaN|Infinity|undefined/)
  }
}
assert.throws(()=>engine.value(2,4))
assert.throws(()=>engine.value(6,61))
assert.throws(()=>engine.message(1,"reveal",5,0))
assert.throws(()=>engine.buy(4,"x"))
const nodes=new Map()
for(const [,id] of html.matchAll(/\sid="([\w-]+)"/g)){
  assert(!nodes.has(id))
  nodes.set(id,{events:{},style:{},attrs:{},addEventListener(k,fn){this.events[k]=fn},
    setAttribute(k,v){this.attrs[k]=v}})
}
for(const [,id] of html.matchAll(/\sfor="([\w-]+)"/g))assert(nodes.has(id))
const get=id=>nodes.get(id)
let sequence=[0,0]
const mock={
  document:{getElementById:get},
  crypto:{getRandomValues(buf){buf[0]=sequence.shift()??0;return buf}}
}
runInNewContext(part("engine")+"\n;"+part("interface"),mock)
const click=id=>get(id).events.click()
const input=(id,val)=>get(id).events.input({target:{value:String(val)}})
const change=(id,val)=>get(id).events.change({target:{value:String(val)}})
const text=id=>get(id).textContent
assert.equal(text("percent"),"60.66%")
assert.equal(text("strengthLabel"),"1/4")
assert.ok(text("penalty").includes("11/2"))
assert.ok(text("fraction").includes("165"))
assert.ok(text("reading").includes("tie"))
assert.ok(get("candidates").innerHTML.includes("24"))
click("ask")
assert.ok(text("reply").includes("Yes"))
assert.ok(text("pa").includes("62.5%"))
click("buyX")
assert.ok(text("result").includes("mask 0"))
assert(get("ask").disabled&&get("buyY").disabled)
click("buyY")
assert.ok(text("result").includes("mask 0"))
sequence=[2,119]
click("erase")
click("ask")
assert.ok(text("reply").includes("Missing"))
assert.ok(text("pb").includes("50%"))
click("buyX")
assert.ok(text("result").includes("Unresolved"))
click("q60")
assert.equal(text("wrong"),"188 purchases")
assert.equal(text("wrong"),text("missing"))
sequence=[3,41]
click("next");click("ask")
assert.ok(text("pb").includes("100%"))
click("buyY")
assert.ok(text("result").includes("mask 24"))
click("flip")
for(const k of Object.keys(expected.curves)){
  change("order",k)
  for(let i=0;i<=60;i++){
    input(i%2?"strength":"strength2",i)
    assert.equal(get("strength").value,get("strength2").value)
    assert.equal(text("strengthLabel"),text("strengthMirror"))
    assert.equal(text("percent"),expected.curves[k].labels[i])
    assert.match(get("curve").innerHTML,/polyline/)
    assert.doesNotMatch(get("curve").innerHTML,/NaN|Infinity|undefined/)
    assert.ok(parseFloat(get("cost-flip").style.width)<=100)
  }
}
click("q0");assert.ok(text("costNote").includes("zero"))
click("q10");click("q15");click("q20")
assert.equal(text("strengthLabel"),"1/3")
console.log(count,"conditional messages, 366 curve values, 122 costs, four specimens and interactive controls verified")
