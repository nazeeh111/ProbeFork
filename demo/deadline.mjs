// Run with python -BS -m demo.deadline. Test the scripts, including their
// event handling, without dependencies on a server or a graphical browser.
import assert from "node:assert/strict"
import {readFileSync} from "node:fs"
import {runInNewContext} from "node:vm"

const html=readFileSync(new URL("deadline.html",import.meta.url),"utf8")
function source(id) {
  const entries=html.split('<script id="'+id+'"')
  assert.equal(entries.length,2)
  return entries[1].split("</script>")[0].replace(/^[^>]*>/,"")
}
const raw=JSON.parse(source("masks"))
const expected=JSON.parse(readFileSync(0,"utf8"))
const L=runInNewContext(source("engine")+"\nLine")
const equal=(a,b)=>assert.deepEqual(JSON.parse(JSON.stringify(a)),JSON.parse(JSON.stringify(b)))
const first=L.FULL
const key=(a,b,h)=>(h*2**24+a)*2**24+b
let states=0,actions=0,runs=0
for (const [side,ref] of expected.entries()) {
  const t=L.compile(raw,side)
  equal(t.columns,ref.columns)
  equal(t.signals,ref.signals)
  assert.throws(()=>L.compile({...raw,sites:Array(24).fill(raw.sites[0])},side))
  for (const [mode,values] of ref.modes.entries()) {
    const s=L.planner(t,Boolean(mode))
    const lookup=new Map(values.map(([a,b,h,v])=>[key(a,b,h),v]))
    assert.equal(lookup.size,values.length)
    for (const [a,b,h,v] of values) {
      states++
      assert.equal(s.value(a,b,h),v)
      const offers=s.options([a,b],h)
      if (offers.length) assert.equal(offers[0].q,v)
      const seen=new Set()
      for (const {d,j,parts,wins,q} of offers) {
        assert.ok(!seen.has(6*d+j))
        seen.add(6*d+j)
        for (const bit of [0,1]) {
          const masks=[a,b]
          masks[d]&=bit ? t.columns[j] : ~t.columns[j]
          assert.equal(parts[bit][0],masks[0])
          assert.equal(parts[bit][1],masks[1])
          assert.equal(wins[bit],lookup.get(key(...masks,h-1)))
        }
        assert.equal(q,wins[0]+wins[1])
        actions++
      }
      for (const [d,x] of [a,b].entries()) t.columns.forEach((c,j)=>{
        const allowed=Boolean(h && (x&c) && (x&~c) && (!mode || !d || L.count(a)===1))
        assert.equal(seen.has(6*d+j),allowed)
      })
    }
    const open=(i,j)=>L.trial(t,s,[i,j])
    assert.throws(()=>open(24,23))
    assert.throws(()=>open(2.1,0))
    const empty=open(1,2)
    equal(empty.state(),open(4,7).state())
    empty.finish()
    assert.equal(empty.state().verdict,"unresolved")
    assert.throws(()=>empty.buy(0,0))
    assert.throws(()=>empty.finish())
    let successes=0
    for (let i=0;i<24;i++) for (let j=0;j<24;j++) {
      const g=open(i,j)
      let obs=g.state()
      assert.equal(obs.truth,null)
      assert.throws(()=>g.buy(0,6))
      if (mode) assert.throws(()=>g.buy(1,1))
      while (obs.verdict==="active") {
        const p=obs.available[0]
        assert.ok(obs.h>0)
        const bit=g.buy(p.d,p.j)
        assert.equal(bit,(ref.columns[p.j] >> [i,j][p.d])&1)
        assert.throws(()=>g.buy(p.d,p.j))
        const next=g.state()
        assert.equal(next.h,obs.h-1)
        assert.equal(next.live[0],p.parts[bit][0])
        assert.equal(next.live[1],p.parts[bit][1])
        assert.ok(next.candidates[0].includes(i) && next.candidates[1].includes(j))
        obs=next
      }
      assert.equal(obs.history.length,9-obs.h)
      equal(obs.truth,[i,j])
      if (obs.verdict==="identified") {
        equal(obs.candidates,[[i],[j]])
        successes++
      } else {
        assert.equal(obs.verdict,"unresolved")
        assert.equal(obs.h,0)
        assert.ok(L.size(obs.live)>1)
      }
      assert.throws(()=>g.buy(0,0))
      assert.throws(()=>g.finish())
      runs++
    }
    assert.equal(successes,s.value(first,first,9))
    console.log("AB"[side],mode ? "serial" : "switching",successes,"of 576 accepted pairs")
  }
}
console.log(states,"decision and terminal states,",actions,"actions,",runs,"completed trials")

const elements=new Map()
const handlers=new Map()
const element=id=>{
  if (!elements.has(id)) elements.set(id,{
    id, textContent:"", innerHTML:"", focus(){}, setAttribute(k,v){this[k]=v},
    showModal(){this.open=true}, close(){this.open=false}
  })
  return elements.get(id)
}
element("masks").textContent=source("masks")
const document={
  getElementById:element,
  addEventListener(k,f){handlers.set(k,f)}
}
const math=Object.create(Math)
math.random=()=>0.5
runInNewContext(source("view"),{Line:L,Math:math,document})
const click=(op,i=0)=>{
  const target={closest:()=>({dataset:{do:op,id:String(i)}})}
  handlers.get("click")({target})
}
const markup=id=>element(id).innerHTML
assert.match(markup("totals"),/364.+360.+390.+384/)
assert.match(markup("score"),/390.+576/)
assert.equal(markup("device0").match(/data-do="mask"/g).length,24)
click("select",11)
assert.match(element("buy").textContent,/II · D5/)
click("buy")
assert.equal(element("budget").textContent,"8 left")
click("arm",1)
assert.equal(element("budget").textContent,"9 left")
click("select",0)
click("best")
assert.equal(element("best").disabled,true)
click("arm",0)
assert.equal(element("budget").textContent,"8 left")
click("reset")
assert.equal(element("budget").textContent,"9 left")
click("mask",23)
assert.ok(element("inspect").open)
assert.match(markup("content"),/Mask 23/)
assert.equal(markup("content").match(/scope="row"/g).length,6)
click("close")
click("replay")
assert.ok(!element("inspect").open)
click("stop")
assert.equal(element("goal").textContent,"Unresolved")
assert.match(markup("preview"),/12.*12/)
click("example")
for (const side of [0,1]) {
  click("arm",side)
  for (let k=0;k<9 && !element("buy").hidden;k++) click("buy")
  assert.equal(element("goal").textContent,"Both identified")
  click("replay")
  assert.match(markup("content"),/Finish I first.+pairs left.+Allow switches.+Identified/)
  click("close")
}
click("new")
assert.equal(element("budget").textContent,"9 left")
console.log("Page controls, hidden pair, example and strategy replays passed")
