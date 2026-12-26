// Run python -BS -m demo.clarify from the repository root.
import {readFileSync} from "node:fs"
import assert from "node:assert/strict"
import {runInNewContext} from "node:vm"
const html=readFileSync(new URL("./clarify.html",import.meta.url),"utf8")
const expected=JSON.parse(readFileSync(0,"utf8"))
const section=id=>html.split('<script id="'+id+'">')[1].split("</script>")[0]
const same=(value,expected)=>assert.deepEqual(JSON.parse(JSON.stringify(value)),expected)
const Lab=runInNewContext(section("engine")+"\nLab")
let paths=0
assert.equal(Lab.data.length,8)
for(const row of Lab.range(16)){
  const sites=Lab.holes(row).sort(([x,y],[s,t])=>x-s||y-t)
  same(sites,expected.geometry[row])
}
for(const t of Lab.data){
  const ref=expected.records[t.index]
  same(t.words,ref.words)
  same(t.starts,ref.starts)
  same([t.best.solved,t.best.cost],ref.best)
  same(t.roots.map(r=>[r.solved,r.cost]),ref.roots)
  same(t.bits.slice(1),ref.message)
  for(const j of Lab.tests)for(const i of Lab.range(16)){
    same(Lab.route(t.index,j,i),ref.traces[j][i])
    paths++
  }
}

for(const size of [3,8]){
  const answers=[]
  for(const mask of Lab.range(32)){
    const result=Lab.compare(mask,size)
    const clashes=[]
    for(let i=0;i<size;i++)for(let j=0;j<i;j++){
      const a=Lab.data[i], b=Lab.data[j]
      if(Lab.axes[mask].some(t=>a.bits[t]!==b.bits[t])) continue
      if(a.best.solved!==b.best.solved) clashes.push([i,j])
    }
    assert.equal(result.conflict===null,clashes.length===0)
    if(!result.conflict){
      answers.push(Lab.axes[mask].length)
      for(let i=0;i<size;i++)for(let j=0;j<i;j++){
        if(result.replies[i]!==result.replies[j])continue
        const view=n=>expected.records[n].roots
        same(view(i),view(j))
      }
    }
  }
  assert.equal(Math.min(...answers),size===3?2:4)
  assert.equal(Lab.axes[Lab.shortest(size)].length,Math.min(...answers))
  assert.equal(Lab.compare(Lab.shortest(size),size).conflict,null)
}

const nodes=new Map()
function install(markup){
  for(const [,id] of markup.matchAll(/\sid="([\w-]+)"/g)){
    if(nodes.has(id))continue
    nodes.set(id,{
      attrs:{},events:{},textContent:"",markup:"",className:"",disabled:false,
      set innerHTML(s){ this.markup=s; install(s) },
      get innerHTML(){return this.markup},
      setAttribute(k,v){ this.attrs[k]=String(v) },
      addEventListener(k,f){ this.events[k]=f },
    })
  }
}
install(html.split('<script id="engine">')[0])
const get=id=>nodes.get(id)
const fire=id=>get(id).events.click()
const ui=runInNewContext(section("interface")+"\nBench",{Lab,document:{getElementById:get}})
same(ui.state(),{scope:8,chosen:0,menu:1,opening:0,row:10})
assert.match(get("result").innerHTML,/still look alike/)
assert.match(get("verdict").textContent,/Identified #10/)
for(const n of [8,3]){
  fire(n===8?"all":"phase")
  for(const i of Lab.range(32)){
    const diff=i^ui.state().chosen
    for(const j of Lab.axes[diff])fire("q"+j)
    assert.equal(ui.state().chosen,i)
    assert.equal(get("result").className==="summary good",!Lab.compare(i,n).conflict)
    assert.equal(get("records").innerHTML.split("<tr ").length,n+1)
  }
  fire("best")
  assert.match(get("result").innerHTML,/reached the minimum/)
  fire("clear")
  assert.equal(get("clear").disabled,true)
}
fire("all")
let exercises=0
for(const i of Lab.range(8)){
  get("menu").events.change({target:{value:String(i)}})
  for(const j of Lab.tests){
    fire("t"+j)
    for(const r of Lab.range(16)){
      fire("r"+r)
      const trace=expected.records[i].traces[j][r]
      assert.equal(ui.state().row,r)
      assert.match(get("tree").innerHTML,/class="trail"/)
      assert.doesNotMatch(get("tree").innerHTML,/NaN|undefined|Infinity/)
      assert.equal(get("probe").innerHTML.includes("<svg"),i<3)
      assert.equal(get("verdict").textContent.includes("Identified"),trace.live.length===1)
      if(trace.separator!==null) assert.ok(get("left").textContent.includes("Test "+trace.separator))
      exercises++
    }
  }
  fire("opt")
  assert.equal(ui.state().opening,Lab.data[i].best.test)
}
fire("phase")
assert.equal(ui.state().menu,1)
console.log("Eight tables, 4,608 aperture sites, 64 message selections,",paths,
            "reference histories and",exercises,"interactive traces verified.")
