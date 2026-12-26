// Exercise the same embedded simulator, policies and event handlers as the page.
import {readFileSync} from "node:fs"
import {createContext, runInContext, runInNewContext} from "node:vm"
import assert from "node:assert/strict"
const html=readFileSync(new URL("./copies.html", import.meta.url),"utf8")
const expected=JSON.parse(readFileSync(0,"utf8"))
const script=id=>html.split('id="'+id+'">')[1].split("</script>")[0]
const same=(value,target)=>assert.deepEqual(JSON.parse(JSON.stringify(value)),target)
const fixture=JSON.parse(script("fixture"))
same(fixture,expected.fixture)
assert.doesNotMatch(html,/https?:\/\//)
const code=script("engine")+"\n"+script("planner")
let paths=0
for(const [i,config] of fixture.items.entries()){
  const model=runInNewContext(code+"\nreplicate(data)",{data:{...fixture,config}})
  const ref=expected.replay[i]
  for(const key of ["best","common","totals"])same(model[key],ref[key])
  for(const {d,mode,...row} of ref.runs){
    same(model.play(d,mode),row)
    paths+=row.results.reduce((n,x)=>n+x.paths.length,0)
  }
}
const elements=new Map()
function add(id){
  assert.ok(!elements.has(id),id)
  elements.set(id,{id,innerHTML:"",textContent:"",disabled:false,style:{},value:"0",attrs:{},
    setAttribute(k,v){this.attrs[k]=v}})
}
for(const tag of html.split('<script type="application/json"')[0].matchAll(/ id="([^"]+)"/g))add(tag[1])
for(let i=1;i<=16;i++)add("copy"+i)
add("fixture");add("threshold")
function el(id){assert.ok(elements.has(id),id);return elements.get(id)}
el("fixture").textContent=script("fixture")
el("dial").value="2"
const ctx=createContext({document:{getElementById:el}})
runInContext(code+"\n"+script("app"),ctx)
const click=id=>{assert.ok(!el(id).disabled,id);el(id).onclick()}
const change=(id,n)=>{el(id).value=String(n);el(id).onchange()}
for(let i=0;i<2;i++){
  click("raw");click("copy2")
  change("pair",i)
  assert.equal(el("total").textContent,i?"8":"10")
  assert.match(el("current").innerHTML,/class="rust"/)
  assert.match(el("corrected").innerHTML,/class="green"/)
  for(const id of ["setting","row","setup"])change(id,1)
  click("lost")
  assert.match(el("corrected").innerHTML,/proved/)
  for(const mode of ["raw","fixed","exact"]){
    click(mode)
    assert.equal(el(mode).attrs["aria-pressed"],"true")
    for(let n=1;n<=16;n++){
      if(n%2)click("copy"+n)
      else{el("dial").value=String(n);el("dial").oninput()}
      const {wins,results}=expected.replay[i].runs.find(t=>t.mode===mode&&(mode!=="raw"||t.d===n))
      assert.equal(el("total").textContent,String(wins))
      assert.equal(el("copy"+n).attrs["aria-pressed"],"true")
      for(const {first} of results)assert.ok(el("sides").innerHTML.includes("Test "+first+" first"))
    }
  }
  click("copy1")
  assert.equal(el("total").textContent,i?"22":"26")
}
console.log(paths,"trajectories, 96 policy and label selections, both reversal examples verified.")
