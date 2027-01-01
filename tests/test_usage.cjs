const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('src/podmemory/static/usage.js','utf8');

function page(store, day, profile = {}) {
  const calls = [];
  const box = new EventTarget();
  const document = Object.assign(new EventTarget(), { visibilityState:'visible', getElementById:()=>box });
  vm.runInNewContext(source, {
    document, navigator:profile, crypto: require('node:crypto').webcrypto,
    location:{hash:''}, Date:class extends Date { static now(){return day*86400000;} },
    localStorage:{ getItem:k=>store.get(k), setItem:(k,v)=>store.set(k,v),removeItem:k=>store.delete(k) },
    fetch:(path, options)=>{calls.push({path,options}); return Promise.resolve();},
  });
  document.dispatchEvent(new Event('DOMContentLoaded'));
  document.dispatchEvent(new Event('pm:cards'));
  return {calls,box,document};
}

test('rotating daily id and local cohort age, no browser credentials', () => {
  const store=new Map();
  const results=[100,100,101,107,108].map(day=>{
    const {calls}=page(store,day);
    assert.equal(calls.length,2);
    assert.equal(calls[0].path,'/api/usage');
    assert.equal(calls[0].options.credentials,'omit');
    assert.equal(calls[0].options.referrerPolicy,'no-referrer');
    return JSON.parse(calls[1].options.body);
  });
  assert.deepEqual(results.map(r=>r.cohort),['first','first','d1','d7','other']);
  assert.equal(results[0].day_id,results[1].day_id);
  assert.notEqual(results[0].day_id,results[2].day_id);
});

test('automated clients, privacy signals and opt-out stay silent',()=>{
  const store=new Map();
  for(const p of [{webdriver:true},{globalPrivacyControl:true},{doNotTrack:'1'}]){
    assert.equal(page(store,100,p).calls.length,0);
  }
  assert.equal(store.size,0);
  const {box}=page(store,100);
  box.checked=true;
  box.dispatchEvent(new Event('change'));
  assert.equal(page(store,101).calls.length,0);
});

test('invalid cache data never leaves the browser',()=>{
  const store=new Map([['pm.stats.day', JSON.stringify({day:100,first:100,id:'sensitive'})]]);
  const {calls}=page(store,100);
  assert.ok(calls.every(call=>!call.options.body.includes('sensitive')));
});

test('storage quota cannot undo opt-out in the current tab',()=>{
  const store=new Map();
  const {box,calls,document}=page(store,100);
  store.set=()=>{throw Error('quota');};
  box.checked=true;
  box.dispatchEvent(new Event('change'));
  document.dispatchEvent(new Event('visibilitychange'));
  assert.equal(calls.length,2);
});
