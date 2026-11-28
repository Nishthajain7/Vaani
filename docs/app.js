'use strict';
const $=s=>document.querySelector(s),REPO='https://github.com/Nishthajain7/Vaani',MAXLEN=64;
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const SAMPLES=['kal subah 8 baje alarm laga do','set a reminder at 8 AM','मम्मी को call करो','play Arijit Singh songs on Spotify'];
// Placeholder labels: replaced by models/intent_labels.txt and models/slot_labels.txt when present (one label per line).
let INT=['set_alarm','set_reminder','call_contact','play_music','unknown'];
let TAGS=['O'];['time','date','contact','song','app','message'].forEach(t=>TAGS.push('B-'+t,'I-'+t));
let sess=null,vocab=null;
/* Stage 1: Devanagari to ITRANS (simplified) */
const C={क:'k',ख:'kh',ग:'g',घ:'gh',च:'ch',छ:'Ch',ज:'j',झ:'jh',ट:'T',ठ:'Th',ड:'D',ढ:'Dh',ण:'N',त:'t',थ:'th',द:'d',ध:'dh',न:'n',प:'p',फ:'ph',ब:'b',भ:'bh',म:'m',य:'y',र:'r',ल:'l',व:'v',श:'sh',ष:'Sh',स:'s',ह:'h'};
const V={अ:'a',आ:'A',इ:'i',ई:'I',उ:'u',ऊ:'U',ए:'e',ऐ:'ai',ओ:'o',औ:'au',ऑ:'o'};
const M={'ा':'A','ि':'i','ी':'I','ु':'u','ू':'U','े':'e','ै':'ai','ो':'o','ौ':'au','ॉ':'o','ं':'M','ँ':'M','ः':'H','्':''};
const itrans=w=>{let o='';[...w].forEach((c,i,a)=>{if(c in C){o+=C[c];const n=a[i+1];if(n&&(n in C||n in V))o+='a'}else if(c in V)o+=V[c];else if(c in M)o+=M[c];else o+=c});return o};
const normalize=s=>s.replace(/[\u0900-\u097F]+/g,itrans).replace(/\s+/g,' ').trim();
/* Stage 2: WordPiece */
function pieces(w){
  if(!vocab)return w.length<=4?[w]:w.match(/.{1,4}/g);
  const out=[];let s=0;
  while(s<w.length){let e=w.length,f=null;
    while(e>s){const p=w.slice(s,e);if(vocab.has((s?'##':'')+p)){f=p;break}e--}
    if(!f)return['[UNK]'];out.push(f);s=e}
  return out}
function tokenize(norm){
  // Mirrors the C++/Python tokenizer: words are runs of [A-Za-z0-9:.] with
  // leading/trailing ':' and '.' trimmed (\w alone would split "6:30").
  const words=(norm.match(/[A-Za-z0-9:.]+/g)||[]).map(w=>w.replace(/^[.:]+|[.:]+$/g,'')).filter(Boolean),
    toks=[{t:'[CLS]',w:-1}];
  words.forEach((w,i)=>pieces(w.toLowerCase()).forEach((p,j)=>toks.push({t:j&&p!='[UNK]'?'##'+p:p,w:i,f:!j})));
  toks.splice(MAXLEN-1);toks.push({t:'[SEP]',w:-1});return{words,toks}}
/* Stage 3 fallback: deterministic rule-based simulator */
const sm=a=>{const m=Math.max(...a),e=a.map(x=>Math.exp(x-m)),s=e.reduce((x,y)=>x+y);return e.map(x=>x/s)};
function simulate(words){
  const w=words.map(x=>x.toLowerCase()),t=w.join(' '),s=[0,0,0,0,1],tg=w.map(()=>'O');
  const run=(a,b,ty)=>{for(let i=a;i<=b;i++)tg[i]=(i==a?'B-':'I-')+ty};
  if(/alarm|jaga/.test(t))s[0]+=3;if(/remind|yaad/.test(t))s[1]+=3;
  if(/\b(call|kol|phone|dial)\b/.test(t))s[2]+=3;if(/\b(play|gaana|songs?|bajao)\b/.test(t))s[3]+=3;
  const it=s.indexOf(Math.max(...s));
  w.forEach((x,i)=>{if(/^(kal|aaj|parso|tomorrow|today|tonight)$/.test(x))run(i,i,'date')});
  const d=w.findIndex(x=>/^\d{1,2}(:\d\d)?$/.test(x));
  if(d>-1){let a=d,b=d;if(/^(subah|subha|shaam|raat|dopahar|morning|evening|night)$/.test(w[d-1]||''))a--;if(/^(baje|bje|am|pm)$/.test(w[d+1]||''))b++;run(a,b,'time')}
  if(it==2){const k=w.indexOf('ko');if(k>0)run(0,k-1,'contact')}
  if(it==3){const p=w.indexOf('play'),o=w.findIndex((x,i)=>i>p&&/^(on|par|pe)$/.test(x)),e=w.findIndex((x,i)=>i>p&&/^(songs?|gaane|gaana|on|par|pe)$/.test(x));
    const end=e>-1?e-1:w.length-1;if(end>p)run(p+1,end,'song');if(o>-1&&w[o+1])run(o+1,o+1,'app')}
  return{probs:sm(s),tags:tg}}
/* Out-of-domain gates: mirror of the C++ runtime's src/runtime.cpp gates
   (keep in sync). Reject an utterance that (a) mentions no known command
   keyword, (b) has a top1-top2 logit margin below 1.5, or (c) a softmax
   peak below 0.5. */
const OOD_TRIGGERS=new Set('remind reminder remember recall yaad message messages msg sandesh sms text whatsapp bhejo call dial phone bolo bol inform play gaana gaane gana song songs music bajao baja chalao chala listen sun suna weather mausam mosam forecast barish rain raining rainy dhoop dhup badal monsoon snow snowing hurricane umbrella degrees degree celsius fahrenheit uv temperature garmi thand thandi hawa alarm jaga jagao wake uth utha uthna'.split(' '));
function oneEditApart(a,b){if(a.length>b.length)return oneEditApart(b,a);if(b.length-a.length>1)return false;
  let used=false,i=0,j=0;
  while(i<a.length&&j<b.length){if(a[i]===b[j]){i++;j++;continue}if(used)return false;used=true;if(a.length===b.length)i++;j++}
  return true}
function mentionsCommand(words){for(const w of words){const lw=w.toLowerCase();
  if(OOD_TRIGGERS.has(lw))return true;
  if(lw.length>=4)for(const t of OOD_TRIGGERS){if(t.length>=4&&(lw.startsWith(t)||oneEditApart(lw,t)))return true}}
  return false}
function outOfDomain(logits,words){
  if(!mentionsCommand(words))return true;
  const s=[...logits].sort((x,y)=>y-x);if(s[0]-s[1]<1.5)return true;
  const mx=s[0];let sum=0;for(const v of logits)sum+=Math.exp(v-mx);return 1/sum<0.5}

async function infer(words,toks){
  const feeds={};
  sess.inputNames.forEach(n=>{const d=new BigInt64Array(MAXLEN);
    toks.forEach((k,i)=>{d[i]=/mask/i.test(n)?1n:/type/i.test(n)?0n:BigInt(vocab.get(k.t)??vocab.get('[UNK]')??0)});
    feeds[n]=new ort.Tensor('int64',d,[1,MAXLEN])});
  const o=await sess.run(feeds),il=o.intent_logits.data,sl=o.slot_logits.data,T=TAGS.length,tags=words.map(()=>'O');
  const tk=toks.map((k,i)=>{const p=sm([...sl.slice(i*T,i*T+T)]),b=p.indexOf(Math.max(...p));if(k.f)tags[k.w]=TAGS[b];return{tag:TAGS[b],conf:p[b]}});
  return{probs:sm([...il]),il:[...il],tags,tk}}
const still=matchMedia('(prefers-reduced-motion:reduce)').matches;
let LAST={},raf=0,pi=0;
const DEV={alarm:'अलार्म',call:'कॉल',set:'सेट'};
function noisy(s){return s.split(' ').map(w=>{const r=Math.random(),l=w.toLowerCase();
  if(DEV[l]&&r<.6)return DEV[l];
  if(r<.3&&w.length>3){const i=1+Math.floor(Math.random()*(w.length-2));return w.slice(0,i)+w[i+1]+w[i]+w.slice(i+2)}
  if(r<.6)return w.replace(/[aeiou](?=[^aeiou]*$)/i,m=>m.repeat(3+Math.floor(Math.random()*3)));
  return w}).join(' ')}
const hl=j=>j.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/"([^"]+)":/g,'<span class="k">"$1"</span>:').replace(/: "([^"]*)"/g,': <span class="s">"$1"</span>');
function race(vms,nv,words,fert){cancelAnimationFrame(raf);const QM=1041.5,nq=Math.max(1,Math.round(words*1.54)),t0=performance.now();
  const f=()=>{const t=still?1e9:performance.now()-t0,v=Math.min(1,t/Math.max(vms,1)),q=Math.min(1,t/QM);
    $('#rv').style.width=v*100+'%';$('#rq').style.width=q*100+'%';
    $('#rvt').textContent=`${(v<1?t:vms).toFixed(1)} ms · ${Math.round(v*nv)}/${nv} tok`;
    $('#rqt').textContent=`${(q<1?t:QM).toFixed(0)} ms · ${Math.floor(q*nq)}/${nq} tok`;
    if(q<1)raf=requestAnimationFrame(f)};f();
  $('#rn').textContent=`Vaani finished about ${Math.round(QM/vms)}x sooner. Fertility: Vaani ${fert} (this run) vs Qwen 1.54 (benchmark average). Vaani time is ${LAST.src=='simulated'?'simulated':'measured in this browser'}. The Qwen side replays the benchmark p50 (1041.5 ms); it is not a live LLM call.`}
async function run(){
  const orig=$('#q').value.trim();if(!orig)return;pulse(.8);
  const raw=$('#noise').checked?noisy(orig):orig,norm=normalize(raw),{words,toks}=tokenize(norm);let r,ms,src='simulated';
  if(sess)try{const t0=performance.now();r=await infer(words,toks);ms=performance.now()-t0;src='onnxruntime-web'}catch(e){sess=null;setMode()}
  if(!r){r=simulate(words);ms=4+(norm.length%7)+words.length*.4}
  if(!r.tk)r.tk=toks.map(k=>{const g=k.w<0?'-':k.f?r.tags[k.w]:(r.tags[k.w]=='O'?'O':'I-'+r.tags[k.w].slice(2));return{tag:g,conf:g=='O'?.96:.88}});
  LAST={toks,tk:r.tk,ids:toks.map(k=>vocab?(vocab.get(k.t)??vocab.get('[UNK]')):null),src};
  const top=r.probs.indexOf(Math.max(...r.probs)),slots={};let cur=null;
  r.tags.forEach((g,i)=>{if(g=='O'){cur=null;return}const[p,ty]=g.split('-');
    if(p=='B'||cur!=ty)slots[ty]=(slots[ty]?slots[ty]+' | ':'')+words[i];else slots[ty]+=' '+words[i];cur=ty});
  // Out-of-domain gate (mirror of the C++ runtime): known keyword, confident
// margin and confident peak, or the answer is "unknown" with no slots.
const ood=r.il?outOfDomain(r.il,words):!mentionsCommand(words);
const out=ood?{intent:'unknown',slots:{}}:{intent:INT[top],slots},fert=words.length?((toks.length-2)/words.length).toFixed(2):'0';
if(ood)r.tags=r.tags.map(()=>'O');
  let seg='',i=0;while(i<words.length){const g=r.tags[i];if(g=='O'){seg+=esc(words[i++])+' ';continue}
    const ty=g.slice(2),a=[words[i++]];while(i<words.length&&r.tags[i]=='I-'+ty)a.push(words[i++]);
    seg+=`<mark class="e">${esc(a.join(' '))}<small>${ty}</small></mark> `}
  $('#s1').innerHTML=`<div class="mono">in&nbsp; ${esc(orig)}${raw!=orig?`<br>noisy ${esc(raw)}`:''}<br>out ${esc(norm)}</div>`;
  $('#s2').innerHTML=toks.map((k,i)=>`<button class="chip${k.w>=0&&r.tk[i].tag!='O'?' tag':''}" data-i="${i}">${esc(k.t)}</button>`).join('')+`<p class="note">${toks.length} tokens (with [CLS], [SEP]). Token fertility: <b>${fert}</b> pieces per word. Hover or tap a token to inspect it.</p>`;
  $('#s3').innerHTML=`<span class="badge">${ms.toFixed(1)} ms ${src}</span>`+INT.map((n,i)=>`<div class="row"><span class="mono">${esc(n)}</span><div class="track"><div class="fill${i==top?' top':''}" style="width:${(r.probs[i]*100).toFixed(1)}%"></div></div><span class="v">${(r.probs[i]*100).toFixed(0)}%</span></div>`).join('');
  $('#s4').innerHTML=(ood?'<p class="note">Not one of the 5 supported command families — the runtime reports "unknown" instead of guessing.</p>':'')+`<p class="ents">${seg}</p><pre class="json"><code id="jsonout">${hl(JSON.stringify(out,null,2))}</code></pre><button class="btn" data-copy="#jsonout">Copy JSON</button> `;
  const body=`Input: ${raw}\nNormalized: ${norm}\nTokens: ${toks.map(k=>k.t).join(' ')}\nPredicted: ${JSON.stringify(out)}\nSource: ${src}\n\nWhat I expected:`;
  $('#report').href=`${REPO}/discussions/new?category=ideas&title=${encodeURIComponent('Edge case: '+orig)}&body=${encodeURIComponent(body)}`;
  const st=[...document.querySelectorAll('.stage')];
  if(still)st.forEach(s=>s.classList.remove('dim'));
  else{st.forEach(s=>s.classList.add('dim'));st.forEach((s,k)=>setTimeout(()=>{s.classList.remove('dim');s.classList.add('go');setTimeout(()=>s.classList.remove('go'),450)},120*(k+1)));}
  setTimeout(()=>race(ms,toks.length-2,words.length,fert),still?0:480)}
function setMode(){$('#mode').textContent=sess?'Running the real ONNX model in your browser.':'Simulator mode: add the model files to docs/models/ and serve over HTTP to run the real model.'}
async function boot(){
  try{if(typeof ort=='undefined')throw 0;ort.env.wasm.numThreads=1;
    const[m,v]=await Promise.all([ort.InferenceSession.create('models/vaani_nlu.onnx'),fetch('models/vocab.txt').then(r=>{if(!r.ok)throw 0;return r.text()})]);
    vocab=new Map(v.split(/\r?\n/).filter(Boolean).map((t,i)=>[t,i]));sess=m;
    for(const[f,n,set]of[['intent_labels',5,x=>INT=x],['slot_labels',13,x=>TAGS=x]])try{const r=await fetch(`models/${f}.txt`);if(r.ok){const x=(await r.text()).split(/\r?\n/).filter(Boolean);if(x.length==n)set(x)}}catch(e){}
  }catch(e){sess=null;vocab=null}
  setMode();run()}
/* Architecture explorer */
const NODES=[
['Android / CLI / C caller','Entry points. The CLI is build/vaani_cli. Android apps go through Kotlin, and native code calls the C ABI directly.','LD_LIBRARY_PATH=build ./build/vaani_cli "set a reminder at 8 AM"'],
['VaaniNLU.kt','Kotlin wrapper over the JNI bridge. Loading the model from Android assets is not implemented yet.','VaaniNLU.initialize("vaani_nlu.onnx")\nval result = VaaniNLU.parse("set a reminder at 8 PM")\nval intent = result.getString("intent")\nval slots = result.getJSONObject("slots")'],
['jni_bridge.cpp','Calls the C ABI below and hands the JSON back to Kotlin. vaani_parse() returns a thread-local buffer that stays valid until the next call on that thread. Package libvaani_runtime.so and libnormalizer.so in jniLibs/arm64-v8a/.','bool vaani_init(const char* model_path, const char* vocab_path,\n                const char* intent_labels_path, const char* slot_labels_path);\nconst char* vaani_parse(const char* raw_text);\nvoid vaani_free_result(const char* json_str);\nfloat vaani_get_estimated_latency_ms(void);'],
['libnormalizer.so','normalize_text(): Devanagari to ITRANS plus whitespace cleanup. English words stay as typed. Training uses the same code path.',''],
['WordPiece tokenizer','Splits on non-word characters, lowercases, matches greedily against models/vocab.txt, then adds [CLS] and [SEP]. Max length 64.',''],
['vaani_nlu.onnx','353K-parameter transformer. Two heads: intent_logits [1,5] and slot_logits [1,64,13]. The C++ runtime runs it through ONNX Runtime CPU; this page runs the same model through ONNX Runtime Web (WASM).',''],
['JSON assembler','Takes the argmax of the intent logits and of each token\'s BIO logits, then merges consecutive tags into slot values using the original words.','{"intent": "set_reminder", "slots": {"time": "8 AM"}}']];
const MEM=['in: UTF-8 string. out: JSON string','in: String. out: org.json.JSONObject','in: jstring converted to const char*. out: const char* (thread-local JSON buffer)','in: UTF-8 string. out: normalized UTF-8 string','out: token ids int64 [1,64] = 512 B (padded to 64)','intent_logits [1,5] float32 = 20 B. slot_logits [1,64,13] float32 = 3,328 B. Weights about 1.4 MB at float32 (353K x 4 B)','in: intent argmax + per-token BIO argmax. out: {"intent", "slots"}'];
const EL={4:'ids [1,64]',5:'[1,5] [1,64,13]'},Y=i=>12+i*58;
$('#flow').innerHTML=NODES.map((n,i)=>(i?`<line class="edge" id="e${i}" x1="140" y1="${Y(i-1)+34}" x2="140" y2="${Y(i)}"/>${EL[i-1]?`<text class="el" x="150" y="${Y(i)-6}">${EL[i-1]}</text>`:''}`:'')+`<g class="gn" data-n="${i}" tabindex="0" role="button"><rect x="10" y="${Y(i)}" width="260" height="34" rx="7"/><text x="24" y="${Y(i)+21}">${esc(n[0])}</text></g>`).join('');
function showNode(i){document.querySelectorAll('#flow .gn').forEach((g,k)=>g.classList.toggle('on',k==i));NODES.forEach((_,k)=>{const e=document.getElementById('e'+k);if(e)e.classList.toggle('lit',k<=i)});const n=NODES[i];
  $('#node').innerHTML=`<h3>${esc(n[0])}</h3><p>${esc(n[1])}</p><p class="mono note">${esc(MEM[i])}</p>`+(n[2]?`<pre><code>${esc(n[2])}</code></pre><button class="btn" data-copy="#node pre">Copy</button>`:'')}
$('#flow').onclick=e=>{const g=e.target.closest('[data-n]');if(g)showNode(+g.dataset.n)};
$('#flow').onkeydown=e=>{const g=e.target.closest('[data-n]');if(g&&(e.key=='Enter'||e.key==' ')){e.preventDefault();showNode(+g.dataset.n)}};showNode(0);
/* Benchmark (measured by bench/run_benchmark.py on data/eval_set.jsonl, 100 ASR-noised samples, 2026-11-28) */
const SYS=['raw → Qwen2.5-0.5B','normalized → Qwen2.5-0.5B','Vaani C++ pipeline'];
const BM={'Intent accuracy':[[32.0,32.0,82.0],1,'%'],'Unknown rate':[[0,0,14.0],1,'%'],'Slot exact match':[[1.0,1.0,52.0],1,'%'],'Token fertility':[[1.54,1.63,1.53],0,''],'Latency p50':[[1041.5,981.2,0.8],0,' ms'],'Latency p95':[[1672.4,1413.3,0.9],0,' ms']};
Object.keys(BM).forEach((k,i)=>$('#metrics').insertAdjacentHTML('beforeend',`<button class="btn" data-m="${k}">${k}</button>`));
function showBench(k){const[v,hi,u]=BM[k],mx=Math.max(...v);
  document.querySelectorAll('#metrics .btn').forEach(b=>b.classList.toggle('on',b.dataset.m==k));
  $('#bars').innerHTML=`<p class="note">${hi?'Higher is better':'Lower is better'}</p>`+v.map((x,i)=>`<div class="row"><span>${SYS[i]}</span><div class="track"><div class="fill${i==2?' us':''}" data-w="${x/mx*100}"></div></div><span class="v">${x}${u}</span></div>`).join('');
  requestAnimationFrame(()=>requestAnimationFrame(()=>document.querySelectorAll('#bars .fill').forEach(f=>f.style.width=f.dataset.w+'%')))}
$('#metrics').onclick=e=>{const b=e.target.closest('[data-m]');if(b)showBench(b.dataset.m)};showBench('Intent accuracy');
/* Contributor hub */
[['Announcements','announcements','Releases and project news'],['General','general','Open conversation'],['Ideas','ideas','Propose features and report edge cases'],['Q&A','q-a','Ask how something works'],['Show and tell','show-and-tell','Share what you built with Vaani']]
 .forEach(([n,s,d])=>$('#cards').insertAdjacentHTML('beforeend',`<a href="${REPO}/discussions/categories/${s}"><b>${n}</b><small>${d}</small></a>`));
/* Wiring */
SAMPLES.forEach(s=>{const b=document.createElement('button');b.className='btn';b.textContent=s;b.onclick=()=>{$('#q').value=s;run()};$('#presets').append(b)});
$('#go').onclick=run;$('#q').onkeydown=e=>{if(e.key=='Enter')run()};
$('#mic').onclick=()=>{const R=window.SpeechRecognition||window.webkitSpeechRecognition;
  if(!R){$('#mode').textContent='Speech input is not supported in this browser. Try Chrome or Edge.';return}
  const r=new R();r.lang=$('#lang').value;r.onresult=e=>{$('#q').value=e.results[0][0].transcript;run()};r.onerror=e=>{speaking(false);$('#mode').textContent='Mic error: '+e.error};r.onend=()=>speaking(false);speaking(true);r.start()};
document.body.addEventListener('click',e=>{const b=e.target.closest('[data-copy]');if(!b)return;
  navigator.clipboard.writeText(document.querySelector(b.dataset.copy).innerText).then(()=>{const t=b.textContent;b.textContent='Copied';setTimeout(()=>b.textContent=t,1200)})});
/* Hero canvas, tooltip, shortcuts */
(()=>{const c=$('#wave'),x=c.getContext('2d');let W,H,e=0,t=0,sp=false;
  const rs=()=>{const d=devicePixelRatio||1;W=c.clientWidth;H=c.clientHeight;c.width=W*d;c.height=H*d;x.setTransform(d,0,0,d,0,0)};addEventListener('resize',rs);rs();
  window.pulse=a=>{e=Math.min(1,e+a)};window.speaking=v=>{sp=v};
  const f=()=>{t+=.02;e*=.96;if(sp)e=Math.max(e,.7);x.clearRect(0,0,W,H);const n=Math.floor(W/14);
    for(let i=0;i<n;i++){const u=i/n,a=(Math.sin(u*9+t*2)+Math.sin(u*23-t*3)*.5)*.5,h=4+(.15+e)*Math.abs(a)*H*.7;
      x.fillStyle=`hsla(${35+u*135},75%,60%,${.1+e*.35})`;x.fillRect(i*14,H/2-h/2,5,h)}
    if(!still)requestAnimationFrame(f)};f()})();
const tip=$('#tip');
function showTip(b){const i=+b.dataset.i,k=LAST.toks[i],t=LAST.tk[i],r=b.getBoundingClientRect();
  tip.innerHTML=`<b>${esc(k.t)}</b><br>Vocab ID: ${LAST.ids[i]??'n/a (simulator)'}<br>BIO tag: ${esc(t.tag)}<br>Slot confidence: ${(t.conf*100).toFixed(1)}%${LAST.src=='simulated'?' (simulated)':''}`;
  tip.hidden=false;tip.style.left=Math.max(8,Math.min(r.left,innerWidth-200))+'px';tip.style.top=(r.bottom+6)+'px'}
['mouseover','focusin','click'].forEach(ev=>$('#s2').addEventListener(ev,e=>{const b=e.target.closest('[data-i]');b?showTip(b):tip.hidden=true}));
$('#s2').addEventListener('mouseleave',()=>tip.hidden=true);
$('#q').addEventListener('input',()=>pulse(.15));
document.addEventListener('keydown',e=>{if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()=='k'){e.preventDefault();pi=(pi+1)%SAMPLES.length;$('#q').value=SAMPLES[pi];run()}});
boot();
