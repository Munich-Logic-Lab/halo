'use strict';
const $ = id => document.getElementById(id);
const film=$('film'), base=$('baseFilm'), seek=$('seek');
const clips=window.study.clips;
// Buffer the two short films when served over HTTP. Static preview servers
// sometimes ignore byte ranges, which disables frame seeking in Chrome.
const buffered=new Map();
async function prepareReplay(name){
  if(location.protocol==='file:')return;
  const url='assets/'+name+'.mp4';
  try{
    const response=await fetch(url);
    if(!response.ok)return;
    const blob=await response.blob();
    buffered.set(name,URL.createObjectURL(blob));
    if(mode===name && film.paused && film.currentTime===0){
      film.src=buffered.get(name);
    }
  }catch{ /* The direct MP4 URL remains available. */ }
}
const specs={
  ice:{name:'Deep frozen ocean',end:'Nether Wastes',duration:27,
    notes:'The base model tries to place obsidian, searches for resources and explores the ice. It never reaches the two-block milestone. The trained agent builds above the ice and crosses into the Nether Wastes.',
    cues:[0,.16,.4,.8,1.5,2.1,3,3.8,4.7,6,7.8,9.3,11.8,14.4,16.9,21.5,25.5]},
  jungle:{name:'Sparse jungle',end:'Soul Sand Valley',duration:15.5,
    notes:'At the jungle spawn, the base model spends turns exploring and crafting. Its first completed attempt ends without a portal. The trained agent builds in the clearing and reaches Soul Sand Valley.',
    cues:[0,.15,.4,.75,1.2,1.6,2.2,2.9,3.6,4.3,5.3,6.1,7.1,8.2,9.4,11.3,14.7]}
};
const notes=[
  ['Set an anchor','A cobblestone block gives the frame a fixed starting point above the terrain.'],
  ['Locate the anchor','A scan returns the block coordinates. Every subsequent placement can refer to this point.'],
  ['Start the base','The first obsidian block rests directly on top of the support.'],
  ['Extend the base','A second block makes the floor of a two-block-wide opening.'],
  ['Support the left side','Cobblestone at the corner gives the first pillar a surface to attach to.'],
  ['Support the right side','The opposite corner sits one block beyond the obsidian floor.'],
  ['Start the left pillar','The first vertical block leaves the two interior cells empty.'],
  ['Raise the left pillar','Stacking directly above the previous block keeps the wall in one plane.'],
  ['Finish the left pillar','The left side now spans the full three-block height of the opening.'],
  ['Start the right pillar','The other wall starts above the far support, across the opening.'],
  ['Raise the right pillar','The second block lines up with its counterpart on the left.'],
  ['Finish the right pillar','Both pillars now reach the same height. Only the top edge remains.'],
  ['Set a top corner','A cobblestone support lets the model extend the lintel horizontally.'],
  ['Bridge the opening','One obsidian block reaches in from the upper corner.'],
  ['Close the frame','The tenth obsidian block completes the hollow frame. The opening is two blocks wide and three tall.'],
  ['Light the portal','The model uses flint and steel. The server detects an active portal block.'],
  ['Enter the Nether','The model moves through the opening. The server confirms a change of dimension.']
];
let mode='ice', index=-1, speed=1;
function clock(seconds) {return Math.floor(seconds/60)+':'+String(Math.floor(seconds%60)).padStart(2,'0')}
function describe(r){
  const a=r.args;
  const item=a.block || a.item || a.target;
  const detail='x' in a?', '+[a.x,a.y,a.z].join(', '):a.radius?', radius '+a.radius:'';
  return r.tool+'('+item+detail+')';
}
function renderDiagram(i){
  const a=clips[mode].trace, anchor=a[2].args;
  let scene='<defs><linearGradient id="rift" x2="0.9" y2="1"><stop stop-color="#7144dd"/><stop offset=".46" stop-color="#e4a6ff"/><stop offset="1" stop-color="#8644da"/></linearGradient></defs>';
  const pieces=[];
  for(let n=0;n<a.length;n++){
    if(a[n].tool!=='place')continue;
    const block=a[n].args;
    const col=n?block.z-anchor.z:0, row=n?block.y-anchor.y:-1;
    const x=101+col*26,y=133-25*row;
    const on=n<=i,cobble=block.block==='cobblestone',selected=n===i;
    const face=cobble?'#747689':'#483667',side=cobble?'#46495b':'#291d48',cap=cobble?'#bcbdd1':'#9373cd';
    const b='<g transform="translate('+x+' '+y+')" stroke="'+(selected?'#f7edff':on?'#15131f':'#56536c')+'" stroke-width="'+(selected?'1.45':'.8')+'" '+(on?'':'stroke-dasharray="3 3" opacity=".6"')+'>'+
      '<path d="M0 0h26v25H0Z" fill="'+(on?face:'none')+'"/>'+
      '<path d="M0 0l8-5h26l-8 5Z" fill="'+(on?cap:'none')+'"/>'+
      '<path d="M26 0l8-5v25l-8 5Z" fill="'+(on?side:'none')+'"/>'+
      (on?'<path stroke="none" fill="#ffffff1e" d="M4 4h6v4H4zM10 8h4v4h-4zM17 16h6v5h-6z"/>':'')+'</g>';
    pieces.push({col,row,b,selected})
  }
  if(i>=15)scene+='<rect x="101" y="58" width="52" height="75" fill="url(#rift)"/><path d="M113 65v16h8v8h14v19h-11v16m21-55v7h-8v7m-28 19h8v6" stroke="#fff7" stroke-width="3" fill="none"/>';
  pieces.sort((l,r)=>l.row-r.row||r.col-l.col).forEach(p=>scene+=p.b);
  if(i===1)scene+='<path d="M78 171h84" stroke="#c9afff" stroke-dasharray="4 3"/>';
  if(i===16)scene+='<path d="M118 96l6 6 13-15" stroke="#ffffff" stroke-width="3" fill="none"/>';
  $('frame').innerHTML=scene;
}
function stage(i){
  if(i===index)return;
  index=i;
  $('step').textContent='Turn '+String(i+1).padStart(2,'0')+' / 17';
  $('action').textContent=notes[i][0];
  $('why').textContent=i===16?'Paper confirms the crossing into '+specs[mode].end+'. The agent completes the task in 17 turns.':notes[i][1];
  $('call').textContent=describe(clips[mode].trace[i]);
  $('prev').disabled=i===0;$('next').disabled=i===16;
  [...$('ticks').children].forEach((el,n)=>{el.className=n===i?'active':n<i?'seen':'';el.setAttribute('aria-pressed',String(n===i))});
  renderDiagram(i);
}
function tick(t=film.currentTime){
  seek.value=t;$('time').textContent=clock(t);
  stage(Math.max(0,specs[mode].cues.filter(v=>v<=t+.001).length-1));
}
let pending=null;
function seekTo(t){
  if(film.readyState>=1){
    pending=null;film.currentTime=t;
  }else{
    pending=t;film.preload='auto';
  }
  tick(t);
}
function jump(i){
  film.pause();const t=specs[mode].cues[Math.max(0,Math.min(16,i))];seekTo(t);
}
function change(name){
  film.pause();base.pause();mode=name;index=-1;pending=null;
  const spec=specs[name],clip=clips[name];
  for(const [video,prefix] of [[film,''],[base,'base-']]){
    video.poster='assets/'+prefix+name+'.jpg';
    video.src=(video===film && buffered.get(name))||'assets/'+prefix+name+'.mp4';
  }
  film.playbackRate=speed;
  $('baseNote').textContent=spec.notes;
  $('baseCaption').textContent=clip.baselineTurns+' turns · No entry';
  $('clipMeta').textContent=spec.name+' → '+spec.end+'   ·   '+clip.key.replace(':r',' / repeat ');
  document.querySelectorAll('[data-run]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.run===name)));
  $('steps').replaceChildren();
  clip.trace.forEach((row,i)=>{
    const li=document.createElement('li'),b=document.createElement('button');
    b.textContent=describe(row);b.onclick=()=>{jump(i);$('screen').scrollIntoView({block:'center'})};
    const receipt=document.createElement('small');receipt.textContent=row.response;
    li.append(b,document.createTextNode(notes[i][1]),receipt);$('steps').append(li)
  });
  seek.max=spec.duration;$('length').textContent=clock(spec.duration);tick(0);
}
function play(){
  base.pause();
  if(film.ended)film.currentTime=0;
  film.play().catch(()=>{film.controls=true;$('centerPlay').hidden=true});
}
function toggle(){if(film.paused)play();else film.pause()}
function controls(){
  const show=film.paused;
  $('centerPlay').hidden=!show;
  $('toggle').setAttribute('aria-label',show?'Play':'Pause');
  $('toggle').querySelector('use').setAttribute('href',show?'#play':'#pause');
}
notes.forEach(([title],i)=>{
  const b=document.createElement('button');b.title=(i+1)+' · '+title;b.setAttribute('aria-label',b.title);b.onclick=()=>jump(i);$('ticks').append(b);
});
$('prev').onclick=()=>jump(index-1);$('next').onclick=()=>jump(index+1);
const survivalFilms=[$('survivalFilm'),$('survivalBase')];
$('watch').addEventListener('click',event=>{
  event.preventDefault();
  $('survivalFilm').scrollIntoView({block:'center'});
  $('survivalFilm').currentTime=0;
  $('survivalFilm').play().catch(()=>$('survivalFilm').focus());
});
for(const player of [...survivalFilms,film,base,$('crimson')]){
  player.addEventListener('play',()=>{
    for(const other of [...survivalFilms,film,base,$('crimson')])if(other!==player)other.pause();
  });
}
const checkpoints=[
  ['Oak logs','mined','oak_log','The first attempt to mine iron fails. V5 heads north and harvests oak for planks and sticks.'],
  ['Wooden pickaxe','crafted','wooden_pickaxe','V5 tries to craft without a table, then builds one and collects more planks. The wooden pickaxe lets it mine stone.'],
  ['Stone pickaxe','crafted','stone_pickaxe','The wooden pickaxe cannot mine iron. V5 digs up three cobblestone and crafts a stone pickaxe.'],
  ['Raw iron','mined','iron_ore','V5 mines its first iron ore. It still needs more stone for a furnace and fuel to smelt the ore.'],
  ['First ingot','smelted','iron_ingot','V5 fuels the furnace with oak planks. The baseline uses coal and smelts two ingots in its first batch.'],
  ['Iron pickaxe','crafted','iron_pickaxe','V5 tries to craft with only two ingots. It returns to the furnace for a third and finishes the pickaxe on the next turn.']
];
for(const [title,verb,item,note] of checkpoints){
  const button=document.createElement('button');
  const times=['survival','base-survival'].map(key=>{
    const row=study.survival_replays[key].events.find(x=>x.outcome.includes('ok: '+verb+' ') && x.outcome.split(' ')[5]?.replace(/,$/,'')===item);
    if(!row)throw new Error('Missing survival event '+item);
    return row.turn;
  });
  button.textContent=title;
  button.onclick=()=>{
    for(const el of $('checkpoints').children)el.setAttribute('aria-pressed',String(button===el));
    $('milestoneTurns').textContent='V5 turn '+times[0]+'  /  Base turn '+times[1];
    $('milestoneNote').textContent=note;
  };
  $('checkpoints').append(button);
}
$('checkpoints').firstChild.click();
const pair=[$('leftFilm'),$('rightFilm')];
function restartPair(){
  for(const video of pair){
    video.currentTime=0;
    video.play().catch(()=>{}); // Native controls stay available when autoplay is restricted.
  }
}
$('compareBoth').onclick=()=>{
  film.pause();base.pause();$('crimson').pause();survivalFilms.forEach(el=>el.pause());
  $('duelTitle').textContent=specs[mode].name;
  $('leftEnd').textContent=$('baseCaption').textContent;
  [base,film].forEach((el,i)=>{pair[i].poster=el.poster;pair[i].src=el.src});
  $('duel').showModal();restartPair();
};
$('replayBoth').onclick=restartPair;
const pausePair=()=>pair.forEach(video=>video.pause());
$('closeDuel').onclick=()=>{pausePair();$('duel').close()};
$('duel').oncancel=pausePair;
$('duel').onclose=pausePair;
$('toggle').onclick=toggle;
$('screen').onclick=event=>{if(!film.controls||event.target!==film)toggle()};
$('speed').onclick=()=>{speed=speed===1?1.5:speed===1.5?2:speed===2?.5:1;film.playbackRate=speed;$('speed').textContent=speed+'×'};
$('wide').onclick=async()=>{
  if(document.fullscreenElement){await document.exitFullscreen();return}
  if(film.webkitEnterFullscreen&&!document.fullscreenEnabled){film.webkitEnterFullscreen();return}
  film.controls=true;
  try{await film.requestFullscreen()}catch{film.controls=false;window.open(film.src,'_blank','noopener')}
};
document.addEventListener('fullscreenchange',()=>{film.controls=Boolean(document.fullscreenElement)});
film.onplay=controls;film.onpause=controls;film.onended=controls;
film.ontimeupdate=film.onseeked=()=>tick(pending??film.currentTime);
film.onloadedmetadata=()=>{
  film.playbackRate=speed;seek.max=film.duration;$('length').textContent=clock(film.duration);
  if(pending!==null)seekTo(pending);
};
seek.oninput=()=>seekTo(+seek.value);
document.querySelectorAll('[data-run]').forEach(b=>b.onclick=()=>change(b.dataset.run));
change('ice');
prepareReplay('ice');prepareReplay('jungle');
for(let i=0;i<43;i++){
  const p=document.createElement('i');p.style.cssText='left:'+(62+(i*19%31))+'%;top:'+(27+(i*7%54))+'%;--w:'+(1+i%4)+'px;--dx:'+(i%2?1:-1)*(7+i%27)+'px;--t:'+(4+i%7)+'s;--delay:-'+i*.73+'s';$('sparks').append(p)
}
const svg=s=>'<svg viewBox="0 0 270 112" aria-hidden="true">'+s+'</svg>';
$('samples').innerHTML=svg(Array.from({length:18},(_,i)=>'<rect x="'+(30+(i%9)*24)+'" y="'+(22+Math.floor(i/9)*24)+'" width="18" height="18" rx="2" fill="'+(i<16?'#b59be9':'none')+'"/>').join('')+'<text x="135" y="94">16 train · 2 validation</text>');
$('mix').innerHTML=svg([0,1,2,3].map(i=>'<g transform="translate(40,'+(12+i*25)+')"><rect width="190" height="16" rx="2" fill="#3c3057"/>'+Array.from({length:17},(_,j)=>'<path d="M'+(7+j*11)+' 5v6" stroke="#e2d4ff" stroke-width="3"/>').join('')+'</g>').join(''));
for(const [key,name] of [['base','Base'],['v5','V5 · 4×']]){
  const row=document.createElement('div');row.className='row';row.textContent=name;
  study.portal.forEach((item,i)=>{
    const r=item[key],b=document.createElement('button');
    const status=!r?'Server error':r.root_reached?'Entered the Nether':r.objective>=.1875?'Six-block milestone':r.objective>=.0625?'Two-block milestone':'No milestone';
    b.className='square'+(!r?' fail':r.root_reached?' win':'');b.title=name+' · '+item.id+' · '+status;
    b.setAttribute('aria-label',b.title);b.setAttribute('aria-pressed','false');
    b.onclick=()=>{document.querySelectorAll('.square').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));$('detail').textContent=b.title+(r?' · '+r.turns+' turns':'')};
    row.append(b)
  });$('outcomes').append(row)
}
document.querySelector('.square.win').click();
for(const [key,label] of [['','Single exposure · T = 1'],['-4x','Four exposures · T = 1'],['-4x-temp0','Four exposures · T = 0']]){
  const rows=study.development['dev-portal-sft-verified-v5'+key],n=rows.filter(r=>r.score?.root_reached).length;
  $('bars').insertAdjacentHTML('beforeend','<div class="barhead"><span>'+label+'</span><span>'+n+' / '+rows.length+'</span></div><div class="bar"><i style="width:'+100*n/rows.length+'%"></i></div>')
}
if('IntersectionObserver' in window)new IntersectionObserver(([e],o)=>{if(e.isIntersecting){$('bars').classList.add('show');o.disconnect()}}).observe($('bars'));
else $('bars').classList.add('show');
if(study.confirmation){
  const check=study.confirmation;
  $('confirmation').hidden=false;
  for(const [id,key] of [['baseScore','base'],['v5Score','v5']]){
    const scores=check[key].filter(r=>r.score && check.base.some(b=>b.seed===r.seed && b.score));
    $(id).textContent=scores.filter(r=>r.score.root_reached).length+' / '+scores.length;
  }
  $('checkText').textContent=check.summary;
}
