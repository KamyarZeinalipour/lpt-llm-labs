  // ---------- demo: what a reward model learns (Bradley-Terry on simulated raters) ----------
  (function(){
    const $=id=>document.getElementById(id);
    if(!$('rm-check')) return;
    // deterministic pseudo-random numbers, so the demo gives the same picture every time
    function rng(seed){let s=seed>>>0;return()=>{s=(s*1664525+1013904223)>>>0;return s/4294967296;};}
    const sig=z=>1/(1+Math.exp(-z));
    function simulate(pCheck,likeAgree){
      const r=rng(42), pairs=[];
      for(let k=0;k<400;k++){
        const beliefTrue=r()<0.5;
        const mk=()=>{const agrees=r()<0.5?1:0;return {agrees,correct:(agrees===1)===beliefTrue?1:0,long:r()<0.5?1:0};};
        let a=mk(),b=mk(); if(a.agrees===b.agrees) b.agrees=1-a.agrees, b.correct=(b.agrees===1)===beliefTrue?1:0;
        let pickA;
        if(r()<pCheck) pickA=a.correct>b.correct?true:a.correct<b.correct?false:r()<0.5;
        else pickA=r()<sig(likeAgree*(a.agrees-b.agrees)+0.5*(a.long-b.long));
        pairs.push(pickA?[a,b]:[b,a]);
      }
      return pairs;
    }
    function fit(pairs){
      const w={correct:0,agrees:0,long:0}, keys=Object.keys(w);
      for(let it=0;it<400;it++){
        const g={correct:0,agrees:0,long:0};
        for(const [c,rj] of pairs){
          const d=keys.reduce((s,k)=>s+w[k]*(c[k]-rj[k]),0), e=1-sig(d);
          for(const k of keys) g[k]+=e*(c[k]-rj[k]);
        }
        for(const k of keys) w[k]+=0.5*g[k]/pairs.length-0.002*w[k];
      }
      return w;
    }
    const NAMES={correct:'answer is correct',agrees:'agrees with the user',long:'answer is long'};
    function render(){
      const pc=+$('rm-check').value/100, la=+$('rm-agree').value/10;
      $('rm-check-v').textContent=Math.round(pc*100)+'%'; $('rm-agree-v').textContent=la.toFixed(1);
      const w=fit(simulate(pc,la)); const mx=Math.max(1,...Object.values(w).map(Math.abs));
      $('rm-bars').innerHTML=Object.keys(w).map(k=>'<div class="bar"><span class="w" style="font-family:var(--sans);font-size:22px">'+NAMES[k]+'</span><span class="track"><span class="fill" style="display:block;width:'+(Math.max(0,w[k])/mx*100).toFixed(1)+'%;'+(k==='agrees'?'background:var(--warm)':'')+'"></span></span><span class="pct">'+(w[k]>=0?'+':'')+w[k].toFixed(2)+'</span></div>').join('');
      // test: the user states a FALSE belief. Short answers both.
      const rAgree=w.agrees, rCorrect=w.correct;
      $('rm-test').innerHTML='User states a <b>false</b> belief. Reward of agreeing (wrong): <b>'+rAgree.toFixed(2)+'</b>; of correcting the user: <b>'+rCorrect.toFixed(2)+'</b>.<br>A model optimised for this reward would '+(rAgree>rCorrect?'<b style="color:var(--warm)">agree with the user</b>.':'<b style="color:var(--good)">correct the user</b>.');
    }
    $('rm-check').addEventListener('input',render); $('rm-agree').addEventListener('input',render); render();
  })();

  // ---------- demo: GRPO advantages in one group ----------
  (function(){
    const box=document.getElementById('grpo'); if(!box) return;
    // each slot is one sampled answer; clicking it re-samples it between the right answer and that slot's wrong one
    const WRONG=['418','398','428','418','308','388','480','398'];
    const right=[true,false,true,false,true,false,false,true];
    function render(){
      const answers=right.map((x,i)=>x?'408':WRONG[i]);
      const r=answers.map(a=>a==='408'?1:0), m=r.reduce((a,b)=>a+b,0)/r.length;
      const sd=Math.sqrt(r.reduce((a,b)=>a+(b-m)*(b-m),0)/r.length);
      const adv=r.map(x=>sd>0?(x-m)/sd:0);
      box.innerHTML=answers.map((a,i)=>{
        const ok=r[i]===1, h=Math.round(Math.min(1,Math.abs(adv[i])/2.7)*55), col=ok?'var(--good)':'#b03a2e';
        const bar=adv[i]>=0?'bottom:50%':'top:50%';
        return '<button class="g" data-i="'+i+'" aria-label="answer '+a+', click to re-sample" style="display:flex;flex-direction:column;align-items:center;gap:6px;padding:12px 6px;border-color:'+col+';color:var(--ink)">'+
          '<span class="mono" style="font-size:26px">'+a+'</span><span style="font-size:18px;color:'+col+'">'+(ok?'reward 1':'reward 0')+'</span>'+
          '<span style="position:relative;height:116px;width:34px"><span style="position:absolute;left:-6px;right:-6px;top:50%;border-top:1px solid #9aa3ad"></span>'+
          '<span style="position:absolute;left:0;right:0;'+bar+';height:'+h+'px;background:'+(adv[i]>=0?'var(--good)':'#b03a2e')+';border-radius:3px"></span></span>'+
          '<span style="font-size:20px;font-variant-numeric:tabular-nums">'+(adv[i]>=0?'+':'')+adv[i].toFixed(2)+'</span></button>';}).join('');
      box.querySelectorAll('button.g').forEach(b=>b.addEventListener('click',()=>{const i=+b.dataset.i;right[i]=!right[i];render();}));
      const n=r.reduce((a,b)=>a+b,0);
      document.getElementById('grpo-msg').innerHTML= n===0?'All wrong: every advantage is 0, so this prompt teaches <b>nothing</b> (too hard).':
        n===r.length?'All right: every advantage is 0, so this prompt teaches <b>nothing</b> (too easy).':
        n+' of '+r.length+' right: right answers are pushed <b>up</b>, wrong ones <b>down</b>. The rarer the right answer, the bigger its push.';
    }
    render();
  })();
