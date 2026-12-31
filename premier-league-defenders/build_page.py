"""Build a single HTML file from the checked-in results. No server is needed."""
import json
from players import ROOT, OUT, FEATURES, TARGETS, LABELS, NAMES, cases, make_history, split
import pandas as pd


def arrays(frame, cols, decimals=6):
    return frame[cols].round(decimals).to_numpy().tolist()


def payload():
    shape = pd.read_csv(OUT/"shapes.csv")
    info = pd.read_csv(OUT/"information.csv")
    broad = pd.read_csv(OUT/"broad_ranges.csv")
    info = info.merge(broad[["target","name","broad_low","broad_high"]],how="left",on=["target","name"])
    pred = pd.read_csv(OUT/"player_effects.csv")
    pred = pred[pred.scored].set_index(["model","target","id"])
    _,test = split(cases(make_history()),2025)
    test = test[test.scored].sort_values("player")
    models = ["EBM","iEBM-style"]
    data = dict(names=NAMES,labels=LABELS,features=FEATURES,models=models,shapes={},
                checks={},players=[])
    for i,model in enumerate(models):
        for j,t in enumerate(TARGETS):
            for k,f in enumerate(FEATURES):
                s=shape[(shape.target==t)&(shape.model==model)&(shape.feature==f)]
                data["shapes"][f"{i}-{j}-{k}"] = arrays(s,["left","right","effect","p025","p975","rows"])
                if i==0:
                    a=info[(info.target==t)&(info.name==f)]
                    data["checks"][f"{j}-{k}"]=arrays(a,["gain","p025","p975","broad_low","broad_high"])[0]
    for _,p in test.iterrows():
        scores=[]
        for t in TARGETS:
            a = pred.loc[("EBM",t,p.id)]
            b = pred.loc[("iEBM-style",t,p.id)]
            scores.append([round(float(v),6) for v in [a.prediction,b.prediction,a.observed]])
        data["players"].append(dict(id=int(p.id),name=p.player,team=p.club,x=[round(float(x),7) for x in p[FEATURES]],
                                    scores=scores))
    return json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Three defenders, 44 interceptions</title>
<style>
:root{--ink:#142f43;--teal:#036653;--light:#d4eee6;--muted:#526778;--orange:#a53c11;--paper:#f5f7f4;--blue:#205799;--line:#dbe3e3}
*{box-sizing:border-box}body{margin:0;background:var(--paper);font:16px/1.53 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;color:var(--ink);font-variant-numeric:tabular-nums}
header{background:#102c40;color:#f6f6ec;padding:40px 0 45px}header>div,main,footer{width:min(1030px,92%);margin:auto}header>div{position:relative}
.eyebrow{font:700 12px/1.45 ui-monospace,monospace;letter-spacing:.1em;text-transform:uppercase;color:var(--teal)}
header .eyebrow{color:#90d7cb}header p{max-width:705px;margin:14px 0 0;color:#e0ecf0;font-size:18px}h1{font-size:clamp(36px,5vw,59px);line-height:1.1;letter-spacing:-.048em;margin:18px 0 12px}h1 span{color:#b6e8a5}
h2{font-size:clamp(26px,3vw,35px);letter-spacing:-.035em;line-height:1.12;margin:8px 0 16px}h3{font-size:21px;line-height:1.25;margin:5px 0}p{margin:10px 0 15px;max-width:850px}
section{margin:37px 0 48px}section+section{padding-top:33px;border-top:1px solid #cdd9d8}
table{width:100%;border-collapse:collapse;text-align:right}th,td{padding:12px 12px;border-bottom:1px solid var(--line);vertical-align:middle}th:first-child,td:first-child{text-align:left}th{font-size:13px;color:var(--muted)}tbody tr:last-child td{border-bottom:0}
.small,small,footer{color:var(--muted);font-size:14px}b,th,strong{font-weight:680}.box,.scroll{background:#fff;border:1px solid var(--line);border-radius:14px;padding:20px}.scroll{padding:6px 10px;overflow:auto;margin:16px 0}tr.focus{background:#edf8f3}td.best{font-weight:750;color:var(--teal);background:#e3f4ed}
.controls{display:grid;grid-template-columns:1fr 1.2fr 1.3fr .84fr;gap:12px;margin:22px 0 15px}
label{display:block;font-weight:650;color:var(--muted);font-size:13px}select{width:100%;appearance:auto;background:white;border:1px solid #bacbce;color:var(--ink);font:550 15px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;border-radius:8px;padding:12px 8px;margin-top:6px}
button{font-family:inherit;font-size:14px;font-weight:600;color:var(--teal);background:#fff;border:1px solid #8dafaa;border-radius:8px;cursor:pointer;padding:9px 12px}button:hover{background:#dff2ec}*:focus-visible{outline:3px solid #e3a051;outline-offset:3px}
.presets{display:flex;gap:7px;flex-wrap:wrap;margin-bottom:18px}
.figureHead{display:flex;justify-content:space-between;align-items:baseline;gap:8px;flex-wrap:wrap}.figureHead span{color:var(--teal);font-size:14px;font-weight:700}
svg{width:100%;height:auto;display:block;overflow:visible}#graph text{font:14px system-ui,sans-serif;fill:#536978}.legend{font-size:13px;color:var(--muted);margin:8px 0 10px}
.rule{width:22px;display:inline-block;border-top:3px solid var(--teal);vertical-align:middle}.shade{display:inline-block;background:#c7e5dd;width:18px;height:12px;vertical-align:middle}.mark{color:var(--orange);font-weight:bold}
.barLabel{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:10px 0 2px}input{display:block;width:100%;margin:13px 0 10px;accent-color:var(--teal);cursor:pointer}
.cards{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin-top:16px}.cards>div{background:#f1f6f5;padding:14px;border-radius:9px}.cards b{font-size:23px;display:block;letter-spacing:-.03em}.cards small{font-size:13px}
aside{padding:16px 18px;background:#e2f0e9;border-left:4px solid var(--teal);margin-top:18px;border-radius:2px 10px 10px 2px}
aside p:last-child{margin-bottom:0}summary{cursor:pointer;font-weight:670}details{padding:14px 0;margin:8px 0}footer{margin:0 auto 40px;padding-top:16px;border-top:1px solid #cdd9d8}a{color:var(--teal)}
@media(max-width:740px){.controls{grid-template-columns:1fr 1fr}header{padding:26px 0}.box{padding:13px}th,td{font-size:13px;padding:9px 7px}table{min-width:550px}.cards{grid-template-columns:1fr}.cards>div{display:flex;align-items:center;justify-content:space-between;gap:8px}.cards b{font-size:18px}.legend{line-height:1.8}.figureHead h3{font-size:18px}select{font-size:14px}.scroll{padding:5px}header p{font-size:16px}.barLabel label{max-width:55%}}
</style></head>
<body>
<header><div><div class="eyebrow">Premier League  &nbsp; • &nbsp;  Defender notes  &nbsp; / &nbsp;  2015–26</div>
<h1>Three defenders. <span>44 interceptions each.</span></h1>
<p>If City usually have the ball, does Joško Gvardiol get fewer chances to intercept a pass? How much does knowing that help us predict his next season?</p></div></header>
<main>
<section>
<div class="eyebrow">01 &nbsp; / &nbsp; Start with a tie</div><h2>Who would you put first?</h2>
<p>Each of these three players recorded 44 league interceptions in 2024/25. Dividing by minutes moves Mykolenko to the top. Adjusting for team possession moves Gvardiol there instead.</p>
<div class="scroll"><table aria-label="Three players with 44 interceptions"><thead><tr><th>Player</th><th>Club</th><th>Minutes</th><th>Possession</th><th>Per 90</th><th>At 50%*</th></tr></thead>
<tbody><tr><td>Vitalii Mykolenko</td><td>Everton</td><td>3,084</td><td>40.6%</td><td>1.28</td><td>1.08</td></tr>
<tr><td>Daniel Muñoz</td><td>Crystal Palace</td><td>3,233</td><td>42.6%</td><td>1.22</td><td>1.07</td></tr>
<tr class="focus"><td>Joško Gvardiol</td><td>Man City</td><td>3,279</td><td>61.6%</td><td>1.21</td><td>1.57</td></tr></tbody></table></div>
<p class="small">* Multiply interceptions per 90 by 50 ÷ (100 − club possession %). This rough comparison assumes opportunities follow time without the ball. Team averages cannot tell us how many passes came through a player’s area.</p>
<details><summary>How did the three compare in 2025/26?</summary><p>Gvardiol recorded 0.983 interceptions per 90, Muñoz 0.974 and Mykolenko 0.912. The first two finished less than 0.01 apart. One example cannot settle the question. The forecasts below target the actual rates, without the 50% adjustment.</p></details>
</section>
<section id="lab">
<div class="eyebrow">02 &nbsp; / &nbsp; Explore the 2025/26 forecast</div>
<h2>Which clues moved the prediction?</h2>
<p>Choose a defender and see how one piece of his record contributed to the forecast. The model adds 24 of these adjustments to a starting value. Try the same clue for a different outcome.</p>
<noscript><p>Turn on JavaScript to use the curves, or see the PNG charts in the repository.</p></noscript>
<div class="controls">
<label>Defender &amp; 2024/25 club<select id="player"></select></label>
<label>Forecast<select id="target"></select></label>
<label>Clue<select id="feature"></select></label>
<label>Teaching model<select id="model"></select></label>
</div>
<div class="presets"><button id="city">Gvardiol’s 44</button><button id="air">Dias in the air</button><button id="ground">Muñoz on the ground</button><button id="clear">Why so many clearances?</button></div>
<div class="box">
<div class="figureHead"><h3 id="title">Team possession</h3><span id="units"></span></div>
<div class="legend"><i class="rule" id="lineKey"></i> Fitted contribution &nbsp; <i class="shade" id="fillKey"></i> Middle 95% of 1,000 refits &nbsp; <span class="mark">●</span> Selected player &nbsp; ▥ Training rows per bin</div>
<svg id="graph" role="img" aria-label="Shape function with player-level bootstrap refits"></svg>
<div id="who" class="small"></div>
<div class="barLabel"><label for="bucket">Explore a fitted interval</label><button id="back">Back to player</button></div>
<input type="range" id="bucket" min="0" max="15" value="4">
<div id="readout" aria-live="polite"></div>
<div class="cards"><div><small>Player’s contribution from this clue</small><b id="effect"></b></div>
<div><small>Forecast using all 24 clues</small><b id="prediction"></b></div><div><small>Actual 2025/26 result</small><b id="actual"></b></div></div>
<p class="small">Moving the slider inspects the curve. The three figures above always refer to the selected player’s real input. Curves have separate scales. A step marks a model split, not a physical threshold.</p>
</div>
<aside><b>What happens if we leave this clue out?</b><p id="gain"></p><p class="small" id="range"></p></aside>
<details><summary>Why can a curve slope up if the clue adds little?</summary><p>A curve shows how the fitted model split up the work. When we train again without height, past aerial wins might supply some of the same information. The test compares the two forecasts on later seasons. That asks a different question.</p></details>
<details><summary>What does the shading mean?</summary><p>The last fit used 659 records from 246 defenders. Each of 1,000 refits drew defenders with replacement and kept their seasons together. The cut points, reference group and random choices were fixed. At each bin the shading shows the middle 95% of fitted effects. It describes stability, not a guaranteed confidence band for the true curve or a prediction interval for a player.</p></details>
</section>
<section>
<div class="eyebrow">03 &nbsp; / &nbsp; Check the whole league</div><h2>How far off were the forecasts?</h2>
<p>Five tests, one season at a time from 2021/22 to 2025/26. Lower is better within a row. The two win rates use percentage points. The three counts use actions per 90 minutes.</p>
<div class="scroll"><table><thead><tr><th>Average absolute error</th><th>Last season</th><th>All seasons</th><th>Blend</th><th>Linear</th><th>EBM</th><th>iEBM-style</th></tr></thead>
<tbody>__SCORES__</tbody></table></div>
<p>The blend adds 50 average duels or 900 average minutes to the player’s recorded history. That simple rule had the smallest misses for both win rates. EBM and linear regression were almost tied on tackles won.</p>
<p>For clearances, last season alone had the lowest average error. In the final test, the 71 returning defenders rose from 3.65 to 4.43 clearances per 90 on average. The EBM predicted 3.77. What changed in those games?</p>
<aside><b>A question for the next match</b><p>Watch ten crosses. Mark the defender, where the ball landed and whether the defender faced a real contest. A good starting position might prevent a cross entirely. Which part of that performance makes it into these five statistics?</p></aside>
</section>
<section>
<div class="eyebrow">04 &nbsp; / &nbsp; Limits</div><h2>Who made it into the scores?</h2>
<p>Each season needed 900 minutes, 20 aerial duels and 20 ground duels. The input season also needed a single club and complete features. There were 574 predictions per outcome and 352 scorable player-seasons from 157 players. The two curve models are local teaching implementations. Results depend on these choices.</p>
<p>Only the 71 scorable players in the last test appear in the selector. Duels include attacking plays. Counts reflect opportunities as well as skill. These data cannot tell us how a new signing would perform at City.</p>
</section></main>
<footer>Guided football statistics project. A family mentor suggested the player-profile question. OpenAI’s ChatGPT helped prepare the data, code, analysis, figures and writing. Data from <a href="https://github.com/imadeddine-belkat/Premier-League-Stats/tree/0bca8fa5bf4b6b75ce14ace40b4bab34043e40c5/pl_stats">Premier-League-Stats</a>. The repository includes the full methods, sources and <a href="https://arxiv.org/pdf/2601.18857">iEBM reference</a>.</footer>
<script>
const D=__PAYLOAD__;
const get=id=>document.getElementById(id), put=(id,s)=>get(id).textContent=s;
const fmt=(v,n=3)=>Number(v).toLocaleString('en-US',{maximumFractionDigits:n,useGrouping:false});
const signed=(v,n=3)=> (v>=0?'+':'−')+Math.abs(v).toFixed(n);
function options(id,list){list.forEach((s,i)=>get(id).add(new Option(s,String(i))))}
options('player',D.players.map(p=>p.name+' · '+p.team));
options('target',D.names.map((n,i)=>n+(i<2?' (%)':' / 90')));
options('feature',D.labels);options('model',D.models);
const select=(p,t,f,m=0)=>{
 get('player').value=String(D.players.findIndex(v=>v.id===p));
 get('target').value=String(t);get('feature').value=String(f);get('model').value=String(m); refresh();
};
let context;
function refresh(){
 const [i,t,f,m]=['player','target','feature','model'].map(id=>Number(get(id).value));
 const rows=D.shapes[[m,t,f].join('-')],p=D.players[i],x=p.x[f];
 let b=rows.findIndex(r=>x<r[1]);if(b<0)b=rows.length-1;
 const unit=t<2?' pp':' / 90',tail=t<2?'%':' / 90';
 context={i,t,f,m,b,x,p,rows,unit};
 get('bucket').max=String(rows.length-1);get('bucket').value=String(b);
 put('title',D.labels[f]+' → '+D.names[t]);
 put('units',t<2?'Contribution in percentage points':'Contribution in actions per 90');
 const outside=x<rows[0][0]||x>rows[rows.length-1][1];
 put('who',p.name+' · '+D.labels[f]+' = '+fmt(x,2)+(outside?' · Outside the training range. The model uses the nearest end bin.':''));
 put('effect',signed(rows[b][2])+unit);put('prediction',p.scores[t][m].toFixed(3)+tail);put('actual',p.scores[t][2].toFixed(3)+tail);
 const [gain,lo,hi,bl,bh]=D.checks[t+'-'+f],d=t<2?3:4;
 put('gain','In the five-season EBM test, dropping this feature changed average error by '+signed(gain,d)+unit+'. A positive change means the model missed by more without the feature.');
 put('range','Middle 95% of player resamples ['+signed(lo,d)+', '+signed(hi,d)+']. Wider range across 120 checks ['+signed(bl,d)+', '+signed(bh,d)+']. These comparisons use saved EBM predictions, even when viewing iEBM-style curves.');
 draw();
}
function draw(){
 const {m,b,x,p,rows,unit}=context;
 const bucket=Number(get('bucket').value),r=rows[bucket];
 const mobile=window.innerWidth<670,W=mobile?420:910,H=mobile?312:335,L=mobile?60:75,R=W-21,T=22,B=H-72;
 const limit=Math.max(...rows.flatMap(r=>r.slice(2,5).map(v=>Math.abs(v))))*1.12;
 const left=rows[0][0],right=rows[rows.length-1][1];
 const X=v=>L+(R-L)*(v-left)/(right-left),Y=v=>T+(B-T)*(.5-v/(2*limit));
 const color=m?'#205799':'#036653',fill=m?'#d2e2f5':'#c7e5dd',svg=get('graph');
 get('lineKey').style.borderColor=color;get('fillKey').style.background=fill;
 svg.setAttribute('viewBox','0 0 '+W+' '+H);
 let s='<rect x="'+L+'" width="'+(R-L)+'" y="'+T+'" height="'+(B-T)+'" fill="#f4f7f8"/>';
 const line=(x1,y1,x2,y2,attr)=>'<line x1="'+x1+'" x2="'+x2+'" y1="'+y1+'" y2="'+y2+'" '+attr+'/>';
 const label=(x,y,v,at)=>'<text x="'+x+'" y="'+y+'" text-anchor="'+at+'">'+v+'</text>';
 const largest=Math.max(...rows.map(r=>r[5]));
 for(let i=0;i<rows.length;i++){
  const [a,z,v,lo,hi,n]=rows[i],w=X(z)-X(a);
  s+='<rect x="'+X(a)+'" y="'+Y(hi)+'" width="'+w+'" height="'+(Y(lo)-Y(hi))+'" fill="'+fill+'"/>';
  s+='<rect x="'+X(a)+'" y="'+(B+30-n/largest*22)+'" width="'+Math.max(.5,w-.7)+'" height="'+(n/largest*22)+'" fill="'+(i===bucket?color:'#bfcdd0')+'"/>';
 }
 s+='<rect x="'+X(r[0])+'" y="'+T+'" width="'+(X(r[1])-X(r[0]))+'" height="'+(B-T)+'" fill="'+color+'" opacity=".085"/>';
 for(const q of [-.8,0,.8]){
  const v=limit*q;
  s+=line(L,Y(v),R,Y(v),'stroke="'+(v?'#cad6da':'#8099a3')+'" stroke-dasharray="4 4"')+label(L-8,Y(v)+5,fmt(v,3),'end');
 }
 let start=left,end=right;
 for(let k=0;k<=4;k++){
  const val=start+(end-start)*k/4;
  s+=label(X(val),B+53,fmt(val, val>=100?0:1),k===0?'start':k===4?'end':'middle');
 }
 const points=rows.map((a,i)=>(i?'V':'M'+X(a[0])+' ')+Y(a[2])+' H'+X(a[1])).join(' ');
 s+='<path fill="none" stroke="'+color+'" stroke-width="2.8" stroke-linejoin="round" d="'+points+'"/>';
 const xp=X(Math.min(right,Math.max(left,x)));
 s+=line(xp,T,xp,B,'stroke="#ac481d" stroke-dasharray="4 4"');
 s+='<circle cx="'+xp+'" cy="'+Y(rows[b][2])+'" r="6" fill="#ac481d" stroke="white" stroke-width="2"/>';
 svg.innerHTML=s;
 put('readout','Bin '+(bucket+1)+' of '+rows.length+' · '+fmt(r[0],3)+' to '+fmt(r[1],3)+' · '+r[5]+' training rows. Contribution '+signed(r[2])+unit+'. Refit range ['+signed(r[3])+', '+signed(r[4])+'].');
}
for(const id of ['player','target','feature','model'])get(id).onchange=refresh;
get('bucket').oninput=draw;get('back').onclick=refresh;
get('city').onclick=()=>select(477424,2,7);
get('air').onclick=()=>select(171314,0,0);
get('ground').onclick=()=>select(247348,1,15);
get('clear').onclick=()=>select(477424,4,9);
window.addEventListener('resize',()=>{if(context)draw()});
select(477424,2,7);
</script></body></html>'''


def build():
    table=pd.read_csv(OUT/"scores.csv")
    table=table[(table.min_minutes==900)&(table.year=="all")]
    rows=""
    for t,n in zip(TARGETS,NAMES):
        a=table[table.target==t].mae
        cells="".join('<td class="best">'+format(v,".4f")+'</td>' if v==a.min()
                      else '<td>'+format(v,".4f")+'</td>' for v in a)
        rows+="<tr><td>"+n+"</td>"+cells+"</tr>"
    text=PAGE.replace("__SCORES__",rows).replace("__PAYLOAD__",payload())
    (ROOT/"defender-lab.html").write_text(text,encoding="utf-8")


if __name__=="__main__":
    build()
