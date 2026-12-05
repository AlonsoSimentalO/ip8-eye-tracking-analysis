"""Local browser controls for a Matplotlib-rendered player without desktop GUI dependencies."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs
from io import BytesIO
import json
import os
import threading
import webbrowser
import numpy as np
from ip8.io.tables import load_json
from ip8.visualization.gaze_player import render, METRICS

HTML = '''<!doctype html><meta charset="utf-8"><title>IP8 gaze player</title>
<style>body{font:16px system-ui;margin:20px;background:#f4f5f7}select,button{padding:8px;margin:5px}img{width:100%;max-width:1450px;background:white}input{vertical-align:middle}#time{width:60%}</style>
<h2>Ismini gaze player</h2><p>Approximate metadata alignment. Grid entropy accumulates from episode start; RMS uses the recent window.</p>
<div id="selectors"></div><button id="play">Play / Pause</button>
<label>Speed <select id="speed"><option>.5</option><option selected>1</option><option>2</option></select></label>
<label>Window <input id="window" type="range" min="0.1" max="5" step="0.1" value="1"><span id="wval">1 s</span></label>
<label>Alpha <input id="alpha" type="range" min="0.05" max="1" step="0.05" value="0.5"></label>
<div><input id="time" type="range" min="0" max="90" step="0.1" value="0"><span id="clock">0 s</span></div>
<p id="status"></p><img id="view"><script>
let meta,playing=false,busy=false,oldURL=null,last=performance.now();
const $=id=>document.getElementById(id);
function current(){return meta.cases.find(c=>['person','condition','version'].every(k=>c[k]==$(k).value));}
async function draw(){if(busy)return;busy=true;try{
 const q=new URLSearchParams();for(const k of ['person','condition','version','metric','time','window','alpha'])q.set(k,$(k).value);
 const cumulative=$('metric').value==='Grid entropy (cumulative)';$('window').disabled=cumulative;
 $('clock').textContent=Number($('time').value).toFixed(1)+' s';$('wval').textContent=cumulative?'not used (cumulative)':$('window').value+' s';
 const r=await fetch('/render?'+q);if(!r.ok)throw Error(await r.text());const url=URL.createObjectURL(await r.blob());$('view').src=url;if(oldURL)URL.revokeObjectURL(oldURL);oldURL=url;$('status').textContent='';
 }catch(e){$('status').textContent=e.message;playing=false;}finally{busy=false;}}
fetch('/state').then(r=>r.json()).then(m=>{meta=m;for(const [key,values] of Object.entries({person:[...new Set(m.cases.map(c=>c.person))],condition:['A','M','R'],version:['Strict','Flexible'],metric:m.metrics})){
 const label=document.createElement('label');label.textContent=key+' ';const s=document.createElement('select');s.id=key;values.forEach(v=>{const o=document.createElement('option');o.textContent=v;s.appendChild(o)});label.appendChild(s);$('selectors').appendChild(label);
 s.onchange=()=>{playing=false;if(key!='metric')$('time').value=0;$('time').max=current().duration;draw();};}
 $('time').max=current().duration;draw();});
for(const k of ['time','window','alpha'])$(k).oninput=()=>draw();
$('play').onclick=()=>{playing=!playing;last=performance.now();};
setInterval(()=>{const now=performance.now();if(playing&&!busy&&meta){$('time').value=Math.min(Number($('time').max),Number($('time').value)+(now-last)/1000*Number($('speed').value));if(Number($('time').value)>=Number($('time').max))playing=false;draw();}last=now;},200);
</script>'''


def launch_browser(run, smoke=False):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    manifest=load_json(run/'player.json');cache={}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            try:
                request=urlparse(self.path)
                if request.path=='/state':
                    body=json.dumps({**manifest,'metrics':METRICS}).encode();kind='application/json'
                elif request.path=='/render':
                    q={k:v[0] for k,v in parse_qs(request.query).items()}
                    case=next(c for c in manifest['cases'] if all(c[k]==q[k] for k in ['person','condition','version']))
                    metric=q['metric']
                    if metric not in METRICS:raise ValueError('Unknown metric')
                    if case['file'] not in cache:
                        with np.load(run/case['file']) as z:cache[case['file']]={k:z[k] for k in z.files}
                    fig=Figure(figsize=(13,6));FigureCanvasAgg(fig)
                    render(fig,run,case,cache[case['file']],min(case['duration'],max(0,float(q['time']))),metric,
                           min(5,max(.1,float(q['window']))),min(1,max(.05,float(q['alpha']))))
                    stream=BytesIO();fig.savefig(stream,format='png',dpi=95);body=stream.getvalue();kind='image/png'
                elif request.path=='/':body=HTML.encode();kind='text/html; charset=utf-8'
                else:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            except Exception as exc:self.send_error(400,str(exc))
    server=HTTPServer(('127.0.0.1',int(os.environ.get('IP8_PLAYER_PORT','0'))),Handler);url='http://127.0.0.1:'+str(server.server_port)
    print('IP8 gaze player: '+url,flush=True)
    if smoke:
        from urllib.request import urlopen
        from urllib.parse import urlencode
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            for case in manifest['cases']:
                for metric in METRICS:
                    q=urlencode({**case,'metric':metric,'time':20,'window':1,'alpha':.5})
                    with urlopen(url+'/render?'+q) as r:
                        if not r.read().startswith(b'\x89PNG'):raise ValueError('Render is not PNG')
            return {'browser_smoke_passed':True,'cases':12,'metric_views':5,'render_checks':60}
        finally:server.shutdown();server.server_close()
    webbrowser.open(url);server.serve_forever()
