"""Shared Graphviz renderer with explicitly configured external tools."""
from pathlib import Path
import os
import shutil
import subprocess
import math
import xml.etree.ElementTree as ET


def render(dot_source, stem, tools):
    stem=Path(stem).resolve();stem.parent.mkdir(parents=True,exist_ok=True);dot=stem.with_suffix('.dot');svg=stem.with_suffix('.svg');dot.write_text(dot_source,encoding='utf-8')
    native=shutil.which(tools.get('dot') or 'dot')
    if native:
        for kind in ['svg','png','pdf']:subprocess.run([native,'-T'+kind,str(dot),'-o',str(stem.with_suffix('.'+kind))],check=True,timeout=45)
    else:
        quarto=Path(tools['quarto_root']);env=os.environ.copy();env['QUARTO_SHARE_PATH']=str(quarto/'share')
        subprocess.run([str(quarto/'bin/tools/x86_64/deno.exe'),'run','--no-remote','--allow-read','--allow-write='+str(stem.parent),
            '--allow-env=QUARTO_SHARE_PATH',str(Path(__file__).with_name('graphviz_renderer.mjs')),str(quarto/'share/js/graphviz-wasm.js'),str(dot),str(svg)],env=env,check=True,timeout=45,capture_output=True)
        browser=tools.get('browser')
        if browser:
            _,_,w,h=map(float,ET.parse(svg).getroot().get('viewBox').split());width=math.ceil(w*4/3)+2;height=math.ceil(h*4/3)+2
            html=stem.with_suffix('.preview.html');html.write_text(f'<meta charset="utf-8"><style>@page{{size:{width}px {height}px;margin:0}}body{{margin:0}}img{{width:{width}px;height:{height}px}}</style><img src="{svg.name}">',encoding='utf-8')
            cache=stem.parent/'.browser_cache'
            command=[browser,'--headless','--no-sandbox','--disable-gpu-sandbox','--disable-gpu','--in-process-gpu','--no-first-run','--disable-background-networking',
                '--disable-extensions','--hide-scrollbars','--user-data-dir='+str(cache),f'--window-size={width},{height}',
                '--screenshot='+str(stem.with_suffix('.png')),'--print-to-pdf='+str(stem.with_suffix('.pdf')),'--no-pdf-header-footer',html.as_uri()]
            subprocess.run(command,check=True,timeout=45,capture_output=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));html.unlink()
    ET.parse(svg)
    return {kind:str(stem.with_suffix('.'+kind)) for kind in ['dot','svg','png','pdf'] if stem.with_suffix('.'+kind).exists()}


def lineage(catalog):
    lines=['digraph ip8 { rankdir=LR; node [shape=box,style="rounded,filled",fillcolor="#edf4f7",fontname="Arial"];']
    lines+=['library [label="ip8 shared library\nraw decoder / validation / quality / interval adapters"];','runs [label="New isolated run\ninput hashes / code digest / outputs / status"];']
    for row in catalog:
        name=row['study'];label=f"{name}\n{row['recordings']} recordings / {row['samples']:,} samples\nStudio {row['version']}"
        lines.append(f'{name} [label="{label}"]; {name} -> library [label="read-only release + study profile"];')
    lines+=['library -> runs [label="no writes to historical studies"];','}']
    return '\n'.join(lines)
