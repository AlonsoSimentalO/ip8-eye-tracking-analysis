"""One development test runner; new evidence goes under runs, never migration history."""
from pathlib import Path
import datetime
import importlib.metadata
import json
import re
import subprocess
import sys
import argparse
from ip8.provenance.store import new_run,finish_run

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description='Run repository checks without overwriting historical validation evidence')
    parser.add_argument('--output',help='New output directory under runs/')
    args=parser.parse_args()
    path=new_run(ROOT,'all','repository-checks',args.output)
    result=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','code/tests','-v'],cwd=ROOT,text=True,capture_output=True)
    output=result.stdout+result.stderr
    match=re.search(r'Ran (\d+) tests',output)
    versions={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
    evidence={'passed':result.returncode==0,'tests':int(match[1]) if match else None,
        'python':sys.version,'executable':sys.executable,'packages':versions,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'unittest_log':output}
    (path/'test_results.json').write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8')
    finish_run(path,{'passed':evidence['passed'],'tests':evidence['tests']},'complete' if evidence['passed'] else 'failed')
    print(output);print('Validation evidence:',path);raise SystemExit(result.returncode)


if __name__=='__main__':main()
