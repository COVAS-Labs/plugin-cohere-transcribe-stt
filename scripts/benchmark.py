"""End-to-end warm CPU latency, separate fresh process for every thread count."""
import argparse
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def worker(args):
    import soundfile as sf
    from runtime import Transcriber
    start = time.perf_counter()
    model = Transcriber(ROOT / 'model', args.worker, language='auto')
    load = time.perf_counter() - start
    clips = [(str(p), *sf.read(p, dtype='float32')) for p in args.audio]
    for _, audio, rate in clips:
        assert rate == 16000 and audio.ndim == 1
        model.transcribe(audio)
    results = []
    for path, audio, rate in clips:
        times, texts = [], []
        for _ in range(args.repeats):
            start = time.perf_counter()
            texts.append(model.transcribe(audio))
            times.append(time.perf_counter() - start)
        results.append(dict(audio=Path(path).name, duration_s=len(audio)/rate, seconds=times,
                            median_s=statistics.median(times), text=texts[-1], stable=len(set(texts))==1))
    print(json.dumps(dict(threads=args.worker, load_s=load, clips=results)))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audio', type=Path, nargs='+', required=True)
    p.add_argument('--threads', type=int, nargs='+', default=[1,2,3,4,5,6,8,10])
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--worker', type=int)
    p.add_argument('--output', type=Path, default=ROOT/'benchmarks/cpu.json')
    args = p.parse_args()
    if args.worker:
        worker(args)
    else:
        order=list(args.threads); random.Random(42).shuffle(order)
        results=[]
        for n in order:
            command=[sys.executable,__file__,'--worker',str(n),'--repeats',str(args.repeats),'--audio',*[str(p.resolve()) for p in args.audio]]
            result=subprocess.run(command,check=True,capture_output=True,text=True)
            row=json.loads(result.stdout)
            row['score_s']=sum(c['median_s'] for c in row['clips'])
            results.append(row)
            print(n, round(row['score_s'],3),flush=True)
            args.output.write_text(json.dumps(dict(platform=platform.platform(),cpu=platform.processor(),logical_cpus=os.cpu_count(),order=order,repeats=args.repeats,results=results),indent=2)+'\n')
        print('Best thread count:',min(results,key=lambda r:r['score_s'])['threads'])
