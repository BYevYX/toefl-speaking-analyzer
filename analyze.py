"""Local speech measurements. Times in seconds relative to the source recording."""
import argparse, datetime, difflib, hashlib, json, re, subprocess, sys, tempfile, wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
R = ROOT / 'runtime'
S = 16000
def call(*args, data=None):
    p = subprocess.run(args, input=data, capture_output=True)
    if p.returncode:
        raise RuntimeError(f'{args[0]} failed: {p.stderr.decode(errors="replace")[-600:]}')
    return p.stdout

def decode(path):
    raw = call(R/'ffmpeg','-v','error','-nostdin','-i',path,'-ac','1','-ar',str(S),'-f','f32le','-')
    x = np.frombuffer(raw, '<f4')
    if not len(x) or len(x)>=1800*S or not np.isfinite(x).all():
        raise ValueError('Expected 0–30 minutes of audio')
    return x

def vad(x):
    raw = call(R/'vad',R/'silero.bin', data=x.tobytes())
    return [(a,min(b,len(x)/S)) for a,b in (map(float,row.split()) for row in raw.splitlines()) if a<len(x)/S]

def groups(v, gap):
    out=[]
    for a,b in v:
        if out and a-out[-1][1]<gap:
            out[-1][1]=b
        else:
            out.append([a,b])
    return out

def pairs(v):
    # TOEFL practice recordings normally have long inter-item gaps.
    g=groups(v,2.1)
    if len(g)>=15 and g[-1][1]-g[-1][0]<1: g.pop()
    if len(g)==15 and g[0][1]-g[0][0]>8: g=g[1:]
    if len(g)!=14 or any(b-a>13 for a,b in g):
        return []
    return [[*g[i],*g[i+1]] for i in range(0,14,2)]

def interview(v):
    g=groups(v,2.3)
    ans=[(a,b) for a,b in g if 32<=b-a<=47 and a>48]
    if len(ans)!=4: return []
    return ans

def timing(v,n):
    if not v: return {'status':'no reliable speech'}
    span=v[-1][1]-v[0][0]
    active=sum(b-a for a,b in v)
    pauses=[[round(b,3),round(c-b,3)] for (_,b),(c,_) in zip(v,v[1:]) if c>b]
    return dict(speech_span_s=round(span,2),active_s=round(active,2),
                pause_percent=round(100*(1-active/span),1), pauses_start_duration=pauses,
                pauses_ge_1s=sum(d>=1 for _,d in pauses),
                words=n,wpm=round(60*n/span) if n else None,
                active_wpm=round(60*n/active) if n else None)

def pitch(x):
    # Windowed autocorrelation, broad adult speech range. Summary only.
    if len(x)<640: return None
    y=np.lib.stride_tricks.sliding_window_view(x,640)[::320].copy()
    y-=y.mean(axis=1,keepdims=True)
    y=y[np.std(y,axis=1)>0.001]
    if not len(y): return None
    c=np.fft.irfft(abs(np.fft.rfft(y*np.hanning(640),n=2048))**2)
    lag=c[:,45:230].argmax(axis=1)+45
    good=(lag>45) & (lag<229) & (c[np.arange(len(y)),lag]>.38*c[:,0])
    if good.sum()<10: return None
    return np.percentile(S/lag[good],[10,50,90]).round(1).tolist()

def wav(path,x):
    with wave.open(str(path),'wb') as w:
        w.setparams((1,2,S,0,'NONE',''))
        w.writeframes((np.clip(x,-1,1)*32767).astype('<i2').tobytes())

def recognize(path,engine):
    if engine=='mlx':
        import mlx_whisper
        r=mlx_whisper.transcribe(str(path),path_or_hf_repo=str(R/'model-q4'),
              language='en',word_timestamps=True,condition_on_previous_text=False)
        return r['text'].strip(), [[w['word'],round(float(w['start']),2),round(float(w['end']),2)]
            for s in r['segments'] for w in s.get('words',[])]
    call(R/'whisper-cli','-ng','-m',R/'ggml-small.en.bin','-l','en','-ojf','-of',path,'-f',path)
    seg=json.loads(Path(str(path)+'.json').read_text())['transcription']
    tokens=[[t['text'],t['offsets']['from']/1000,t['offsets']['to']/1000]
            for s in seg for t in s['tokens'] if not t['text'].startswith('[_')]
    return ' '.join(s['text'].strip() for s in seg),tokens

def words(t):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?",t.lower().replace('’',"'"))

def compare(a,b):
    x,y=words(a),words(b)
    return [[op,' '.join(x[i:j]),' '.join(y[k:l])]
        for op,i,j,k,l in difflib.SequenceMatcher(None,x,y,autojunk=False).get_opcodes() if op!='equal']

def analyze(path,mode,windows,engine,scan):
    x=decode(path)
    v=vad(x)
    duration=len(x)/S
    result=dict(source=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                duration_s=round(duration,3),mode=mode,engine=engine,vad='Silero 6.2',
                speech=v,items=[])
    if not windows:
        windows=pairs(v) if mode=='repeat' else interview(v) if mode=='interview' else [[0,duration]]
    result['windows']=windows
    if scan or not windows:
        result['status']='check windows' if windows else 'manual windows required'
        return result
    prev=0
    for row in windows:
        if len(row)!=(4 if mode=='repeat' else 2): raise ValueError('Incorrect window format')
        for a,b in zip(row[::2],row[1::2]):
            if not (prev<=a<b<=duration+.01 and b-a<=65): raise ValueError(f'Invalid range {a}–{b}')
            prev=b
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)/'clip.wav'
        for i,row in enumerate(windows,1):
            a,b=row[-2:]
            item=dict(number=i,window=[a,b])
            result['items'].append(item)
            if len(row)==4:
                p,q=row[:2]
                prompt_path=Path(d)/'prompt.wav'
                wav(prompt_path,x[int(max(0,p-.15)*S):int((q+.15)*S)])
                item['prompt']=recognize(prompt_path,engine)[0]
            vv=[(max(a,l),min(b,h)) for l,h in v if min(b,h)-max(a,l)>.05]
            if not vv or sum(h-l for l,h in vv)<.45:
                item['status']='insufficient detected speech; check signal'
                continue
            start=max(0,vv[0][0]-.15,a-(.15 if mode=='repeat' else 0))
            stop=min(duration,vv[-1][1]+.15,b+(.15 if mode=='repeat' else 0))
            audio=x[int(start*S):int(stop*S)]
            wav(tmp,audio)
            text,tokens=recognize(tmp,engine)
            item.update(transcript=text, tokens_source_s=[[t,round(l+start,2),round(h+start,2)] for t,l,h in tokens],
                        pitch_hz_p10_median_p90=pitch(audio),**timing(vv,len(words(text))))
            if 'prompt' in item: item['asr_differences']=compare(item['prompt'],text)
            item['pronunciation']=pronounce(tmp,item.get('prompt'),prompt_path if len(row)==4 else None)
            print(i, item['wpm'],text[:75],flush=True)
    return result

def pronounce(path,ref,prompt_path=None):
    exe=R/'pron/bin/python'
    if not exe.exists() or not (R/'pron/ready').exists(): return {'status':'not installed'}
    try:
        if ref is not None and (not ref.strip() or prompt_path is None):
            return {'status':'missing reference'}
        args=[exe,ROOT/'phonetics.py',path]+([ref,prompt_path] if ref else [])
        result=json.loads(call(*args))
        if result.get('reliable') is not True:
            return dict(status='unreliable',reasons=result.get('reasons',[]))
        return result
    except (RuntimeError, ValueError) as e:
        return {'status':'unavailable','reason':str(e)[-350:]}

def history():
    latest={}
    for path in sorted((ROOT/'reports').glob('*.json'),key=lambda f:f.stat().st_mtime_ns):
        r=json.loads(path.read_text())
        if r['items']: latest[r['sha256']]=r
    for r in latest.values():
        print(r['source'],r['sha256'][:8],r['engine'])
        for i in r['items']:
            print(i['number'], i.get('wpm','—'), 'WPM', i.get('pause_percent','—'), '% pauses',
                  i.get('status') or i.get('pronunciation',{}).get('status','phonetics available'))

def main():
    (ROOT/'reports').mkdir(exist_ok=True)
    if sys.argv[1:]==['--history']:
        history()
        return
    parser=argparse.ArgumentParser()
    parser.add_argument('files',type=Path,nargs='+')
    parser.add_argument('--mode',choices=['repeat','interview','single'])
    parser.add_argument('--windows',type=Path,help='JSON mapping SHA256 to source windows')
    parser.add_argument('--scan',action='store_true')
    parser.add_argument('--engine',choices=['cpu','mlx'],default='cpu')
    args=parser.parse_args()
    if args.engine=='mlx': sys.path.insert(0,str(R/'stt'))
    manifest_path=args.windows or ROOT/'windows.json'
    manifest=json.loads(manifest_path.read_text()) if args.windows or manifest_path.exists() else {}
    for path in args.files:
        mode=args.mode or ('repeat' if re.match('l[rs]',path.stem,re.I) else 'interview' if 'interview' in path.stem.lower() else 'single')
        key=hashlib.sha256(path.read_bytes()).hexdigest()
        if args.windows and key not in manifest: raise ValueError('Recording does not match manifest')
        r=analyze(path,mode,manifest.get(key) if args.windows or mode=='interview' else None,args.engine,args.scan)
        out=ROOT/'reports'/f"{path.stem}-{key[:8]}-{datetime.datetime.now():%Y%m%d-%H%M%S-%f}.json"
        out.write_text(json.dumps(r,ensure_ascii=False,indent=2))
        print(out,r.get('status','done'),r['windows'],flush=True)
if __name__=='__main__': main()
