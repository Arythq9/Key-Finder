"""Run with python test_modulation.py. No external recordings required."""
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
import key_analyzer as engine

CHORDS = dict(C=(0,4,7), d=(2,5,9), e=(4,7,11), F=(5,9,12),
              G=(7,11,14), a=(9,12,16), D=(2,6,9), f=(5,8,12))
BASE = 'CGaF'
CASES = {
    'repeat': [(BASE,0)] * 2,
    'relative': [(BASE,0), ('aeFa',0)],
    'subdominant': [('CCGC',0), ('FFCF',0)],
    'dominant': [('CCFC',0), ('GGCG',0)],
    'minor verse': [('aFea',0), ('CGFC',0)],
    'bridge': [(BASE,0), ('dFea',0), (BASE,0)],
    'borrowed chord': [(BASE,0), ('CFfC',0)],
    'secondary dominant': [(BASE,0), ('CDGC',0)],
    'up one': [(BASE,0),(BASE,1)],
    'up two': [(BASE,0),(BASE,2)],
    'down one': [(BASE,0),(BASE,-1)],
    'return': [(BASE,0),(BASE,1),(BASE,0)],
    'fifth': [(BASE,0),(BASE,7)],
}

def render(sections):
    sr = engine.SAMPLE_RATE
    t = np.arange(sr * 2) / sr
    envelope = np.minimum(1,t*90)*np.minimum(1,(2-t)*25)*np.exp(-0.65*t)
    audio = []
    for progression, shift in sections:
        for chord in progression * 3:
            root,third,fifth = CHORDS[chord]
            x = np.zeros_like(t)
            for note in (root-12,root,third,fifth,root+12):
                phase = 2*np.pi*440*2**((48+note+shift-69)/12)*t
                x += np.sin(phase)+0.22*np.sin(2*phase)+0.09*np.sin(3*phase)
            audio.append(x*envelope/7)
    return np.concatenate(audio)

def run():
    failed = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'test.wav'
        for name,sections in CASES.items():
            sf.write(path,render(sections),engine.SAMPLE_RATE)
            _,segments,changes,_,details = engine.analyze_audio_file(path)
            expected = [i*24 for i in range(1,len(sections)) if sections[i][1]!=sections[i-1][1]]
            times = list(changes.get('転調位置',[]))
            print(name, list(segments['推定キー']),times,flush=True)
            seconds = [int(s.split(':')[0])*60+float(s.split(':')[1]) for s in times]
            if len(seconds)!=len(expected) or any(abs(a-b)>5 for a,b in zip(seconds,expected)):
                failed.append(name)
    assert not failed, failed

if __name__ == '__main__':
    run()
