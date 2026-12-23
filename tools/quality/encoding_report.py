"""Summarize a grove --compression-dir replay. Pixel errors are in sRGB code values."""
from pathlib import Path
import csv
import sys
import numpy as np
from PIL import Image

def pixels(path, name):
    return np.stack([np.asarray(Image.open(path / f'{name}-{i}.png'), dtype=np.int16)[:,:,:3] for i in range(3)])

def summaries(path):
    with (path/'samples.csv').open() as f:
        rows=list(csv.DictReader(f))
    ref=pixels(path,'repeat')
    area=np.any(ref!=ref[:,0:1,0:1,:],axis=(0,3))
    assert np.any(area), f'{path} has no foreground'
    for codec in dict.fromkeys(r['format'] for r in rows):
        group=[r for r in rows if r['format']==codec]
        assert len(group) and len(group)%2==0 and {r['round'] for r in group}=={'0','1'}
        def col(key):
            return np.array([float(r[key]) for r in group])
        assert col('uploads').max()==0 and col('moved').max()==0
        actual=pixels(path,codec)
        diff=actual-ref
        if codec in ('original','constant','sparse'):
            assert not diff.any(), f'{path} {codec} differs from the repeat'
        if codec=='combined':
            assert np.array_equal(actual,pixels(path,'packed')), f'{path} directory mismatch'
        # Include newly visible foreground in the comparison.
        use=area | np.any(actual!=actual[:,0:1,0:1,:],axis=(0,3))
        rgb=np.abs(diff[:,use])
        flicker=np.abs(np.diff(diff[:,use],axis=0))
        def timing(key):
            x=col(key)
            return round(float(np.median(x)),4),round(float(np.quantile(x,.95,method='higher')),4)
        yield [path.name,codec,int(col('fields').max()),int(col('instances').max()+col('index').max()+col('tables').max()),*timing('camera'),*timing('s0'),*timing('s1'),*timing('full'),round(float(rgb.mean()),6),int(rgb.max()),round(float(flicker.mean()),6),np.count_nonzero(diff),int(col('scratch').max())]

if __name__=='__main__':
    w=csv.writer(sys.stdout)
    w.writerow('case,format,fields,other,camera,p95,s0,p95_s0,s1,p95_s1,full,p95_full,rgb_mae,max,flicker,changed_channels,scratch'.split(','))
    for case in map(Path,sys.argv[1:]):
        w.writerows(summaries(case))
