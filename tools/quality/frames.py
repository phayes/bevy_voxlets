"""Independent Zstandard frames for the footprint example (Python 3.14+).

A lab container of GPU payloads and substitution scores. The .voxlets
source remains authoritative for grids, material fit and source identity.
"""
import csv
import io
from pathlib import Path
from statistics import median
from struct import Struct
import sys
import time
from compression import zstd

ENTRY = Struct("<QII")
LIMIT = 128 << 20

def pack(files):
    start=4+len(files)*ENTRY.size
    data=bytearray(start)
    data[:4]=len(files).to_bytes(4,'little')
    for i,path in enumerate(files):
        src=path.read_bytes()
        assert 0<len(src)<=LIMIT
        frame=zstd.compress(src,level=3)
        ENTRY.pack_into(data,4+i*ENTRY.size,len(data),len(frame),len(src))
        data.extend(frame)
    return data

def read(f,i):
    f.seek(0)
    count=int.from_bytes(f.read(4),'little')
    if not 0<=i<count<=32:
        raise ValueError('mip')
    f.seek(4+i*ENTRY.size)
    offset,size,decoded=ENTRY.unpack(f.read(ENTRY.size))
    if offset<4+count*ENTRY.size or not 0<decoded<=LIMIT or not 0<size<=LIMIT*2:
        raise ValueError('range')
    f.seek(offset)
    frame=f.read(size)
    decoder=zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max:27})
    out=decoder.decompress(frame,decoded+1)
    if len(frame)!=size or len(out)!=decoded or not decoder.eof or decoder.unused_data:
        raise ValueError('bad independent frame')
    return out,size+decoded

def measure(folder):
    files=sorted(folder.glob('*.bin'))
    path=folder.with_suffix('.frames')
    data=pack(files)
    path.write_bytes(data)
    sizes=[]
    with path.open('rb') as f:
        for i in reversed(range(len(files))):
            block,peak=read(f,i)
            assert block==files[i].read_bytes()
            sizes.append(peak)
        samples=[]
        for _ in range(21):
            t=time.perf_counter_ns()
            for i in reversed(range(len(files))):
                read(f,i)
            samples.append((time.perf_counter_ns()-t)/1e6)
    try:
        read(io.BytesIO(data[:-1]),len(files)-1)
    except (ValueError,zstd.ZstdError):
        pass
    else:
        raise AssertionError('accepted truncated frame')
    return [folder.name,sum(p.stat().st_size for p in files),len(data),max(sizes),round(median(samples),4)]

if __name__=='__main__':
    w=csv.writer(sys.stdout)
    w.writerow(['asset','raw','archive','peak_io_buffers','warm_decode_ms'])
    for folder in sorted(Path(sys.argv[1]).iterdir()):
        if folder.is_dir():
            w.writerow(measure(folder))
