"""Export the verified V20 P210 checkpoint to Prism PTQ1_0 GGUF. Requires NumPy."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

SOURCE_SHA = '79768c6a41a8939c9caf0c5c4111ded8384c2291b86771f465c3f15bbbd856ca'
STEPS = np.array([4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,45,48,52,56,61,68,78,94,128,240,512,2048], dtype='<u2')
SIZES = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}

def number(f, size):
    return int.from_bytes(f.read(size), 'little')

def skip_string(f):
    f.seek(number(f, 8), 1)

def string(f):
    return f.read(number(f, 8)).decode()

def skip_value(f, kind):
    count = 1
    if kind == 9:
        kind, count = struct.unpack('<IQ', f.read(12))
    if kind == 8:
        for _ in range(count):
            skip_string(f)
    else:
        f.seek(count * SIZES[kind], 1)

def header(f):
    assert f.read(8) == b'GGUF\x03\0\0\0'
    tensors, metadata = struct.unpack('<QQ', f.read(16))
    fields = []
    for _ in range(metadata):
        start = f.tell()
        name = string(f)
        skip_value(f, number(f, 4))
        stop = f.tell()
        if name != 'bonsai.v17.layout':
            f.seek(start)
            field=f.read(stop-start)
            if name=='qwen35.feed_forward_length':
                key=name.encode()
                field=struct.pack('<Q',len(key))+key+struct.pack('<II',4,17408)
            fields.append(field)
    result = bytearray(b'GGUF' + struct.pack('<IQQ', 3, tensors, len(fields)) + b''.join(fields))
    offsets = []
    old_start = new_start = 0
    for _ in range(tensors):
        start = f.tell()
        name = string(f)
        rank = number(f,4)
        dims = struct.unpack('<'+'Q'*rank, f.read(8*rank))
        kind, offset = struct.unpack('<IQ', f.read(12))
        assert kind in (0,1,143) and offset == old_start
        sz = math.prod(dims)
        if kind == 143:
            assert dims[0] % 1024 == 0
            old_size, new_size = sz//1024*210, sz//128*28
        else:
            old_size = new_size = sz*(4 if kind==0 else 2)
        end = f.tell()
        f.seek(start)
        export_dims = list(dims)
        if '.ffn_' in name:
            axis=0 if '.ffn_down.' in name else 1
            assert rank==2 and export_dims[axis]<=17408 and kind==143
            export_dims[axis]=17408
            new_size=math.prod(export_dims)//128*28
        key=name.encode()
        result += struct.pack('<Q',len(key))+key+struct.pack('<I',rank)+struct.pack('<'+'Q'*rank,*export_dims)+struct.pack('<IQ',kind,new_start)
        f.seek(end)
        offsets.append((name,kind,old_size,new_size,dims,export_dims))
        assert old_size%32==new_size%32==0
        old_start += old_size
        new_start += new_size
    f.seek((-f.tell())%32,1)
    result += bytes((-len(result))%32)
    return result, offsets

def expand(chunk):
    raw = np.frombuffer(chunk,'u1').reshape(-1,210)
    tag = raw[:,208:].copy().view('<u2')
    src = raw[:,:208].reshape(-1,8,26)
    tail = src[:,:,24:].astype('u2')
    digit = ((tail*81 & 255)*3)>>8
    scales = (tag & 2047)*8 + STEPS[tag>>11]*(digit[:,:,0]+3*digit[:,:,1])
    out = np.empty((len(raw),8,28),'u1')
    out[:,:,:26] = src
    # Normal PTQ uses four trits in the last two bytes. Clear the spare digit.
    digits = tail*243//256
    canonical = ((digits//3*3)*256+242)//243
    out[:,:,24:26] = canonical
    out[:,:,26:] = scales.astype('<u2').view('u1').reshape(-1,8,2)
    return out.tobytes()

def main(source,dest):
    with source.open('rb') as f:
        digest=hashlib.sha256()
        for data in iter(lambda:f.read(8<<20),b''):
            digest.update(data)
        if digest.hexdigest()!=SOURCE_SHA:
            raise ValueError('Expected the verified V20 Balance checkpoint')
        f.seek(0)
        hdr, table = header(f)
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            tmp=Path(td)/'export'
            with tmp.open('xb') as out:
                out.write(hdr)
                for name,kind,size,target,dims,export_dims in table:
                    start=out.tell()
                    # PTQ1_0 has 24 five-trit bytes and 2 four-trit bytes.
                    # Canonical all-zero trits, with binary16 scale 1.
                    zero = bytes([128])*24 + bytes([127])*2 + b'\x00\x3c'
                    if dims[0]!=export_dims[0]:
                        src_row=dims[0]//1024*210
                        dst_row=dims[0]//128*28
                        padding=zero*((export_dims[0]-dims[0])//128)
                        for row in range(0,dims[1],128):
                            n=min(128,dims[1]-row)
                            active=expand(f.read(src_row*n))
                            for i in range(n):
                                out.write(active[i*dst_row:(i+1)*dst_row])
                                out.write(padding)
                        size=0
                    while size:
                        data=f.read(min(size,210*32768))
                        if not data: raise EOFError(name)
                        out.write(expand(data) if kind==143 else data)
                        size-=len(data)
                    if len(dims)==2 and dims[1]!=export_dims[1]:
                        blank=zero*(dims[0]//128)
                        for _ in range(export_dims[1]-dims[1]):
                            out.write(blank)
                    assert out.tell()-start==target
                assert not f.read(1)
            os.link(tmp,dest)
    print(dest, dest.stat().st_size, 'bytes')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('dest',type=Path)
    args=parser.parse_args()
    main(args.source,args.dest)
