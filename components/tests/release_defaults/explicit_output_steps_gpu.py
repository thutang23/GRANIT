#!/usr/bin/env python3
"""Check requested snapshot step indices in each actual solver executable.

Use CUDA_VISIBLE_DEVICES from the scheduler; pass --multi to test two GPU ranks.
The step list includes adjacent steps and a step between RESPA macro boundaries.
The unrequested terminal step and fixed-time cadence must not generate frames.
"""
import argparse
import struct
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import yaml

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--build-dir', type=Path, required=True)
parser.add_argument('--multi', action='store_true')
args = parser.parse_args()
build = args.build_dir.resolve()
root = Path(__file__).resolve().parents[3]
header = '<8sHHQqddHBBIIQQ'
frames = [0, 1, 3, 4, 7]

def write_input(path, physics, pos, fields):
    n = len(pos)
    descriptors, data, offset = [], [], 0
    for fid, dtype_id, dtype, values in fields:
        blob = np.asarray(values, dtype=dtype).tobytes()
        descriptors.append(struct.pack('<HBBIQ', fid, dtype_id, 1, 0, offset))
        data.append(blob); offset += len(blob)
    h = struct.pack(header, b'GRANIT\0\0', 3, 72, n, 0, 0., 0., len(fields), physics, 1, 0, 0, 0, 0)
    path.write_bytes(h+b''.join(descriptors)+pos.T.astype('<f8').tobytes()+np.zeros((3,n),'<f8').tobytes()+np.arange(n,dtype='<i4').tobytes()+b''.join(data))

with tempfile.TemporaryDirectory(prefix='granit-output-steps-') as tmp:
    work=Path(tmp)
    cases=[('dem',False,False),('dem',False,True),('sph',False,False)]
    if args.multi: cases += [('dem',True,False),('dem',True,True),('sph',True,False)]
    for physics,multi,gravity in cases:
        name=f'{physics}-{int(multi)}-{int(gravity)}'
        pos=(np.indices((4,)*3).reshape(3,-1).T.astype(float)-1.5)*(.35 if physics=='dem' else .01)
        n=len(pos); inp=work/f'{name}.bin'; out=work/name
        if physics=='dem':
            write_input(inp,1,pos,[(6,2,'<i4',np.zeros(n)),(0x11,0,'<f4',np.full(n,.1))])
            time={'stop':8e-5,'output_step':2e-5,'dt':1e-5}
            domain={'box_min':[-3.]*3,'box_max':[3.]*3}
        else:
            write_input(inp,2,pos,[(6,2,'<i4',np.zeros(n)),(0x12,0,'<f4',np.full(n,.0027)),(1,0,'<f4',np.full(n,2700))])
            time={'stop':2e-6,'output_step':2e-7}; domain={'box_min':[-.1]*3,'box_max':[.1]*3}
        c={'material_database':str(root/'components/config/materials_example.yaml'),
           'simulation':{'physics':physics,'time':time}, 'domain':domain,
           'io':{'input':{'particle_file':str(inp)},'output':{'directory':str(out),'steps':frames},'checkpoint':{'enabled':False}},'gpu':{'device_id':0}}
        if physics=='dem': c['dem']={'damping_model':'restitution'}
        else: c['sph_parameters']={'smoothing_length':.012,'dt_max':1e-7}
        if gravity: c['accelerations']={'self_gravity':{'enabled':True,'gravity_update_rate':2}}
        if multi: c['multigpu']={'enabled':True,'max_gpus':2}
        config=work/f'{name}.yaml';config.write_text(yaml.safe_dump(c))
        solver='granit_multigpu' if multi else 'granit_'+physics
        result=subprocess.run([str(build/'bin'/solver),str(config)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120)
        if result.returncode: raise RuntimeError(f'{name}: {result.stdout[-6000:]}')
        rows=[struct.unpack_from(header,p.read_bytes()) for p in sorted(out.glob('output_step_*.bin'))]
        actual=[h[4] for h in rows]
        if actual!=frames: raise AssertionError(f'{name}: expected {frames}, got {actual}')
        if physics=='dem':
            for h in rows: assert abs(h[5]-h[4]*1e-5)<1e-15,(name,h[4:7])
        print(f'{name}: {actual}',flush=True)
