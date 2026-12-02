"""File-based segmentation and preprocessing without a graphical interface."""
import argparse
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile
import traceback

from engine import DEFAULTS, infer, export_volume, read_volume
from runtime_paths import ASSETS, VERSION
from inputs import resolve_input, database_defaults
from localization import tr, set_language

def main(argv=None):
    multiprocessing.freeze_support()
    parser=argparse.ArgumentParser(prog='farp-seg',description='FARP-Seg cell instance segmentation')
    parser.add_argument('--version',action='version',version=VERSION)
    commands=parser.add_subparsers(dest='command',required=True)
    for command in ('segment','preprocess'):
        p=commands.add_parser(command)
        src=p.add_mutually_exclusive_group(required=True)
        src.add_argument('--input','-i',type=Path)
        src.add_argument('--sample',action='store_true')
        p.add_argument('--output','-o',required=True,type=Path)
        p.add_argument('--language',choices=('en','zh'),default='en')
        p.add_argument('--dataset',default='')
        p.add_argument('--normalization',choices=('auto','1','255','65535'),default='auto')
        if command=='segment':
            p.add_argument('--model-fold',type=int,choices=(0,1,2))
            p.add_argument('--xy-step',type=int,choices=(1,2,4))
            p.add_argument('--threshold',type=float)
            p.add_argument('--background-strength',type=float,default=.10)
            p.add_argument('--edge-strength',type=int,default=6)
            p.add_argument('--threads',type=int,default=4)
            p.add_argument('--preprocessed',type=Path)
        else:p.add_argument('--workers',type=int,default=8)
    args=parser.parse_args(argv);set_language(args.language)
    source=ASSETS/'resources/sample/771_2x_prediction.tiff' if args.sample else args.input
    target=args.output.expanduser().resolve()
    def report(percent,stage,detail):
        label=('Preprocessing' if args.command=='preprocess' else 'Segmentation')
        if args.language=='zh':label='前处理' if args.command=='preprocess' else '分割'
        print(f'{label}: {percent}%',file=sys.stderr,flush=True)
    try:
        source=resolve_input(source).resolve()
        if source==target:raise ValueError('The output must not overwrite the input.')
        if args.command=='preprocess':
            if target.suffix.lower()!='.npy':raise ValueError('Preprocessing output must be a .npy file.')
            from preprocessing import preprocess,file_hash
            info=preprocess(read_volume(source,args.dataset or None),target,args.normalization,report,workers=args.workers)
            info.update(input=str(source),input_sha256=file_hash(source),dataset=args.dataset)
            target.with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        else:
            if target.suffix.lower() not in ('.tif','.tiff','.npy','.h5','.hdf5'):
                raise ValueError('Output must be TIFF, NPY or HDF5.')
            if not 0<=args.background_strength<=1 or not 0<=args.edge_strength<=24 or args.threads<1:
                raise ValueError('Invalid cleanup strength or thread count.')
            cfg=dict(DEFAULTS);sample=source.with_suffix('.json')
            meta=json.loads(sample.read_text(encoding='utf-8')) if args.sample else database_defaults(source)
            cfg.update(fold=meta.get('fold',0),xy_step=meta.get('xy_step',2))
            if args.model_fold is not None:cfg['fold']=args.model_fold
            cfg['threshold']=[.942,.972,.955][cfg['fold']] if args.threshold is None else args.threshold
            if args.xy_step is not None:cfg['xy_step']=args.xy_step
            cfg.update(dataset=args.dataset,normalization=args.normalization,pf_threshold=args.background_strength,width=args.edge_strength,threads=args.threads)
            if args.preprocessed:
                info=json.loads(args.preprocessed.with_suffix('.json').read_text(encoding='utf-8'))
                cfg.update(preprocessing_enabled=True,preprocessing_input=str(args.preprocessed.resolve()),preprocessing_metadata=info)
            target.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='farp-seg-',dir=target.parent) as work:
                intermediate=Path(work)/'segment.npy'
                metadata=infer(source,intermediate,cfg,report)
                import numpy as np
                labels=np.load(intermediate,mmap_mode='r')
                export_volume(labels,target,metadata)
                labels._mmap.close()
        print(str(target));return 0
    except KeyboardInterrupt:
        print('Cancelled.' if args.language=='en' else '已取消。',file=sys.stderr);return 130
    except Exception as exc:
        print(('Error: ' if args.language=='en' else '错误：')+tr(str(exc)),file=sys.stderr);return 1

if __name__=='__main__':raise SystemExit(main())
