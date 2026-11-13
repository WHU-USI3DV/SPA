"""Depth evaluation only; no training caches or GT passed to the model."""
import argparse,json
from pathlib import Path
from runtime import model,loader,restore,evaluate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/paper.json'); p.add_argument('--checkpoint',default='pretrained/sasp_best.pth'); p.add_argument('--split',default='test_mount5200_20260922'); p.add_argument('--device',default='cuda'); p.add_argument('--limit',type=int,default=0); p.add_argument('--output',required=True)
    a=p.parse_args(); c=json.loads(Path(a.config).read_text()); net=model(c,a.device); restore(net,a.checkpoint)
    metrics=evaluate(net,loader(c,a.split,limit=a.limit),a.device); metrics.update(split=a.split,partial=bool(a.limit))
    Path(a.output).write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics))
if __name__=='__main__': main()
