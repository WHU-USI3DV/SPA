"""Single-run training with validation-selected checkpoint."""
import argparse,json
from pathlib import Path
import torch
from runtime import seed,model,loader,forward,evaluate
from supervision import attach
from slope_depth.engine.phase10c_v6r6b_loss import compute_loss

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/paper.json'); p.add_argument('--output',required=True); p.add_argument('--device',default='cuda'); p.add_argument('--epochs',type=int); p.add_argument('--limit',type=int,default=0); p.add_argument('--start-step',type=int,default=0,help='Smoke diagnostics only: exercise post-warmup gradients')
    a=p.parse_args(); c=json.loads(Path(a.config).read_text()); seed(c['seed'])
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    (out/'config.json').write_text(json.dumps(c,indent=2))
    net=model(c,a.device); attach(net,c)
    opt=torch.optim.AdamW([{'params':v,'group_name':k} for k,v in net.parameter_groups().items() if v],lr=c['lr'],weight_decay=c['weight_decay'])
    scheduler=torch.optim.lr_scheduler.StepLR(opt,c['lr_decay_step'],c['lr_decay'])
    train=loader(c,c['train_split'],True,a.limit); val=loader(c,c['val_split'],limit=a.limit)
    dataset=train.dataset.dataset if hasattr(train.dataset,'dataset') else train.dataset
    wanted={str(v.relative_to(dataset.root)) for v in dataset.scenes[:a.limit or None]}
    if not wanted<=net.rule_cache.entries.keys() or not wanted<=net.outlier_cache.entries.keys(): raise RuntimeError('Cache does not cover the selected training split')
    best=float('inf'); step=a.start_step
    for epoch in range(a.epochs or c['epochs']):
        net.train()
        for batch in train:
            net.set_assignment_step(step); opt.zero_grad(set_to_none=True)
            result=forward(net,batch,a.device); loss=compute_loss(result)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            loss.backward(); norm=torch.nn.utils.clip_grad_norm_(net.network.parameters(),c['gradient_clip_norm'],error_if_nonfinite=True)
            opt.step(); step+=1
            print(json.dumps(dict(epoch=epoch,step=step,loss=float(loss.detach()),grad_norm=float(norm))),flush=True)
        metrics=evaluate(net,val,a.device); scheduler.step()
        payload=dict(state_dict={k:v.cpu() for k,v in net.state_dict().items() if not k.startswith('frontend.')},config=c,epoch=epoch,step=step,metrics=metrics,optimizer_state_dict=opt.state_dict(),scheduler_state_dict=scheduler.state_dict(),smoke=bool(a.limit or a.start_step))
        torch.save(payload,out/'last.pth')
        if metrics['rmse_m']<best: best=metrics['rmse_m']; torch.save(payload,out/'best.pth')
        print(json.dumps(metrics),flush=True)
if __name__=='__main__': main()
