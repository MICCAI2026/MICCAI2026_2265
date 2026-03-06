import datetime
import math
import sys
import time
import warnings
from functools import partial
from typing import List

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.amp import autocast

import dist
from models.unet import ReconstructDecoder
from models import build_encoder
from sampler import DistInfiniteBatchSampler, worker_init_fn
from TeInL import TeInL
from utils import arg_util, misc
from utils.mri import build_dataset_to_pretrain
from utils.lr_control import lr_wd_annealing, get_param_groups


class LocalDDP(torch.nn.Module):
    def __init__(self, module):
        super(LocalDDP, self).__init__()
        self.module = module
    
    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def main_pt():
    warnings.filterwarnings("ignore") 
    
    args: arg_util.Args = arg_util.init_dist_and_get_args()
    print(f'initial args:\n{str(args)}')
    args.log_epoch()

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False # tf32 induces expected NLCC loss values
    
    # build data
    print(f'[build data for pre-training] ...\n')
    dataset_train = build_dataset_to_pretrain(args.data_path, args.input_size)
    data_loader_train = DataLoader(
        dataset=dataset_train, num_workers=args.dataloader_workers, pin_memory=False,
        batch_sampler=DistInfiniteBatchSampler(
            dataset_len=len(dataset_train), glb_batch_size=args.glb_batch_size,
            shuffle=True, filling=True, rank=dist.get_rank(), world_size=dist.get_world_size(),
        ), worker_init_fn=worker_init_fn, persistent_workers=True
    )
    itrt_train, iters_train = iter(data_loader_train), len(data_loader_train)
    print(f'[dataloader] gbs={args.glb_batch_size}, lbs={args.batch_size_per_gpu}, iters_train={iters_train}')
    
    # build encoder and decoder
    cont_enc = build_encoder(cnn_type='content', input_size=args.input_size)
    sty_enc = build_encoder(cnn_type='style', input_size=args.input_size)
    dec = ReconstructDecoder()
    model_without_ddp = TeInL(content_encoder=cont_enc, style_encoder=sty_enc, decoder=dec, rank=dist.get_rank(), world_size=dist.get_world_size(), moment=0.9).to(args.device)
    print(f'[PT model] model = {model_without_ddp}\n')
    if dist.initialized():
        model: DistributedDataParallel = DistributedDataParallel(model_without_ddp, device_ids=[dist.get_local_rank()], find_unused_parameters=True, broadcast_buffers=False)
    else:
        model = LocalDDP(model_without_ddp)
    
    # build optimizer and lr_scheduler
    param_groups: List[dict] = get_param_groups(model_without_ddp, nowd_keys={'cls_token', 'pos_embed', 'mask_token', 'gamma'})
    opt_clz = {
        'sgd': partial(torch.optim.SGD, momentum=0.9, nesterov=True),
        'adamw': partial(torch.optim.AdamW, betas=(0.9, args.ada)),
    }[args.opt]
    optimizer = opt_clz(params=param_groups, lr=args.lr, weight_decay=0.0)
    print(f'[optimizer] optimizer({opt_clz}) ={optimizer}\n')
    
    # try to resume
    ep_start, performance_desc = misc.load_checkpoint(args.resume_from, model_without_ddp, optimizer)
    if ep_start >= args.ep: # load from a complete checkpoint file
        print(f'  [*] [PT already done]    Min/Last Recon Loss: {performance_desc}')
    else:   # perform pre-training
        tb_lg = misc.TensorboardLogger(args.tb_lg_dir, is_master=dist.is_master(), prefix='pt')
        min_loss = 1e9
        print(f'[PT start] from ep{ep_start}')

        if args.amp:
            scaler = GradScaler("cuda")
        else:
            scaler = None
        
        pt_start_time = time.time()
        for ep in range(ep_start, args.ep):
            ep_start_time = time.time()
            tb_lg.set_step(ep * iters_train)
            if hasattr(itrt_train, 'set_epoch'):
                itrt_train.set_epoch(ep)
            
            stats = pre_train_one_ep(ep, args, tb_lg, itrt_train, iters_train, model, optimizer, scaler)
            last_loss = stats['last_loss']
            last_content_ana_loss = stats['last_content_ana_loss']
            last_content_clip_loss = stats['last_content_clip_loss']
            last_style_clip_loss = stats['last_style_clip_loss']
            last_recon_loss = stats['last_recon_loss']
            min_loss = min(min_loss, last_loss)
            performance_desc = f'{min_loss:.4f} {last_loss:.4f} {last_content_ana_loss:.4f} {last_content_clip_loss:.4f} {last_style_clip_loss:.4f} {last_recon_loss:.4f}'
            
            misc.save_checkpoint(f'{args.model}_still_pretraining.pth', args, ep, performance_desc, model_without_ddp.state_dict(with_config=True), optimizer.state_dict())

            if ep % 20 == 0:
                misc.save_checkpoint(f'{args.model}_ep{ep}.pth', args, ep, performance_desc, model_without_ddp.state_dict(with_config=True), optimizer.state_dict())
            
            ep_cost = round(time.time() - ep_start_time, 2) + 1    # +1s: approximate the following logging cost
            remain_secs = (args.ep-1 - ep) * ep_cost
            remain_time = datetime.timedelta(seconds=round(remain_secs))
            finish_time = time.strftime("%m-%d %H:%M", time.localtime(time.time() + remain_secs))
            print(f'  [*] [ep{ep}/{args.ep}]    Min/Last/Smooth/Diff/Recon Loss: {performance_desc},    Cost: {ep_cost}s,    Remain: {remain_time},    Finish @ {finish_time}')
            
            args.cur_ep = f'{ep + 1}/{args.ep}'
            args.remain_time, args.finish_time = str(remain_time), str(finish_time)
            args.last_loss = last_loss
            args.log_epoch()
            
            tb_lg.update(min_loss=min_loss, head='train', step=ep)
            tb_lg.update(rest_hours=round(remain_secs/60/60, 2), head='z_burnout', step=ep)
            tb_lg.flush()
        
        # finish pre-training
        tb_lg.update(min_loss=min_loss, head='result', step=ep_start)
        tb_lg.update(min_loss=min_loss, head='result', step=args.ep)
        tb_lg.flush()
        print(f'final args:\n{str(args)}')
        print('\n\n')
        print(f'  [*] [PT finished]    Min/Last Recon Loss: {performance_desc},    Total Cost: {(time.time() - pt_start_time) / 60 / 60:.1f}h\n')
        print('\n\n')
        tb_lg.close()
        time.sleep(10)
    
    args.remain_time, args.finish_time = '-', time.strftime("%m-%d %H:%M", time.localtime(time.time()))
    args.log_epoch()


def pre_train_one_ep(ep, args: arg_util.Args, tb_lg: misc.TensorboardLogger, itrt_train, iters_train, model: DistributedDataParallel, optimizer, scaler):
    model.train()
    me = misc.MetricLogger(delimiter='  ')
    me.add_meter('max_lr', misc.SmoothedValue(window_size=1, fmt='{value:.5f}'))
    header = f'[PT] Epoch {ep}:'
    
    warnings.filterwarnings("ignore") 
    optimizer.zero_grad()
    early_clipping = args.clip > 0 and not hasattr(optimizer, 'global_grad_norm')
    late_clipping = hasattr(optimizer, 'global_grad_norm')
    if early_clipping:
        params_req_grad = [p for p in model.parameters() if p.requires_grad]
    
    for it, (inp) in enumerate(me.log_every(iters_train, itrt_train, args.print_freq, header)):
        # adjust lr and wd
        min_lr, max_lr, min_wd, max_wd = lr_wd_annealing(optimizer, args.lr, args.wd, args.wde, it + ep * iters_train, args.wp_ep * iters_train, args.ep * iters_train)
        
        # forward and backward
        inp_t = torch.cat([t['Anchor_image'] for t in inp], dim=0).to(args.device, non_blocking=True)
        ref_t = torch.cat([t['Positive_image'] for t in inp], dim=0).to(args.device, non_blocking=True)

        inp_img = torch.cat([t['image'] for t in inp], dim=0).to(args.device, non_blocking=True)
        inp_lh = torch.cat([t['label_health'] for t in inp], dim=0).to(args.device, non_blocking=True)
        inp_lio = torch.cat([t['label_involvement'] for t in inp], dim=0).to(args.device, non_blocking=True)
        inp_liv = torch.cat([t['label_invasion'] for t in inp], dim=0).to(args.device, non_blocking=True)
        inp_mms = torch.cat([t["modality_mask"] for t in inp], dim=0).to(args.device, non_blocking=True) 
        inp_smi = torch.cat([t["sample_modality_id"] for t in inp], dim=0).to(args.device, non_blocking=True) 
        
        loss, recon_loss, content_ana_loss, content_clip_loss, style_clip_loss = model(inp_t, ref_t, inp_img, inp_mms, inp_smi, inp_lh, inp_lio, inp_liv)
        grad_norm = None

        if not math.isfinite(loss):
            print(f'[rk{dist.get_rank():02d}] Loss is {loss}, skip this step!')
            loss = None
            optimizer.zero_grad()
            torch.cuda.synchronize()
            # sys.exit(-1)
            continue

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if early_clipping: grad_norm = torch.nn.utils.clip_grad_norm_(params_req_grad, args.clip).item()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if early_clipping: grad_norm = torch.nn.utils.clip_grad_norm_(params_req_grad, args.clip).item()
            optimizer.step()
            if late_clipping: grad_norm = optimizer.global_grad_norm

        loss = loss.item()
        content_ana_loss = content_ana_loss.item()
        style_clip_loss = style_clip_loss.item()
        content_clip_loss = content_clip_loss.item()
        recon_loss = recon_loss.item()
 
        optimizer.zero_grad()
        
        torch.cuda.synchronize()
        
        # log
        me.update(last_loss=loss)
        me.update(last_content_ana_loss=content_ana_loss)
        me.update(last_content_clip_loss=content_clip_loss)
        me.update(last_style_clip_loss=style_clip_loss)
        me.update(last_recon_loss=recon_loss)
        me.update(max_lr=max_lr)
        tb_lg.update(loss=me.meters['last_loss'].global_avg, head='train_loss')
        tb_lg.update(smooth_loss=me.meters['last_content_ana_loss'].global_avg, head='train_content_ana_loss')
        tb_lg.update(smooth_loss=me.meters['last_content_clip_loss'].global_avg, head='train_content_clip_loss')
        tb_lg.update(warp_loss=me.meters['last_style_clip_loss'].global_avg, head='train_style_clip_loss')
        tb_lg.update(recon_loss=me.meters['last_recon_loss'].global_avg, head='train_recon_loss')
        tb_lg.update(sche_lr=max_lr, head='train_hp/lr_max')
        tb_lg.update(sche_lr=min_lr, head='train_hp/lr_min')
        tb_lg.update(sche_wd=max_wd, head='train_hp/wd_max')
        tb_lg.update(sche_wd=min_wd, head='train_hp/wd_min')
        
        if grad_norm is not None:
            me.update(orig_norm=grad_norm)
            tb_lg.update(orig_norm=grad_norm, head='train_hp')
        tb_lg.set_step()
    
    me.synchronize_between_processes()
    return {k: meter.global_avg for k, meter in me.meters.items()}


if __name__ == '__main__':
    main_pt()
