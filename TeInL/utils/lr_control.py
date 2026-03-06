import math
from pprint import pformat


def lr_wd_annealing(optimizer, peak_lr, wd, wd_end, cur_it, wp_it, max_it):
    wp_it = round(wp_it)
    if cur_it < wp_it:
        cur_lr = 0.005 * peak_lr + 0.995 * peak_lr * cur_it / wp_it
    else:
        ratio = (cur_it - wp_it) / (max_it - 1 - wp_it)
        cur_lr = 0.001 * peak_lr + 0.999 * peak_lr * (0.5 + 0.5 * math.cos(math.pi * ratio))
    
    ratio = cur_it / (max_it - 1)
    cur_wd = wd_end + (wd - wd_end) * (0.5 + 0.5 * math.cos(math.pi * ratio))
    
    min_lr, max_lr = cur_lr, cur_lr
    min_wd, max_wd = cur_wd, cur_wd
    for param_group in optimizer.param_groups:
        scaled_lr = param_group['lr'] = cur_lr * param_group.get('lr_scale', 1)  # 'lr_scale' could be assigned
        min_lr, max_lr = min(min_lr, scaled_lr), max(max_lr, scaled_lr)
        scaled_wd = param_group['weight_decay'] = cur_wd * param_group.get('weight_decay_scale', 1)  # 'weight_decay_scale' could be assigned
        min_wd, max_wd = min(min_wd, scaled_wd), max(max_wd, scaled_wd)
    return min_lr, max_lr, min_wd, max_wd


def get_param_groups(model, nowd_keys=(), text_encoder_lr_scale=0.05):
    """
    Args:
        text_encoder_lr_scale: 文本编码器的学习率倍率，建议 0.01 ~ 0.1
    """
    para_groups, para_groups_dbg = {}, {}
    
    
    text_prefix = "text_encoder"

    for name, para in model.named_parameters():
        if not para.requires_grad:
            continue  

       
        if len(para.shape) == 1 or name.endswith('.bias') or any(k in name for k in nowd_keys):
            wd_scale = 0.
            decay_key = 'no_decay'
        else:
            wd_scale = 1.
            decay_key = 'decay'
        
       
        if text_prefix in name:
            lr_scale = text_encoder_lr_scale
            module_key = 'text'
        else:
            lr_scale = 1.0
            module_key = 'base'
        
      
        group_name = f"{module_key}_{decay_key}"
        
        if group_name not in para_groups:
            para_groups[group_name] = {
                'params': [], 
                'weight_decay_scale': wd_scale, 
                'lr_scale': lr_scale
            }
            para_groups_dbg[group_name] = {
                'params': [], 
                'weight_decay_scale': wd_scale, 
                'lr_scale': lr_scale
            }
        
        para_groups[group_name]['params'].append(para)
        para_groups_dbg[group_name]['params'].append(name)
    
   
    for g_name, g_info in para_groups_dbg.items():
        
        print(f"  Group [{g_name}]: {len(g_info['params'])} params | "
              f"WD_scale={g_info['weight_decay_scale']} | LR_scale={g_info['lr_scale']}")
        g_info['params'] = pformat(', '.join(g_info['params']), width=200) 
    
    print(f'[get_param_groups] details: \n{pformat(para_groups_dbg, indent=2, width=250)}\n')
    return list(para_groups.values())
