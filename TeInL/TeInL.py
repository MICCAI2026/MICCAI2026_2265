import sys
from pprint import pformat
from typing import List

import encoder
import torch
import torch.nn as nn
from torch.nn import functional as F
import open_clip
from torch.amp import autocast
import numpy as np
try:
    import torch.distributed.nn
    from torch import distributed as dist

    has_distributed = True
except ImportError:
    has_distributed = False

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None


import torch
import torch.nn as nn

class LabelGuidedTextAggregator(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        
        
        self.ln_image = nn.LayerNorm(embed_dim)
        self.ln_text = nn.LayerNorm(embed_dim)
        
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout)
        
        self.norm_out = nn.LayerNorm(embed_dim)

    def forward(self, image_feats, all_text_feats, region_labels):
        """
        image_feats: (B, D)
        all_text_feats: (B, N, D)
        """
        
        query = image_feats.unsqueeze(1) # (B, 1, D)
        query = self.ln_image(query)
        
        
        if all_text_feats.dim() == 2:
            B = image_feats.shape[0]
            key = all_text_feats.unsqueeze(0).expand(B, -1, -1)
        else:
            key = all_text_feats
        
        key = self.ln_text(key)
        value = key 
        
        key_padding_mask = (region_labels == 0).bool()
        
        if key_padding_mask.all(dim=1).any():
             key_padding_mask[key_padding_mask.all(dim=1), 0] = False

        attn_output, _ = self.attn(
            query=query, 
            key=key, 
            value=value, 
            key_padding_mask=key_padding_mask
        )
        
        output = self.norm_out(attn_output.squeeze(1))
        
        return output
    

def gather_features(
    image_features,
    text_features,
    local_loss=False,
    gather_with_grad=False,
    rank=0,
    world_size=1,
    use_horovod=False  # included for signature continuity, though not used below
):
    """
    Gathers image and text features across distributed processes.

    Args:
        image_features: Tensor of shape (batch_size, feature_dim)
        text_features: Tensor of shape (batch_size, feature_dim)
        local_loss: bool, whether to apply local-only loss (exclude other ranks' features in grad)
        gather_with_grad: bool, whether to allow gradient flow through the gather operation
        rank: int, current process rank
        world_size: int, total number of processes
        use_horovod: bool, placeholder (not actively used here)

    Returns:
        all_image_features, all_text_features: concatenated tensors from all processes
    """
    if gather_with_grad:
        # Allows gradients to flow through the gathering operation
        gathered_image = torch.distributed.nn.all_gather(image_features)
        gathered_text = torch.distributed.nn.all_gather(text_features)
        all_image_features = torch.cat(gathered_image, dim=0)
        all_text_features = torch.cat(gathered_text, dim=0)
    else:
        # No gradient through gather
        gathered_image = [torch.zeros_like(image_features) for _ in range(world_size)]
        gathered_text = [torch.zeros_like(text_features) for _ in range(world_size)]
        dist.all_gather(gathered_image, image_features)
        dist.all_gather(gathered_text, text_features)

        if not local_loss:
            # Ensure local rank's originals are included even if grads aren't flowing
            gathered_image[rank] = image_features
            gathered_text[rank] = text_features

        all_image_features = torch.cat(gathered_image, dim=0)
        all_text_features = torch.cat(gathered_text, dim=0)

    return all_image_features, all_text_features

class ClipLoss(nn.Module):
    def __init__(
            self,
            local_loss=False,
            gather_with_grad=False,
            cache_labels=True,
            rank=0,
            world_size=1,
            use_horovod=False,
    ):
        super().__init__()
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad
        self.cache_labels = cache_labels
        self.rank = rank
        self.world_size = world_size
        self.use_horovod = use_horovod

        # cache state
        self.prev_num_logits = 0
        self.labels = {}

    def get_ground_truth(self, device, num_logits) -> torch.Tensor:
        # calculated ground-truth and cache if enabled
        if self.prev_num_logits != num_logits or device not in self.labels:
            labels = torch.arange(num_logits, device=device, dtype=torch.long)
            if self.world_size > 1 and self.local_loss:
                labels = labels + num_logits * self.rank
            if self.cache_labels:
                self.labels[device] = labels
                self.prev_num_logits = num_logits
        else:
            labels = self.labels[device]
        return labels

    def get_logits(self, content_features, positive_features, logit_scale):
        if self.world_size > 1:
            all_content_features, all_pos_features = gather_features(
                content_features, positive_features,
                self.local_loss, self.gather_with_grad, self.rank, self.world_size, self.use_horovod)

            if self.local_loss:
                logits_per_content = logit_scale * content_features @ all_pos_features.T
                logits_per_positive = logit_scale * positive_features @ all_content_features.T
            else:
                logits_per_content = logit_scale * all_content_features @ all_pos_features.T
                logits_per_positive = logits_per_content.T
        else:
            logits_per_content = logit_scale * content_features @ positive_features.T
            logits_per_positive = logit_scale * positive_features @ content_features.T
        
        return logits_per_content, logits_per_positive

    def forward(self, content_features, positive_features, logit_scale=20):
        device = content_features.device
        logits_per_content, logits_per_positive = self.get_logits(content_features, positive_features, logit_scale)

        labels = self.get_ground_truth(device, logits_per_content.shape[0])

        total_loss = (
            F.cross_entropy(logits_per_content, labels) +
            F.cross_entropy(logits_per_positive, labels)
        ) / 2

        return total_loss

class MatchingLoss(nn.Module):
    def __init__(
            self,
            local_loss=False,
            gather_with_grad=False,
            cache_labels=False,
            rank=0,
            world_size=1,
            use_horovod=False,
    ):
        super().__init__()
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad
        self.cache_labels = cache_labels
        self.rank = rank
        self.world_size = world_size
        self.use_horovod = use_horovod

    def forward(self, image_features, text_features, labels, logit_scale):
        logits_per_image = logit_scale * image_features @ text_features.T
        total_loss = F.binary_cross_entropy_with_logits(logits_per_image, labels)
        return total_loss

class TeInL(nn.Module):
    def __init__(
            self, content_encoder, style_encoder, decoder,
            local_batch_size=4, rank=0, world_size=1,moment=0.99
    ):
        super().__init__()
        self.local_bs = local_batch_size
        self.clip_loss2 = ClipLoss(rank=rank, world_size=world_size) 
        self.reconstruct_loss = nn.MSELoss()
        self.content_encoder = content_encoder
        self.style_encoder = style_encoder
        self.decoder = decoder
        self.text_encoder = open_clip.create_model_and_transforms('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')[0].text 
        self.momentum = moment
        self.aggregator = LabelGuidedTextAggregator() 
        self.match_loss = MatchingLoss(rank=rank, world_size=world_size) 
        self.style_match_loss = MatchingLoss(rank=rank, world_size=world_size) 
        self.scale_factor = nn.Parameter(torch.ones([]) * np.log(1 / 1)) 

        self.register_buffer('t1h_sty_poto', torch.randn(32).float()) 
        self.register_buffer('t2h_sty_poto', torch.randn(32).float()) 
        self.register_buffer('pdh_sty_poto', torch.randn(32).float()) 
        self.register_buffer('t1_sty_poto', torch.randn(32).float()) 
        self.register_buffer('t2_sty_poto', torch.randn(32).float()) 
        self.register_buffer('t1ce_sty_poto', torch.randn(32).float()) 
        self.register_buffer('flair_sty_poto', torch.randn(32).float()) 

        self.register_buffer('text_tokens_health', torch.randn(69, 64).long()) 
        self.register_buffer('text_tokens_invo', torch.randn(69, 64).long()) 
        self.register_buffer('text_tokens_inva', torch.randn(69, 64).long()) 
        self.register_buffer('text_tokens_sty', torch.randn(10, 64).long()) 
        text_tokens_H = torch.load('./SDR/atlas_token_hc_anat_HarvardOxford_gpt5.pth', map_location='cpu').detach() 
        text_tokens_IO = torch.load('./SDR/atlas_token_tumor_involvement_anat_HarvardOxford_gpt5.pth', map_location='cpu').detach() 
        text_tokens_IV = torch.load('./SDR/atlas_token_tumor_invasion_anat_HarvardOxford_gpt5.pth', map_location='cpu').detach() 
        text_tokens_S = torch.load('./SDR/atlas_token_mri_style_gpt5.pth', map_location='cpu').detach() 

        self.text_tokens_health.copy_(text_tokens_H) 
        self.text_tokens_invo.copy_(text_tokens_IO) 
        self.text_tokens_inva.copy_(text_tokens_IV) 
        self.text_tokens_sty.copy_(text_tokens_S) 
        
        self.proj_intensity = nn.Conv3d(32, 1, kernel_size=3, stride=1, padding=1, bias=True)

        self.proj_sty_proto = nn.Sequential(
                                nn.Linear(512, 256),
                                nn.GELU(),
                                nn.Linear(256, 128)
                                            ) 
        
        self.proj_sty_mri = nn.Sequential(
                                nn.Linear(32, 128),
                                nn.PReLU(),
                                nn.Linear(128, 128)
                                            ) 
        
        self.simsiam_projector = nn.Sequential(
            nn.Linear(512, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 2048, bias=False),
            nn.BatchNorm1d(2048, affine=False) 
        ) 

        self.simsiam_predictor = nn.Sequential(
            nn.Linear(2048, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 2048)
        ) 
           
    @torch.no_grad()
    def update_prototype(self, modality_lab: torch.Tensor, style_feat: torch.Tensor):
        modality_name = ['t1h', 't2h', 'pdh', 't1', 't2', 't1ce', 'flair']
        for cls in range(7):
            mask = (modality_lab == cls)
            if mask.any():
                new_feat = style_feat[mask].mean(dim=0)
                new_feat = new_feat.squeeze()
                proto = getattr(self, f"{modality_name[cls]}_sty_poto")
                updated = self.momentum * proto + (1 - self.momentum) * new_feat
                setattr(self, f"{modality_name[cls]}_sty_poto", updated)

    
    def forward(self, inp_bchwd: torch.Tensor, pos_bchwd: torch.Tensor, img_bchwd: torch.Tensor, modality_mask: torch.Tensor, sample_modality_id: torch.Tensor, label_h: torch.Tensor, label_io: torch.Tensor, label_iv: torch.Tensor):
        
        label_h = label_h.squeeze()
        label_io = label_io.squeeze()
        label_iv = label_iv.squeeze()
        sample_modality_id = sample_modality_id.squeeze() #B,
        modality_mask = modality_mask.squeeze() #B,

        # step1. encode prototypes 

        num_iters_h = self.text_tokens_health.shape[0] // self.local_bs
        encoded_text_tokens_list_h = []
        for i in range(num_iters_h):
            text_tokens_batch = self.text_tokens_health[i*self.local_bs:(i+1)*self.local_bs]
            encoded_text_tokens_batch, _ = self.text_encoder(text_tokens_batch)
            encoded_text_tokens_list_h.append(encoded_text_tokens_batch)
        # process remaining tokens
        if self.text_tokens_health.shape[0] % self.local_bs != 0:
            text_tokens_batch = self.text_tokens_health[num_iters_h*self.local_bs:]
            encoded_text_tokens_batch, _ = self.text_encoder(text_tokens_batch)
            encoded_text_tokens_list_h.append(encoded_text_tokens_batch)
        text_prototypes_h = torch.cat(encoded_text_tokens_list_h, dim=0)

        #process involvement
        num_iters_io = self.text_tokens_invo.shape[0] // self.local_bs
        encoded_text_tokens_list_io = []
        for i in range(num_iters_io):
            text_tokens_batch = self.text_tokens_invo[i*self.local_bs:(i+1)*self.local_bs]
            encoded_text_tokens_batch, _ = self.text_encoder(text_tokens_batch)
            encoded_text_tokens_list_io.append(encoded_text_tokens_batch)
        # process remaining tokens
        if self.text_tokens_invo.shape[0] % self.local_bs != 0:
            text_tokens_batch = self.text_tokens_invo[num_iters_io*self.local_bs:]
            encoded_text_tokens_batch, _ = self.text_encoder(text_tokens_batch)
            encoded_text_tokens_list_io.append(encoded_text_tokens_batch)
        text_prototypes_io = torch.cat(encoded_text_tokens_list_io, dim=0)

        #process invasion
        num_iters_iv = self.text_tokens_inva.shape[0] // self.local_bs
        encoded_text_tokens_list_iv = []
        for i in range(num_iters_iv):
            text_tokens_batch = self.text_tokens_inva[i*self.local_bs:(i+1)*self.local_bs]
            encoded_text_tokens_batch, _ = self.text_encoder(text_tokens_batch)
            encoded_text_tokens_list_iv.append(encoded_text_tokens_batch)
        # process remaining tokens
        if self.text_tokens_inva.shape[0] % self.local_bs != 0:
            text_tokens_batch = self.text_tokens_inva[num_iters_iv*self.local_bs:]
            encoded_text_tokens_batch, _ = self.text_encoder(text_tokens_batch)
            encoded_text_tokens_list_iv.append(encoded_text_tokens_batch)
        text_prototypes_iv = torch.cat(encoded_text_tokens_list_iv, dim=0)

        #process style
        num_iters_sty = self.text_tokens_sty.shape[0] // self.local_bs
        encoded_text_tokens_list_sty = []
        for i in range(num_iters_sty):
            text_tokens_batch = self.text_tokens_sty[i*self.local_bs:(i+1)*self.local_bs]
            encoded_text_tokens_batch, _ = self.text_encoder(text_tokens_batch)
            encoded_text_tokens_list_sty.append(encoded_text_tokens_batch)
        # process remaining tokens
        if self.text_tokens_sty.shape[0] % self.local_bs != 0:
            text_tokens_batch = self.text_tokens_sty[num_iters_sty*self.local_bs:]
            encoded_text_tokens_batch, _ = self.text_encoder(text_tokens_batch)
            encoded_text_tokens_list_sty.append(encoded_text_tokens_batch)
        text_prototypes_sty = torch.cat(encoded_text_tokens_list_sty, dim=0)
        text_prototypes_sty = self.proj_sty_proto(text_prototypes_sty) #project to 128dim for style alignment

        # step2. Encode content

        con_fea_bcfffs: List[torch.Tensor] = self.content_encoder(inp_bchwd)
        con_fea_bcfffs.reverse()  
        
        #step3. Encode: style 
        sty_fea_bsfffs: torch.Tensor = self.style_encoder(inp_bchwd)
        #updata prototype
        self.update_prototype(modality_lab=modality_mask.squeeze(),style_feat=sty_fea_bsfffs)

        #step4. Encode: content of positive sample 
        con_pos_local_features: torch.Tensor = self.content_encoder(pos_bchwd)[-1]

        #content consistent loss
        con_local_features = con_fea_bcfffs[0]
        con_global_features = con_local_features.mean(dim=(2, 3, 4))
        con_global_features_norm = con_global_features / con_global_features.norm(dim=1, keepdim=True)

        con_pos_global_features = con_pos_local_features.mean(dim=(2, 3, 4))

        z1 = self.simsiam_projector(con_global_features)
        z2 = self.simsiam_projector(con_pos_global_features)
        
        p1 = self.simsiam_predictor(z1)
        p2 = self.simsiam_predictor(z2)
        
        
        loss_consistency = 0.5 * self.simsiam_loss(p1, z2) + 0.5 * self.simsiam_loss(p2, z1)

        clip_loss1 = loss_consistency
        
        combined_label = torch.cat([label_h, label_io, label_iv], dim=1).float()
        combined_text_feature_pyto = torch.cat([text_prototypes_h, text_prototypes_io, text_prototypes_iv], dim=0)
        
        target_text_feat = self.aggregator(
            image_feats=con_global_features,
            all_text_feats=combined_text_feature_pyto, 
            region_labels=combined_label
        ) 
        
        text_norm = target_text_feat / target_text_feat.norm(dim=1, keepdim=True) 
        clip_loss2 = self.clip_loss2(con_global_features_norm, text_norm, 20)
        logit_scale = self.scale_factor.exp()
        match_loss = self.match_loss(con_global_features_norm,combined_text_feature_pyto/combined_text_feature_pyto.norm(dim=1, keepdim=True), combined_label, logit_scale)

        # step5. Decode and reconstruct
        for_tu_bchwd = []  
        for_ixi_bchwd = []
        for_hcp_bchwd = []
        rec_tu_loss = 0
        rec_ixi_loss = 0
        rec_hcp_loss = 0

        mask_tu = (sample_modality_id == 0)
        mask_ixi = (sample_modality_id == 1)
        mask_hcp = (sample_modality_id >= 1)

        if mask_tu.any():
            for_tu_bchwd = [x[mask_tu] for x in con_fea_bcfffs]
            
        if mask_ixi.any():
            for_ixi_bchwd = [x[mask_ixi] for x in con_fea_bcfffs]

        if mask_hcp.any():
            for_hcp_bchwd = [x[mask_hcp] for x in con_fea_bcfffs]

        if len(for_tu_bchwd)>0:
            out_bchwd_t1 = self.decoder(self.t1_sty_poto, for_tu_bchwd)
            rec_bchwd_t1 = self.proj_intensity(out_bchwd_t1)
            out_bchwd_t1ce = self.decoder(self.t1ce_sty_poto, for_tu_bchwd)
            rec_bchwd_t1ce = self.proj_intensity(out_bchwd_t1ce)
            out_bchwd_t2 = self.decoder(self.t2_sty_poto, for_tu_bchwd)
            rec_bchwd_t2 = self.proj_intensity(out_bchwd_t2)
            out_bchwd_flair = self.decoder(self.flair_sty_poto, for_tu_bchwd)
            rec_bchwd_flair = self.proj_intensity(out_bchwd_flair)
            output_recon_tu = torch.cat([rec_bchwd_t1,rec_bchwd_t1ce,rec_bchwd_t2,rec_bchwd_flair],dim=1)
            rec_tu_loss = self.reconstruct_loss(output_recon_tu, img_bchwd[sample_modality_id==0,0:4,]) * (sample_modality_id==0).sum()

        if len(for_ixi_bchwd)>0:
            out_bchwd_pd = self.decoder(self.pdh_sty_poto, for_ixi_bchwd)
            rec_bchwd_pd = self.proj_intensity(out_bchwd_pd)
            rec_ixi_loss = self.reconstruct_loss(rec_bchwd_pd, img_bchwd[sample_modality_id==1,2,]) * (sample_modality_id==1).sum()

        if len(for_hcp_bchwd)>0:
            out_bchwd_t1 = self.decoder(self.t1h_sty_poto, for_hcp_bchwd)
            rec_bchwd_t1 = self.proj_intensity(out_bchwd_t1)
            out_bchwd_t2 = self.decoder(self.t2h_sty_poto, for_hcp_bchwd)
            rec_bchwd_t2 = self.proj_intensity(out_bchwd_t2)
            output_recon_hcp = torch.cat([rec_bchwd_t1,rec_bchwd_t2],dim=1)
            rec_hcp_loss = self.reconstruct_loss(output_recon_hcp, img_bchwd[sample_modality_id>=1,0:2,]) * (sample_modality_id>=1).sum()

        recon_loss = (rec_tu_loss + rec_ixi_loss + rec_hcp_loss) / (((sample_modality_id==0).sum())+((sample_modality_id==1).sum())+((sample_modality_id>=1).sum()))

        #style prototype consistent 
        sty_fea_norm = sty_fea_bsfffs.squeeze() # B,32
        sty_fea_norm = self.proj_sty_mri(sty_fea_norm) #B,128
        sty_fea_norm = sty_fea_norm / sty_fea_norm.norm(dim=1, keepdim=True) #B,128

        style_label = torch.zeros(size=(sty_fea_norm.shape[0],7)) 
        for i in range(sty_fea_norm.shape[0]): 
            style_label[i,int(modality_mask[i].cpu())] = 1 #Bs,7
        text_prototypes_sty = text_prototypes_sty[[0,2,4,5,6,7,8],] #7,128 
        text_prototypes_sty = text_prototypes_sty / text_prototypes_sty.norm(dim=1, keepdim=True) 
        clip_loss3 = self.style_match_loss(sty_fea_norm, text_prototypes_sty, style_label.float().to('cuda'), logit_scale)

        loss = clip_loss1 + clip_loss2 + clip_loss3 + recon_loss + match_loss

        return loss, recon_loss, clip_loss1, clip_loss2, clip_loss3
    

    def simsiam_loss(self, p, z):
        z = z.detach()
        p = F.normalize(p, dim=1)  
        z = F.normalize(z, dim=1)  
        return -(p * z).sum(dim=1).mean()

    def unpatchify(self, bln):
        p = self.downsample_ratio
        h = w = d = self.fmap_size
        B, C = bln.shape[0], bln.shape[-1] // p ** 3
        bln = bln.reshape(shape=(B, h, w, d, p, p, p, C))
        bln = torch.einsum('bhwdpqrc->bchpwqdr', bln)
        bchwd = bln.reshape(shape=(B, C, h * p, w * p, d * p))
        return bchwd

    def calculate_rec_loss(self, rec, target, mask): 
        target = target / target.norm(dim=1, keepdim=True)
        rec = rec / rec.norm(dim=1, keepdim=True)
        active = mask.int()
        rec_loss = (1 - (target * rec).sum(1)).unsqueeze(1)
        rec_loss = rec_loss.mul_(active).sum() / (active.sum() + 1e-8)

        return rec_loss
    
    def __repr__(self):
        return (
            f'\n'
            f'[TeInL.config]: {pformat(self.get_config(), indent=2, width=250)}\n'
            f'[TeInL.structure]: {super(TeInL, self).__repr__().replace(TeInL.__name__, "")}'
        )
    
    def get_config(self):
        return {
            # self
            
            # enc
            'content_encoder.input_size': self.content_encoder.input_size,
            'style_encoder.input_size': self.style_encoder.input_size,
            # dec
            'decoder.width': self.decoder.width,
        }
    
    def state_dict(self, destination=None, prefix='', keep_vars=False, with_config=False):
        state = super(TeInL, self).state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)
        if with_config:
            state['config'] = self.get_config()
        return state
    
    def load_state_dict(self, state_dict, strict=True):
        config: dict = state_dict.pop('config', None)
        incompatible_keys = super(TeInL, self).load_state_dict(state_dict, strict=strict)
        if config is not None:
            for k, v in self.get_config().items():
                ckpt_v = config.get(k, None)
                if ckpt_v != v:
                    err = f'[TeInL.load_state_dict] config mismatch:  this.{k}={v} (ckpt.{k}={ckpt_v})'
                    if strict:
                        raise AttributeError(err)
                    else:
                        print(err, file=sys.stderr)
        return incompatible_keys
    
    def denorm_for_vis(self, normalized_im, mean, std):
        normalized_im = (normalized_im * std).add_(mean)
        return torch.clamp(normalized_im, 0, 1)
