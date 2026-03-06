from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.blocks.convolutions import Convolution
from typing import Union, List

def build_encoder(cnn_type: str, input_size: int, in_channel: int):
    from encoder import DenseEncoder
    if cnn_type=='content':
        cnn = UNetEncoder(in_chans=in_channel)
    if cnn_type=='style':
        cnn = StyleEncoder()
    return DenseEncoder(cnn, input_size=input_size)

class LinearBlock(nn.Module):
    def __init__(self, input_dim, output_dim, norm='none', activation='prelu'):
        super(LinearBlock, self).__init__()
        use_bias = True
        # initialize fully connected layer
        self.fc = nn.Linear(input_dim, output_dim, bias=use_bias)
        # initialize normalization
        norm_dim = output_dim
        if norm == 'bn':
            self.norm = nn.BatchNorm1d(norm_dim)
        elif norm == 'in':
            self.norm = nn.InstanceNorm1d(norm_dim)
        elif norm == 'none':
            self.norm = None
        # initialize activation
        if activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'prelu':
            self.activation = nn.PReLU()
        elif activation == 'none':
            self.activation = None
    
    def forward(self, x):
        out = self.fc(x)
        if self.norm:
            out = self.norm(out)
        if self.activation:
            out = self.activation(out)
        return out
    
class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, dim, n_blk, norm='none', activ='prelu'):
        super(MLP, self).__init__()
        self.model = []
        self.model += [LinearBlock(input_dim, dim, norm=norm, activation=activ)]
        for i in range(n_blk - 2):
            self.model += [LinearBlock(dim, dim, norm=norm, activation=activ)]
        self.model += [LinearBlock(dim, output_dim, norm='none', activation='none')] # no output activations
        self.model = nn.Sequential(*self.model)
    def forward(self, x):
        return self.model(x.unsqueeze(0))
    
class DeepAggregationMLP(nn.Module):
    def __init__(self, input_dim, output_dim, dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, input_dim),  
            nn.PReLU(),
            nn.Linear(input_dim, dim),  
            nn.PReLU(),
            nn.Linear(dim, output_dim)   
        )

    def forward(self, x):
        x = torch.cat(x, dim=-1)  # [..., 64]
        return self.mlp(x)  # [..., 16]
    

class AdaptiveInstanceNorm3d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super(AdaptiveInstanceNorm3d, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        # weight and bias are dynamically assigned
        self.weight = None
        self.bias = None
        # just dummy buffers, not used
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
    
    def forward(self, x):
        assert self.weight is not None and self.bias is not None, "Please assign weight and bias before calling AdaIN!"
        b, c = x.size(0), x.size(1)
        running_mean = self.running_mean.repeat(b)
        running_var = self.running_var.repeat(b)
        # Apply instance norm
        x_reshaped = x.contiguous().view(1, b * c, *x.size()[2:])
        out = F.batch_norm(
            x_reshaped, running_mean, running_var, self.weight.repeat(b), self.bias.repeat(b),
            True, self.momentum, self.eps)
        return out.view(b, c, *x.size()[2:])
    
    def __repr__(self):
        return self.__class__.__name__ + '(' + str(self.num_features) + ')'
    
class UNetEncoder(nn.Module):
    def __init__(self, 
                 in_chans=1, 
                 depths=[2, 2, 2, 2, 1], 
                 dims=[32, 64, 128, 256, 512],
                 ):
        super().__init__()

        self.stem = self._get_bottom_layer(in_chans, dims[0])
        self.stages = nn.ModuleList() 
        self.downsample_layers = nn.ModuleList()
        self.n_stages = len(depths)
        self.dims = dims
        
        for i in range(len(depths)):
            stage = nn.Sequential(
                *[self._get_bottom_layer(dims[i], dims[i]) for j in range(depths[i]-1)],
            )
            if i != len(depths) - 1:
                self.downsample_layers.append(self._get_down_layer(dims[i], dims[i+1]))

            self.stages.append(stage)

    def _get_bottom_layer(self, in_channels, out_channels):
        return nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.InstanceNorm3d(out_channels),
                nn.PReLU(),
        )

    def _get_down_layer(self, in_channels, out_channels):
        return nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
                nn.InstanceNorm3d(out_channels),
                nn.PReLU(),
        )
    
    def get_downsample_ratio(self) -> int:
        return 2 ** (self.n_stages - 1)
    
    def get_feature_map_channels(self) -> List[int]:
        return self.dims
    
    def forward(self, inp_bchwd: torch.Tensor, hierarchical=False):
        if hierarchical:
            x = self.stem(inp_bchwd)
            ls = []
            for i in range(self.n_stages):
                x = self.stages[i](x)             
                ls.append(x)
                if i != self.n_stages - 1:
                    x = self.downsample_layers[i](x)
            return ls
        else:
            raise NotImplementedError
        

class StyleEncoder(nn.Module):
    def __init__(self, 
                 in_chans=1, 
                 depths=[1, 1, 1, 1], 
                 dims=[32, 64, 128, 32],
                 ):
        super().__init__()

        self.stages = nn.ModuleList() 
        self.n_stages = len(depths)
        self.dims = dims
        
        for i in range(len(depths)):
            if i==0:
                stage = nn.Sequential(
                *[self._get_bottom_layer(in_chans, dims[i]) for j in range(depths[i])],
            )
            else:
                if i==2:
                    stage = nn.Sequential(
                    *[self._get_bottom_layer(dims[i-1], dims[i], 2) for j in range(depths[i])],
                )
                else:
                    stage = nn.Sequential(
                        *[self._get_bottom_layer(dims[i-1], dims[i]) for j in range(depths[i])],
                )
            self.stages.append(stage)

    def _get_bottom_layer(self, in_channels, out_channels, stride=1):
        return nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                nn.PReLU(),
        )

    
    def get_downsample_ratio(self) -> int:
        return 2 ** (self.n_stages - 1)
    
    def get_feature_map_channels(self) -> List[int]:
        return self.dims
    
    def forward(self, inp_bchwd: torch.Tensor, hierarchical=False):
        if hierarchical:
            x = inp_bchwd
            for i in range(self.n_stages):
                x = self.stages[i](x)             
            out = nn.AdaptiveAvgPool3d(1)(x)
            return out
        else:
            raise NotImplementedError
        
#AdaNorm
class UNetDecoder(nn.Module):
    """
    This is a template for your custom ConvNet.
    It is required to implement the following three functions: `get_downsample_ratio`, `get_feature_map_channels`, `forward`.
    You can refer to the implementations in `pretrain\models\resnet.py` for an example.
    """
    def __init__(self,  
                 depths=[2, 2, 2, 2, 0], 
                 dims=[32, 64, 128, 256, 512],
                 sparse=True,
                 use_checkpoints=False,
                 ):
        super().__init__()

        self.stages = nn.ModuleList() 
        self.upsample_layers = nn.ModuleList()
        
        
        self.n_stages = len(depths)
        self.dims = dims
        self.width = dims
        
        
        for i in range(len(depths)-1, -1, -1):
            if depths[i] > 0:
                stage = nn.Sequential(
                    self._get_bottom_layer(dims[i] * 2, dims[i]),
                    *[self._get_bottom_layer(dims[i], dims[i]) for j in range(depths[i]-1)],
                )
                self.stages.append(stage)

            if i != 0:
                self.upsample_layers.append(self._get_up_layer(dims[i], dims[i-1]))   

    def _get_up_layer(self, in_channels, out_channels):
        return nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2, bias=False)

    def _get_bottom_layer(self, in_channels, out_channels):
        return nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
                AdaptiveInstanceNorm3d(out_channels),
                nn.PReLU(),
        )
    
    
    def forward(self, to_dec: List[torch.Tensor]):
        x = to_dec[0]

        for i, d in enumerate(self.stages):
            x = self.upsample_layers[i](x)
            if i + 1 < len(to_dec):
                x = torch.cat([x, to_dec[i+1]], dim=1)
            x = d(x)

        return x

#InstanceNorm
class UNetDecoder_Base(nn.Module):
    """
    This is a template for your custom ConvNet.
    It is required to implement the following three functions: `get_downsample_ratio`, `get_feature_map_channels`, `forward`.
    You can refer to the implementations in `pretrain\models\resnet.py` for an example.
    """
    def __init__(self,  
                 depths=[2, 2, 2, 2, 0], 
                 dims=[16, 32, 64, 128, 256],
                 sparse=True,
                 use_checkpoints=False,
                 ):
        super().__init__()

        self.stages = nn.ModuleList() 
        self.upsample_layers = nn.ModuleList()
        
        
        self.n_stages = len(depths)
        self.dims = dims
        self.width = dims
        
        for i in range(len(depths)-1, -1, -1):
            if depths[i] > 0:
                stage = nn.Sequential(
                    self._get_bottom_layer(dims[i] * 2, dims[i]),
                    *[self._get_bottom_layer(dims[i], dims[i]) for j in range(depths[i]-1)],
                )
                self.stages.append(stage)

            if i != 0:
                self.upsample_layers.append(self._get_up_layer(dims[i], dims[i-1]))   

    def _get_up_layer(self, in_channels, out_channels):
        return nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2, bias=False)

    def _get_bottom_layer(self, in_channels, out_channels):
        return nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.InstanceNorm3d(out_channels),
                nn.PReLU(),
        )
    
    
    def forward(self, to_dec: List[torch.Tensor]):
        x = to_dec[0]

        for i, d in enumerate(self.stages):
            x = self.upsample_layers[i](x)
            if i + 1 < len(to_dec):
                x = torch.cat([x, to_dec[i+1]], dim=1)
            x = d(x)

        return x
    
class ReconstructDecoder(nn.Module):
    """
    This is a template for your custom ConvNet.
    It is required to implement the following three functions: `get_downsample_ratio`, `get_feature_map_channels`, `forward`.
    You can refer to the implementations in `pretrain\models\resnet.py` for an example.
    """
    def __init__(self,  
                 depths=[2, 2, 2, 2, 0], 
                 dims=[32, 64, 128, 256, 512],
                 style_dim=32,
                 mlp_dim=64,
                 sparse=True,
                 use_checkpoints=False,
                 ):
        super().__init__()

        self.dec = UNetDecoder(depths=depths, dims=dims)

        self.mlp = MLP(style_dim, self.get_num_adain_params(self.dec), mlp_dim, 3, norm='none', activ='relu')

        
        self.width = dims[-1]

    def forward(self, style, to_dec: List[torch.Tensor]):

        reconstruct_code = self.decode(style=style, enc_list=to_dec)

        return reconstruct_code

    def decode(self, style, enc_list):
        
        if style != None:
            adain_params = self.mlp(style)
            self.assign_adain_params(adain_params, self.dec)
        images = self.dec(enc_list)
        return images

    def assign_adain_params(self, adain_params, model):
        '''
        Adopt AdaIN layer to fuse the style-aware information and feature maps
        assign the adain_params to the AdaIN layers in model
        '''
        for m in model.modules():
            if m.__class__.__name__ == "AdaptiveInstanceNorm3d":
                mean = adain_params[:, :m.num_features]
                std = adain_params[:, m.num_features:2*m.num_features]
                m.bias = mean.contiguous().view(-1)
                m.weight = std.contiguous().view(-1)
                if adain_params.size(1) > 2*m.num_features:
                    adain_params = adain_params[:, 2*m.num_features:]
    
    def get_num_adain_params(self, model):
        
        num_adain_params = 0
        for m in model.modules():
            if m.__class__.__name__ == "AdaptiveInstanceNorm3d":
                num_adain_params += 2*m.num_features
        return num_adain_params


class UNet(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.content_encoder = build_encoder(cnn_type='content', input_size=(128,128,128), in_channel = in_channels)
        self.decoder = ReconstructDecoder()
        self.outproj = Convolution(
            3,
            16,
            out_channels,
            strides=1,
            kernel_size=1,
            bias=True,
            conv_only=True,
            is_transposed=False,
            adn_ordering="NDA",
        )

    def forward(self, x: torch.Tensor, style, series=None) -> torch.Tensor:
        image_features_pyramid = self.content_encoder(x)
        image_features_pyramid.reverse()
        output = self.decoder(style, image_features_pyramid, series)
        out = self.outproj(output)
        return out
    
class UNet_Base(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.content_encoder = build_encoder(cnn_type='content', input_size=(128,128,128), in_channel = in_channels)
        self.decoder = UNetDecoder_Base()
        self.outproj = Convolution(
            3,
            16,
            out_channels,
            strides=1,
            kernel_size=1,
            bias=True,
            conv_only=True,
            is_transposed=False,
            adn_ordering="NDA",
        )

    def forward(self, x: torch.Tensor, t1ce_sty_poto) -> torch.Tensor:
        image_features_pyramid = self.content_encoder(x)
        image_features_pyramid.reverse()
        output = self.decoder(image_features_pyramid)
        out = self.outproj(output)
        return out
    

@torch.no_grad()
def convnet_test():
    cnn = UNetEncoder().cuda()
    print('get_downsample_ratio:', cnn.get_downsample_ratio())
    print('get_feature_map_channels:', cnn.get_feature_map_channels())
    
    downsample_ratio = cnn.get_downsample_ratio()
    feature_map_channels = cnn.get_feature_map_channels()
    
    # check the forward function
    B, C, H, W, D = 4, 1, 96, 96, 96
    inp = torch.rand(B, C, H, W, D).cuda()
    feats = cnn(inp, hierarchical=True)
    assert isinstance(feats, list)
    assert len(feats) == len(feature_map_channels)
    print([tuple(t.shape) for t in feats])
    
    # check the downsample ratio
    feats = cnn(inp, hierarchical=True)
    assert feats[-1].shape[-2] == H // downsample_ratio
    assert feats[-1].shape[-1] == W // downsample_ratio
    
    # check the channel number
    for feat, ch in zip(feats, feature_map_channels):
        assert feat.ndim == 5
        assert feat.shape[1] == ch
