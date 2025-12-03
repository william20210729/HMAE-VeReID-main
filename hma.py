""" Swin Transformer
A PyTorch impl of : `Swin Transformer: Hierarchical Vision Transformer using Shifted Windows`
    - https://arxiv.org/pdf/2103.14030

Code/weights from https://github.com/microsoft/Swin-Transformer

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
import numpy as np
from typing import Optional
import math

from torch.nn.functional import scaled_dot_product_attention
from rotary_embedding_torch import RotaryEmbedding


def drop_path_f(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).

    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.

    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path_f(x, self.drop_prob, self.training)


def window_partition(x, window_size: int):
    """
    将feature map按照window_size划分成一个个没有重叠的window
    Args:
        x: (B, H, W, C)
        window_size (int): window size(M)

    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    # permute: [B, H//Mh, Mh, W//Mw, Mw, C] -> [B, H//Mh, W//Mh, Mw, Mw, C]
    # view: [B, H//Mh, W//Mw, Mh, Mw, C] -> [B*num_windows, Mh, Mw, C]
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size: int, H: int, W: int):
    """
    将一个个window还原成一个feature map
    Args:
        :windows: (num_windows*B, window_size, window_size, C)
        :window_size (int): Window size(M)
        :H (int): Height of image
        :W (int): Width of image

    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    # view: [B*num_windows, Mh, Mw, C] -> [B, H//Mh, W//Mw, Mh, Mw, C]
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    # permute: [B, H//Mh, W//Mw, Mh, Mw, C] -> [B, H//Mh, Mh, W//Mw, Mw, C]
    # view: [B, H//Mh, Mh, W//Mw, Mw, C] -> [B, H, W, C]
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class PatchEmbed(nn.Module):
    """
    2D Image to Patch Embedding
    """
    def __init__(self, img_size=(256,128), patch_size=4, in_c=3, embed_dim=96, norm_layer=None, pos_embed=None,dropout=0.1):
        super().__init__()
        patch_size = (patch_size, patch_size)
        self.patch_size = patch_size
        self.in_chans = in_c
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=patch_size, stride=patch_size)

        self.pos_embed = pos_embed
        self.num_patches = math.ceil(img_size[0]/patch_size[0]) *math.ceil(img_size[1]/patch_size[1])

        self.embed_dropout = nn.Dropout(dropout)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        _, _, H, W = x.shape

        # padding
        # 如果输入图片的H，W不是patch_size的整数倍，需要进行padding
        pad_input = (H % self.patch_size[0] != 0) or (W % self.patch_size[1] != 0)
        if pad_input:
            # to pad the last 3 dimensions,
            # (W_left, W_right, H_top,H_bottom, C_front, C_back)
            x = F.pad(x, (0, self.patch_size[1] - W % self.patch_size[1],
                          0, self.patch_size[0] - H % self.patch_size[0],
                          0, 0))

        # 下采样patch_size倍
        x = self.proj(x)
        _, _, H, W = x.shape
        # flatten: [B, C, H, W] -> [B, C, HW]
        # transpose: [B, C, HW] -> [B, HW, C]
        x = x.flatten(2).transpose(1, 2)

        return x, H, W


class Mlp(nn.Module):
    """ MLP as used in Vision Transformer, MLP-Mixer and related networks
    """
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class WindowAttention(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.

    Args:
        :dim (int): Number of input channels.
        :window_size (tuple[int]): The height and width of the window.
        :num_heads (int): Number of attention heads.
        :qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        :attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        :proj_drop (float, optional): Dropout ratio of output. Default: 0.0
        :position_encoding_type (str): Type of position encoding. Can be 'relative', 'absolute', or 'global'. Default: 'relative'
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0., position_encoding_type='relative'):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.position_encoding_type = position_encoding_type

        # 相对位置编码，每次注意力都要对q,k做
        if position_encoding_type == 'relative':
            self.rotary = RotaryEmbedding(dim // num_heads, use_xpos=True)
        
        elif position_encoding_type == 'global':
            self.glob_linear = nn.Sequential(
                nn.Linear(dim*2, dim),
                nn.Dropout(proj_drop)
            )

        self.qk = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.proj_v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.pe = None

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        if mask is not None:  # shape (nW, N, N) to shape (B_, nW, H, N, N)
            nW = mask.shape[0]
            mask = mask.view(1, nW, N, N).expand(B_//nW, -1, -1, -1)  # [B, nW, N, N]
            mask = mask.unsqueeze(2).expand(-1, -1, self.num_heads, -1, -1)  # [B, nW, nH, N, N]
            mask = mask.flatten(0, 1)  # [B_=B*nW, nH, N, N]

        # [B_, num_heads, N, C//num_heads]
        if self.position_encoding_type == 'relative':
            qk = self.qk(x).reshape(B_, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k = qk[0], qk[1]  # make torchscript happy (cannot use tensor as tuple)
            q, k=self.rotary.rotate_queries_and_keys(q, k, seq_dim=-2)  # [B_, nH, N, C//nH]

        elif self.position_encoding_type == 'local':
            qk = self.qk(x+self.pe).reshape(B_, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k = qk[0], qk[1]

        elif self.position_encoding_type == 'global':
            pos_embed = self.pe.expand(B_, -1, -1)
            c = self.glob_linear(torch.concat([x, pos_embed], dim=-1))
            qk = self.qk(c).reshape(B_, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k = qk[0], qk[1]
        else:
            raise ValueError(f"Unknown position_encoding_type: {self.position_encoding_type}")
        
        v = self.proj_v(x).reshape(B_, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)  
        x = scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale,
                                         dropout_p=self.attn_drop if self.training else 0.)
        x = x.transpose(1, 2).reshape(B_, N, C)  # [B_, nH, N, C//nH] -> [B_, N, C]

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class TransformerBlock(nn.Module):
    r""" Swin Transformer Block.

    Args:
        :dim (int): Number of input channels.
        :num_heads (int): Number of attention heads.
        :window_size (int): Window size.
        :shift_size (int): Shift size for SW-MSA.
        :mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        :qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        :drop (float, optional): Dropout rate. Default: 0.0
        :attn_drop (float, optional): Attention dropout rate. Default: 0.0
        :drop_path (float, optional): Stochastic depth rate. Default: 0.0
        :act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        :norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
        :position_encoding_type (str): Type of position encoding. Default: 'relative'
    """

    def __init__(self, dim, num_heads, window_size=8, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, position_encoding_type='relative', 
                 pe = None):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        # self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=(window_size,window_size), num_heads=num_heads, qkv_bias=qkv_bias,
            attn_drop=attn_drop, proj_drop=drop, position_encoding_type=position_encoding_type)
        self.attn.pe = pe

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.mlp_norm = norm_layer(dim)

    def forward(self, x, attn_mask):
        H, W = self.H, self.W
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        # x = self.norm1(x)
        x = x.view(B, H, W, C)

        # pad feature maps to multiples of window size
        # 把feature map给pad到window size的整数倍
        pad_l = pad_t = 0
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
        _, Hp, Wp, _ = x.shape

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x
            attn_mask = None

        # partition windows
        x_windows = window_partition(shifted_x, self.window_size)  # [nW*B, Mh, Mw, C]
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # [nW*B, Mh*Mw, C]

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=attn_mask)  # [nW*B, Mh*Mw, C]
        
        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)  # [nW*B, Mh, Mw, C]
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)  # [B, H', W', C]

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            # 把前面pad的数据移除掉
            x = x[:, :H, :W, :].contiguous()

        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.mlp(self.norm2(x))
        x = self.mlp_norm(x)

        return x


class BasicLayer(nn.Module):
    """
    A basic Swin Transformer layer for one stage.

    Args:
        :dim (int): Number of input channels.
        :depth (int): Number of blocks.
        :num_heads (int): Number of attention heads.
        :window_size (int): Local window size.
        :mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        :qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        :drop (float, optional): Dropout rate. Default: 0.0
        :attn_drop (float, optional): Attention dropout rate. Default: 0.0
        :drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        :norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        :downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        :use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """

    def __init__(self, dim, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False, position_encoding_type='relative'):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.window_size = window_size
        self.use_checkpoint = use_checkpoint
        self.shift_size = window_size // 2

        num_patches = window_size*window_size
        
        self.position_encoding_type = position_encoding_type
        if self.position_encoding_type == 'local':
            self.pe = nn.Parameter(torch.zeros(1, num_patches, dim))
            self._init_sine_position_encoding(num_patches)
        
        elif self.position_encoding_type == 'global':
            self.pe = nn.Parameter(torch.zeros(1, num_patches, dim))
            self._init_global_position_encoding(num_patches, window_size, window_size)

        else:
            self.pe = None

        # build blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else self.shift_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                position_encoding_type=position_encoding_type,
                pe=self.pe)
            for i in range(depth)])

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def _init_sine_position_encoding(self, seq_len):
        """ 初始化二维正弦绝对位置编码 """
        device = 'cpu' if getattr(self, 'pe', None) is None else self.pe.device
        pe = torch.zeros(seq_len, self.dim, device=device)
        position = torch.arange(0, seq_len).unsqueeze(1)  # [N, 1]
        div_term = torch.exp(torch.arange(0, self.dim, 2).float() * (-math.log(10000.0) / self.dim))
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维度
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维度
        # nn.init.trunc_normal_(pe, std=0.02)
        pe.unsqueeze_(0)
        self.pe.data = pe

    def _init_global_position_encoding(self, seq_len, H, W):
        """ 初始化全局位置编码 """
        device = 'cpu' if getattr(self, 'pe', None) is None else self.pe.device
        pe = torch.zeros(seq_len, self.dim, device=device)
        position = torch.arange(0, seq_len).unsqueeze(1).float()/W  # [N, 1]
        div_term = torch.exp((torch.arange(0, self.dim, 2).float()/H) * (-math.log(10000.0) / self.dim))
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维度
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维度
        # nn.init.trunc_normal_(pe, std=0.02)
        pe.unsqueeze_(0)
        self.pe.data = pe

    def create_mask(self, x, H, W):
        # calculate attention mask for SW-MSA
        # 保证Hp和Wp是window_size的整数倍
        Hp = int(np.ceil(H / self.window_size)) * self.window_size
        Wp = int(np.ceil(W / self.window_size)) * self.window_size
        # 拥有和feature map一样的通道排列顺序，方便后续window_partition
        img_mask = torch.zeros((1, Hp, Wp, 1), device=x.device)  # [1, Hp, Wp, 1]
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)  # [nW, Mh, Mw, 1]
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)  # [nW, Mh*Mw]
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)  # [nW, 1, Mh*Mw] - [nW, Mh*Mw, 1]
        # [nW, Mh*Mw, Mh*Mw]
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask

    def forward(self, x, H, W):
        attn_mask = self.create_mask(x, H, W)  # [nW, Mh*Mw, Mh*Mw]
        for blk in self.blocks:
            blk.H, blk.W = H, W
            if not torch.jit.is_scripting() and self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, attn_mask)
            else:
                x = blk(x, attn_mask)
        if self.downsample is not None:
            x = self.downsample(x, H, W)
            H, W = (H + 1) // 2, (W + 1) // 2

        return x, H, W
    

class FeatureFusionLayer(nn.Module):
    def __init__(self, embed_dim, attn_drop_rate, drop_rate, num_heads, mlp_ratio, 
                 norm_layer, path_dropout, attn_pooling_cls=False, num_patches=None):
        super().__init__()
        self.embed_dim=embed_dim
        self.dim = embed_dim
        self.attn_pooling_cls = attn_pooling_cls

        def attn_layer():
            return nn.MultiheadAttention(
                embed_dim=self.dim,
                num_heads=num_heads,
                dropout=attn_drop_rate,
                batch_first=True
            )
        def mlp_layer():
            return Mlp(
                in_features=self.dim,
                hidden_features=int(self.dim*mlp_ratio),
                act_layer=nn.GELU,
                drop=drop_rate
            )
        def fused_proj():
            return nn.Sequential(
                nn.Linear(self.dim*2, self.dim),
                nn.Dropout(drop_rate)
            )

        self.bottom2mid = nn.Conv2d(self.dim*4, self.dim, kernel_size=1)
        self.bottom_up_proj = fused_proj()
        self.top_down_proj = fused_proj()

        self.attn_out_dropout = nn.Dropout(drop_rate)
        self.fused_attn_bottom_up = attn_layer()
        self.fused_attn_bottom_up_norm = norm_layer(self.dim)
        self.fused_attn_up_down = attn_layer()
        self.fused_attn_up_down_norm = norm_layer(self.dim)

        self.fused_gate = nn.Sequential(
            nn.Linear(self.dim*2, self.dim),
            nn.Sigmoid()
        )
        self.fused_feature_mlp = mlp_layer()
        self.fused_feature_mlp_norm = norm_layer(self.dim)

        if self.attn_pooling_cls:
            self.fused_cls = nn.Embedding(1, self.dim)
        self.fused_attn = attn_layer()
        self.fused_norm = norm_layer(self.dim)
        self.fusion_mlp = mlp_layer()
        self.cls_norm = norm_layer(self.dim)

        if not self.attn_pooling_cls:
            self.avgpool = nn.AdaptiveAvgPool1d(1)

        assert isinstance(num_patches, int), f"unexpected window size {num_patches}"

        self.pe = nn.Parameter(torch.zeros(1, num_patches, self.dim))
        self._init_sine_position_encoding(num_patches)

    def _init_sine_position_encoding(self, seq_len):
        """ 初始化二维正弦绝对位置编码 """
        device = 'cpu' if getattr(self, 'pe', None) is None else self.pe.device
        pe = torch.zeros(seq_len, self.dim, device=device)
        position = torch.arange(0, seq_len).unsqueeze(1)  # [N, 1]
        div_term = torch.exp(torch.arange(0, self.dim, 2).float() * (-math.log(10000.0) / self.dim))
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维度
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维度
        # nn.init.trunc_normal_(pe, std=0.02)
        pe.unsqueeze_(0)
        self.pe.data = pe

    def process_features(self, stage_features: list[torch.Tensor], stage_shapes):
        """
        Args:
            :stage_features: List of features [底层, 中层, 高层], shape: [B, L, C]
        Returns:
            :f_bottom_up: 自底向上融合特征
            :f_top_down: 自顶向下融合特征
        """
        B = stage_features[1].shape[0]  # Batch size

        f_bottom_up=None
        if stage_features[0] is not None:
            bottom_up= stage_features[0].permute(0, 2, 1).reshape(B, -1, *stage_shapes[1])  # [B, 4*C, H_mid, W_mid]
            bottom_up = self.bottom2mid(bottom_up)   # [B, C, H_mid, W_mid]
            bottom_up = bottom_up.flatten(-2).permute(0, 2, 1)  # [B, L_mid, C]
            f_bottom_up = torch.cat([bottom_up, stage_features[1]], dim=-1)  # [B, L_mid, C*2]
            f_bottom_up = self.bottom_up_proj(f_bottom_up)  # [B, L_mid, C]

        f_top_down=None
        if stage_features[2] is not None:
            top_down = stage_features[2].permute(0, 2, 1).unflatten(-1, stage_shapes[2]) # [B, C, H_high, W_high]
            top_down = F.interpolate(top_down, stage_shapes[1], mode='bilinear') # [B, C, H_mid, W_mid]
            top_down = top_down.flatten(-2).permute(0, 2, 1)
            f_top_down = torch.cat([stage_features[1], top_down], dim=-1)  # [B, L_mid, C*2]
            f_top_down = self.top_down_proj(f_top_down)

        return f_bottom_up, f_top_down

    def forward(self, stage_features: list[torch.Tensor], stage_shapes) -> torch.Tensor:
        r"""
        Args:
            :stage_features (list[torch.Tensor]): List of features from different stages.
        """
        # 特征采样对齐
        f_bottom_up, f_top_down = self.process_features(stage_features, stage_shapes)

        # 注意力选择池化，添加注意力Query Embedding
        if self.attn_pooling_cls:
            B=stage_features[1].shape[0]
            cls_embeds = self.fused_cls(torch.zeros(B, device=stage_features[1].device,
                                                    dtype=torch.long)).unsqueeze(1)
            if f_bottom_up is not None:
                f_bottom_up = torch.concat([cls_embeds, f_bottom_up], dim=1)
            if f_top_down is not None:
                f_top_down = torch.concat([cls_embeds, f_top_down], dim=1)

        # 分离注意力特征融合
        if f_bottom_up is not None:
            qk = f_bottom_up.clone()
            qk[:,-self.pe.shape[1]:,:] += self.pe  # 添加位置信息
            f_bottom_up_attn = self.fused_attn_bottom_up(qk, qk, f_bottom_up)[0]
            f_bottom_up_attn = self.attn_out_dropout(f_bottom_up_attn)
            f_bottom_up = self.fused_attn_bottom_up_norm(f_bottom_up+f_bottom_up_attn)

        if f_top_down is not None:
            qk = f_top_down.clone()
            qk[:,-self.pe.shape[1]:,:] += self.pe   # 添加位置信息
            f_top_down_attn = self.fused_attn_up_down(qk, qk, f_top_down)[0]
            f_top_down_attn = self.attn_out_dropout(f_top_down_attn)
            f_top_down = self.fused_attn_up_down_norm(f_top_down+f_top_down_attn)

        if f_bottom_up is not None and f_top_down is not None:
            # 轻量门控连接
            gate = self.fused_gate(torch.cat([f_bottom_up, f_top_down], dim=-1))
            alpha, beta = gate, 1-gate
            # alpha, beta = gate.chunk(2, dim=-1)
            f_fused = alpha * f_bottom_up + beta * f_top_down
        elif f_bottom_up is not None:
            f_fused = f_bottom_up
        elif f_top_down is not None:
            f_fused = f_top_down

        # 最终注意力融合选择
        f_fused = self.fused_feature_mlp_norm(self.fused_feature_mlp(f_fused)+f_fused)  # attn后mlp与norm

        qk = f_fused.clone()
        qk[:,-self.pe.shape[1]:,:] += self.pe  # 添加位置信息
        f_fused_attned = self.fused_attn(qk, qk, f_fused)[0]
        f_fused = self.fused_norm(self.attn_out_dropout(f_fused_attned)+f_fused)
        f_cls = self.cls_norm(self.fusion_mlp(f_fused)+f_fused)

        if self.attn_pooling_cls: # 注意力池化，取cls对应结果
            v = f_cls[:,0,:]
        else: # 平均池化，对序列token做Average
            v = self.avgpool(f_cls.transpose(1,2)).squeeze(-1)

        return v # /v.norm(dim=-1, keepdim=True)


class ParallelFusedAttnTransformer(nn.Module):
    r""" Parallel Swin Transformer
        A modified version of Swin Transformer that processes features at different scales in parallel.
        Each scale has its own stage and there is no dependency between scales.

    Args:
        :patch_size (int | tuple(int)): Base patch size. Default: 4
        :in_chans (int): Number of input image channels. Default: 3
        :num_classes (int): Number of classes for classification head. Default: 1000
        :embed_dim (int): Base embedding dimension. Default: 96
        :depths (tuple(int)): Number of blocks in each stage. Default: (2, 2, 2)
        :num_heads (tuple(int)): Number of attention heads in each stage. Default: (3, 6, 12)
        :mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4
        :qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
        :drop_rate (float): Dropout rate. Default: 0
        :attn_drop_rate (float): Attention dropout rate. Default: 0
        :drop_path_rate (float): Stochastic depth rate. Default: 0.1
        :norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm
        :patch_norm (bool): If True, add normalization after patch embedding. Default: True
    """

    def __init__(self, patch_size=4, in_chans=3, num_classes=1000,
                 embed_dim=48, depths=(2, 2, 2), num_heads=(3, 6, 12),
                 mlp_ratio=4., qkv_bias=True, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0.1, norm_layer=nn.LayerNorm, patch_norm=True,
                 attn_pooling_cls: bool=True, remove_glob: bool=False,
                 remove_local: bool=False):
        super().__init__()

        self.num_classes = num_classes
        self.num_stages = len(depths)
        self.patch_norm = patch_norm
        self.mlp_ratio = mlp_ratio
        self.attn_pooling_cls = attn_pooling_cls
        self.remove_glob = remove_glob
        self.remove_local = remove_local
        self.attn_drop_rate = attn_drop_rate

        # 定义不同尺度的patch大小和窗口大小
        self.patch_sizes = (patch_size, patch_size*2, patch_size*4)  # 4x4, 8x8, 16x16
        self.embed_dim = embed_dim
        # Pathsize越小，Chunk越多，窗口大小是(H,W)，每H*W个chunk做一个窗口，4太小了？
        # （256,128) => [ (64,32),  (32,16), (16,8) ]
        self.window_sizes = [8,8,8]  # 对应每个尺度的窗口大小

        # 为每个尺度创建独立的patch embedding
        self.patch_embeds = nn.ModuleList()

        path_pos_encoding = ['local', 'relative', 'glob']
        for i in range(self.num_stages):
            self.patch_embeds.append(
                PatchEmbed(
                    patch_size=self.patch_sizes[i],
                    in_c=in_chans,
                    embed_dim=self.embed_dim,
                    norm_layer=norm_layer if self.patch_norm else None,
                    pos_embed=path_pos_encoding[i],  # 位置编码方式
                    dropout=drop_rate
                )
            )

        # self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # 为每个尺度创建独立的stage
        self.stages = nn.ModuleList()
        dpr_count = 0


        for i in range(self.num_stages):
            # 根据不同的stage设置不同的位置编码方式
            position_encoding_type = 'local' if i == 0 else ('relative' if i == 1 else 'global')


            # 根据不同的stage设置不同的depth
            if i == 0:  # 低层
                stage = BasicLayer(
                    dim=self.embed_dim,
                    depth=depths[i],
                    num_heads=num_heads[i],
                    window_size=self.window_sizes[i],
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[dpr_count:dpr_count+depths[i]],  
                    norm_layer=norm_layer,
                    downsample=None,
                    use_checkpoint=False,
                    position_encoding_type=position_encoding_type
                ) if not remove_local else nn.Sequential()
            else:  # 中层和高层
                stage = BasicLayer(
                    dim=self.embed_dim,
                    depth=depths[i],
                    num_heads=num_heads[i],
                    window_size=self.window_sizes[i],
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[dpr_count:dpr_count+depths[i]], 
                    norm_layer=norm_layer,
                    downsample=None,
                    use_checkpoint=False,
                    position_encoding_type=position_encoding_type
                ) if not (remove_glob and i==2) else nn.Sequential()
            self.stages.append(stage)
            dpr_count += depths[i]  # 更新dpr_count

        # 最终特征融合
        self.feature_fusion = FeatureFusionLayer(
            embed_dim=self.embed_dim,
            attn_drop_rate=attn_drop_rate,
            drop_rate=drop_rate,
            num_heads=num_heads[1],
            mlp_ratio=mlp_ratio,
            norm_layer=norm_layer,
            attn_pooling_cls=self.attn_pooling_cls,
            path_dropout=drop_path_rate,
            num_patches=self.patch_embeds[1].num_patches
        )

        # 分类头
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def forward(self, x):
        stage_features = []
        stage_shapes = []
        # 并行处理每个尺度的特征
        for i in range(self.num_stages):
            # 消融变式处理
            if self.remove_local and i==0:
                stage_features.append(None)
                stage_shapes.append(None)
                continue
            if self.remove_glob and i==2:
                stage_features.append(None)
                stage_shapes.append(None)
                continue
            # 图片特征分块

            feat, H, W = self.patch_embeds[i](x)
            # feat = self.pos_drop(feat)

            # 通过对应的stage处理特征
            feat, H, W = self.stages[i](feat, H, W)

            stage_features.append(feat)
            stage_shapes.append((H, W))

        v_norm = self.feature_fusion(stage_features, stage_shapes)

        return self.head(v_norm)
