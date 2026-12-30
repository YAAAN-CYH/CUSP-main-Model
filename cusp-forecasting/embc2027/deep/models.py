"""Compact PyTorch baselines for 48-step, single-target forecasting.

All models predict three residuals from the same feature tensor. DLinear and
PatchTST use a multivariate readout for this many-to-one task. These are
local implementations, not pretrained weights or official package defaults.
"""
import torch
from torch import nn
import torch.nn.functional as F

CGM_ONLY = ('NLinear-CGM','DLinear-CGM','PatchTST-CGM')
NAMES = ('DLinear','MLP','LSTM','GRU','TCN','Transformer','iTransformer','PatchTST')+CGM_ONLY


class DLinear(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.trend = nn.Linear(48*channels,3)
        self.remainder = nn.Linear(48*channels,3)

    def forward(self,x):
        y = x.transpose(1,2)
        base = F.avg_pool1d(F.pad(y,(6,6),mode='replicate'),13,1)
        return self.trend(base.flatten(1)) + self.remainder((y-base).flatten(1))


class Recurrent(nn.Module):
    def __init__(self,channels,cell):
        super().__init__()
        self.cell = cell(channels,64,batch_first=True)
        self.out = nn.Sequential(nn.Dropout(.1),nn.Linear(64,3))

    def forward(self,x):
        y,_ = self.cell(x)
        return self.out(y[:,-1])


class TemporalConv(nn.Conv1d):
    """Same cross-correlation as Conv1d without slow deterministic dilated cuDNN kernels."""
    def forward(self,x):
        k,d = self.kernel_size[0], self.dilation[0]
        size=x.shape[2]-(k-1)*d
        lags = torch.cat([x[:,:,i*d:i*d+size] for i in range(k)],dim=1)
        weight=self.weight.transpose(1,2).flatten(1)
        return F.linear(lags.transpose(1,2),weight,self.bias).transpose(1,2)


class CausalBlock(nn.Module):
    def __init__(self,width,d):
        super().__init__()
        self.layers = nn.Sequential(*[
            layer for _ in range(2) for layer in (
                nn.ConstantPad1d((2*d,0),0), TemporalConv(width,width,3,dilation=d),
                nn.ReLU(), nn.Dropout(.1))])

    def forward(self,x):
        return F.relu(x+self.layers(x))


class TCN(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(channels,32,1),*[CausalBlock(32,d) for d in (1,2,4,8)])
        self.out = nn.Linear(32,3)

    def forward(self,x):
        return self.out(self.net(x.transpose(1,2))[:,:,-1])


class Attention(nn.Module):
    def __init__(self,channels,kind):
        super().__init__()
        self.kind = kind
        width = 16 if kind=='PatchTST' else 32
        dims = {'Transformer':channels,'iTransformer':48,'PatchTST':12}
        self.proj = nn.Linear(dims[kind],width)
        if kind!='iTransformer':
            self.pos = nn.Parameter(torch.randn(1,7 if kind=='PatchTST' else 48,width)*.02)
        self.encoder = nn.Sequential(*[
            nn.TransformerEncoderLayer(width, 4, dim_feedforward=2*width,
                                       dropout=.1, activation='gelu', batch_first=True,
                                       norm_first=True) for _ in range(1 if kind=='PatchTST' else 2)],
            nn.LayerNorm(width))
        if kind=='PatchTST':
            self.pool = nn.Linear(7*width,8)
            self.out = nn.Linear(8*channels,3)
        else:
            self.out = nn.Linear(width,3)

    def forward(self,x):
        if self.kind=='iTransformer':
            tokens = self.proj(x.transpose(1,2))
            return self.out(self.encoder(tokens)[:,0])
        if self.kind=='PatchTST':
            patches = x.transpose(1,2).unfold(-1,12,6).flatten(0,1)
            tokens = self.proj(patches)+self.pos
            encoded = self.encoder(tokens).flatten(1)
            return self.out(self.pool(encoded).reshape(x.size(0),-1))
        return self.out(self.encoder(self.proj(x)+self.pos)[:,-1])


class GlucoseOnly(nn.Module):
    """Residual inputs use the last observed value as center and missing-value fill."""
    def __init__(self,name):
        super().__init__()
        if name=='NLinear-CGM':
            self.base = nn.Sequential(nn.Flatten(),nn.Linear(48,3))
        elif name=='DLinear-CGM':
            self.base = DLinear(1)
        else:
            self.base = Attention(1,'PatchTST')

    def forward(self,x):
        return self.base(x[:,:,11:12].contiguous())


def build(name,channels):
    if name in CGM_ONLY:
        return GlucoseOnly(name)
    if name=='DLinear':
        return DLinear(channels)
    if name=='MLP':
        return nn.Sequential(nn.Flatten(),nn.Linear(48*channels,128),nn.GELU(),nn.Dropout(.15),
                             nn.Linear(128,64),nn.GELU(),nn.Linear(64,3))
    if name in ('LSTM','GRU'):
        return Recurrent(channels,getattr(nn,name))
    if name=='TCN':
        return TCN(channels)
    if name in ('Transformer','iTransformer','PatchTST'):
        return Attention(channels,name)
    raise ValueError(name)
