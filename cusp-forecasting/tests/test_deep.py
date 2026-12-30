import unittest
import torch
from torch.nn import functional as F
from embc2027.deep.models import CGM_ONLY,NAMES,build,TemporalConv,CausalBlock
from embc2027.deep.train import features
from run_cusp_fusion import Samples,apply_cgm_missingness
import numpy as np
import pandas as pd


class DeepBench(unittest.TestCase):
    def test_univariate_isolation(self):
        x=torch.randn(4,48,13)
        other=torch.randn_like(x)
        other[:,:,11]=x[:,:,11]
        for name in CGM_ONLY:
            model=build(name,13).eval()
            torch.testing.assert_close(model(x),model(other))

    def test_dilated_convolution(self):
        torch.manual_seed(10)
        for d in [1,2,4,8]:
            x=torch.randn(4,3,48,dtype=torch.double,requires_grad=True)
            layer=TemporalConv(3,5,3,dilation=d).double()
            out=layer(x)
            expected=F.conv1d(x,layer.weight,layer.bias,dilation=d)
            torch.testing.assert_close(out,expected)
            for a,b in zip(*[torch.autograd.grad(z.square().sum(),(x,*layer.parameters()))
                             for z in (out,expected)]):
                torch.testing.assert_close(a,b)

    def test_causality(self):
        block=CausalBlock(8,4).eval()
        x=torch.randn(3,8,48)
        y=x.clone()
        y[:,:,32:]=1.e4
        torch.testing.assert_close(block(x)[:,:,:32],block(y)[:,:,:32])

    def test_models(self):
        for name in NAMES:
            net=build(name,13).eval()
            x=torch.randn(3,48,13)
            out=net(x)
            self.assertEqual(out.shape,(3,3))
            self.assertTrue(torch.isfinite(out).all())
            torch.testing.assert_close(out[:1], net(x[:1]),rtol=1.e-4,atol=1.e-5)

    def test_masked_features(self):
        m=pd.DataFrame({'subject_id':['s']*2,'forecast_time':pd.date_range('2025-01-01',periods=2,freq='5min')})
        w=np.full((2,48,10),135,dtype='f')
        sample=Samples(m,w,np.ones((2,12,1)),w[:,-1,0])
        def encode(gap):
            s=apply_cgm_missingness(sample,0,gap,0)
            return features(s,np.zeros(10),np.ones(10),110)
        a=encode(120)
        sample.windows[:,-24:,0]=1.e5
        b=encode(120)
        for i in range(3):
            np.testing.assert_array_equal(a[i],b[i])
        x,y,anchor=encode(240)
        np.testing.assert_array_equal(x[:,:,0],0)
        np.testing.assert_array_equal(x[:,:,10:12],0)
        np.testing.assert_array_equal(anchor,110)
        self.assertTrue(np.isfinite(x).all())
