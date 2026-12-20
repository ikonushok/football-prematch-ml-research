"""CPU recurrent count model for already availability-gated match sequences."""
import numpy as np
import torch
from torch import nn


class SequenceCounts(nn.Module):
    def __init__(self,n_features,hidden=24):
        super().__init__()
        self.history=nn.GRU(9,hidden,batch_first=True)
        self.head=nn.Sequential(nn.Linear(n_features+2*hidden,64),nn.ReLU(),nn.Linear(64,4))
    def forward(self,features,history,*,use_sequence=True):
        if use_sequence:
            h=self.history(history[:,0])[1][0];a=self.history(history[:,1])[1][0]
        else:
            h=features.new_zeros((len(features),self.history.hidden_size));a=h
        logmean=self.head(torch.cat([features,h,a],dim=1)).clamp(-4,4)
        return logmean


def fit_sequence(features,history,targets,*,use_sequence,seed=42,epochs=5,batch_size=1024):
    torch.manual_seed(seed);generator=torch.Generator().manual_seed(seed)
    x=torch.as_tensor(np.asarray(features,dtype=np.float32));seq=torch.as_tensor(np.asarray(history,dtype=np.float32));y=torch.as_tensor(np.asarray(targets,dtype=np.float32))
    if len(x)!=len(seq) or len(x)!=len(y) or y.shape[1]!=4:raise ValueError('Unaligned sequence input')
    model=SequenceCounts(x.shape[1]);optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-5)
    scale=torch.tensor([1.5,1.2,5.,4.5]);losses=[]
    for _ in range(epochs):
        order=torch.randperm(len(x),generator=generator);total=0.;count=0
        model.train()
        for start in range(0,len(order),batch_size):
            ii=order[start:start+batch_size];target=y[ii];mask=torch.isfinite(target);target=torch.nan_to_num(target,nan=0.)
            logmean=model(x[ii],seq[ii],use_sequence=use_sequence)
            loss=(((logmean.exp()-target*logmean)/scale)*mask).sum()/mask.sum().clamp(min=1)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            total+=float(loss.detach())*len(ii);count+=len(ii)
        losses.append(total/count)
    model.eval();return model,losses


def predict_sequence(model,features,history,*,use_sequence,batch_size=4096):
    x=torch.as_tensor(np.asarray(features,dtype=np.float32));seq=torch.as_tensor(np.asarray(history,dtype=np.float32));out=[]
    with torch.no_grad():
        for start in range(0,len(x),batch_size):
            out.append(model(x[start:start+batch_size],seq[start:start+batch_size],use_sequence=use_sequence).exp().numpy())
    result=np.concatenate(out)
    if not np.isfinite(result).all() or (result<0).any():raise ValueError('Invalid prediction')
    return result


def reverse_histories(history):
    result=history.copy()
    for row in range(len(result)):
        for side in (0,1):
            mask=np.any(result[row,side,:,4:8]>0,axis=1);length=int(mask.sum())
            if length:
                if not mask[-length:].all() or mask[:-length].any():raise ValueError('Unexpected padding')
                result[row,side,-length:]=result[row,side,-length:][::-1].copy()
    return result
