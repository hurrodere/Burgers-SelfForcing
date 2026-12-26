import numpy as np
import pandas
import torch
import torch.nn as nn
import torch.nn.functional as F
from borgerModel import model
from trainer import trainer


# test shape of model 
k = 2 #number of past frames 
network = model(in_channels = k)
x = torch.rand(8, k, 512)
out = network(x)
print(out.shape)
assert out.shape == (8, 512)


#test  shape of  trainer
x = torch.rand(8 , k, 512)
y = torch.rand(8, k ,512)
fakedata = torch.utils.data.TensorDataset(x,y)
n_val = 3
val_data = torch.rand(n_val, 101, 512)

cfg = {
    "training": {
        "epochs": 20,
        "batch_size": 3,
        "learning_rate": 1e-3,
        "optimizer": "adam",
    },
}
trainerx= trainer(train_data= fakedata, val_data=val_data, cfg= cfg, K= 1, mode="tf") 
trainerx.train(cfg["training"]["epochs"])
try:
    vtrainerx= trainer(train_data= fakedata, val_data=val_data, cfg= cfg, K= 1, mode="xx") 
except ValueError:
    print("deez")



#test roll outs. 
x = torch.rand(8, k, 512) #data with 2 prior steps 
frames = trainerx.rollout(x, 5)  #generate 5 roll outs.
print(frames.shape)  #shape should be 5 roll outs. 
#Should give an output of 8 5 512


#test one-step 
trainerx.network.eval() 
#disable dropout: gave diff outputs in training mode called above
with torch.no_grad(): 
    a = trainerx.rollout(x, 1) #one roll out on random data 
    b = trainerx.network(x)     #one prediction on same random data.
    print(a.shape)
    print(b.shape)
    print(torch.allclose(a[:,0],b))     #take out time dimension and make sure they are the same.
    print((a[:, 0] - b).abs().max())    #Max difference = 0 

#window test: testing if window slides in correct order 


a = torch.ones(8,  512) 
b = torch.ones(8,  512) *2
start = torch.stack([a, b], dim = 1)    #replaced data with 1s and 2s 
def fake_network(window): #fake network returns 2* newer - older 
    older = window[:, 0]
    newer = window[:, 1]
    return 2*newer - older

trainerx.network = fake_network
frames = trainerx.rollout(start, 3)     #rolls out 3 frames    
print(frames[0,:,0]) #prints [3,4,5] which are each timestep after 1 and 2: confirms the window slides correctly 


#compute loss test. 
K =2 
N= 4
x = torch.rand(N, 2, 512)
y = torch.rand(N, K, 512)
print(x.shape, y.shape)
loss = trainerx.compute_loss(x, y)
print(loss)

trainer_sf = trainer(train_data= fakedata, val_data = val_data, cfg = cfg, K=2, mode="sf")
#Scalar loss check 
loss = trainer_sf.compute_loss(x, y)
print(loss.shape)   # torch.Size([]) means a single number

#gradient check 

loss.backward()
for name, p in trainer_sf.network.named_parameters():
    print(name, p.grad is not None)

