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
y = torch.rand(8,512)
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