import sys
import time
import torch
import os
import numpy as np
from dataset import normalization
from trainer import trainer
from dataset import WindowedDataset
from dataset import dataset

os.makedirs("results", exist_ok=True)


cfg = {"training": 
       {"epochs": 10,
        "batch_size": 8,
        "learning_rate": 1e-3,
        "optimizer": "adam"}}


#mode 



#load data and split 
d = dataset()
u = d.load_data()
train, val, test = d.split_data(u, 0)
train_n, val_n, test_n, mean, sd = normalization(train = train, val = val, test = test)


#make the trainers

for mode in ["tf" , "sf"]:
    if mode =="tf" : 
        K = 1
    else: 
        K = 5

    tr_ds = WindowedDataset(train_n, K=K)
    te_ds = WindowedDataset(test_n, K=K)
    
#loop for each mode and seed and errors.
    for seed in range(8):
        print(mode, " Seed: ", seed)
        t = trainer(tr_ds, te_ds, cfg, K=K, mode=mode,mean= mean, sd = sd)

        ckpt = torch.load(f"checkpoints/{mode}_e10_seed{seed}_best.pt")
        t.network.load_state_dict(ckpt["network"])
        print(ckpt["mean"],ckpt["sd"])
        errors = t.evaluate(ckpt["mean"],ckpt["sd"])
        errors = errors.cpu().numpy()
        np.save(f"results/{mode}_seed{seed}.npy", errors)
        print(errors.shape)
        print(errors[0], errors[9], errors[49], errors[98])