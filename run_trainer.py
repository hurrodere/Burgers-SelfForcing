#inital hypothesis: SF has a lower relative L2 error than TF at later roll out steps. Tf is slightly better at step 1. 

#line to run 


# python run_trainer.py tf 0



import sys
import time
import torch
from dataset import normalization
from trainer import trainer
from dataset import WindowedDataset
from dataset import dataset




cfg = {"training": 
       {"epochs": 10,
        "batch_size": 8,
        "learning_rate": 1e-3,
        "optimizer": "adam"}}


#mode 

mode = sys.argv[1]
K = 1 if mode == "tf" else 5
seed = int(sys.argv[2])

#load data and split 
d = dataset()
u = d.load_data()
train, val, test = d.split_data(u, 0)
train_n, val_n, test_n, mean, sd = normalization(train = train, val = val, test = test)


#datasets. 
tr_ds = WindowedDataset(train_n, K=K)
v_ds = WindowedDataset(val_n, K=K)

#make the trainers
torch.manual_seed(seed)
t = trainer(tr_ds, v_ds, cfg, K=K, mode=mode,mean= mean, sd = sd)


#run 
start = time.time()           
t.train(cfg["training"]["epochs"], run_name=f"{mode}_e{cfg['training']['epochs']}_seed{seed}")
print("seconds:", time.time() - start)   