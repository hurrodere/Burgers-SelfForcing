import torch
import time
from dataset import normalization
from trainer import trainer
from dataset import WindowedDataset
from dataset import dataset
from torch.utils.data import DataLoader



cfg = {"training": 
       {"epochs": 20,
        "batch_size": 8,
        "learning_rate": 1e-3,
        "optimizer": "adam"}}

#load data and split 
d = dataset()
u = d.load_data()
train, val, test = d.split_data(u, 0)
train_n, val_n, test_n, mean, sd = normalization(train = train, val = val, test = test)


#teacher forcing datasets. 
tr_tf = WindowedDataset(train_n, K=1)
val_tf = WindowedDataset(val_n, K=1)
loader_tf = DataLoader(tr_tf, batch_size=8)

#make the trainers (tf)
torch.manual_seed(0)
trainer_tf = trainer(tr_tf, val_tf, cfg, K=1, mode="tf",mean= mean, sd = sd)

#send data to device
x_tf, y_tf = next(iter(loader_tf))
x_tf, y_tf = x_tf.to(trainer_tf.device), y_tf.to(trainer_tf.device)

#Self forcing to datasets.
tr_sf = WindowedDataset(train_n, K=5)
val_sf = WindowedDataset(val_n, K=5)
loader_sf = DataLoader(tr_sf, batch_size=8)

#make trainer (SF). 
torch.manual_seed(0)
trainer_sf = trainer(tr_sf, val_sf, cfg, K=5, mode="sf", mean= mean, sd = sd)

#send data to device
x_sf, y_sf = next(iter(loader_sf))
x_sf, y_sf = x_sf.to(trainer_sf.device), y_sf.to(trainer_sf.device)

#shape check 
# print(tr_tf[0][0].shape)
# with torch.no_grad():
#     print(trainer_tf.network(x_tf).shape)


#overfitting loop (tf)

trainer_tf.network.train()
for i in range(300):
    trainer_tf.optimizer.zero_grad()
    loss = trainer_tf.compute_loss(x_tf, y_tf)
    loss.backward()
    trainer_tf.optimizer.step()
    # if i % 25 == 0: 
        # print("tf(", i,  "): ",loss.item())

# #overfitting loop (sf)
# trainer_sf.network.train()
# for i in range(300):
#     trainer_sf.optimizer.zero_grad()
#     loss = trainer_sf.compute_loss(x_sf, y_sf)
#     loss.backward()
#     trainer_sf.optimizer.step()
#     if i % 25 == 0: 
#         print("sf(", i,  "): ",loss.item())

# #prints and fits to 8 examples: very low loss. 


# print(trainer_tf.evaluate(mean, sd).shape)

#one epoch 
t0 = time.time()
trainer_tf.train(1)
print("seconds:", time.time() - t0)
