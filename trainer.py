import numpy as np
import pandas
import torch
import torch.nn as nn
import torch.nn.functional as F
from borgerModel import model

class trainer: 
    def __init__(self,train_data, val_data, cfg, K, mode):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.network = model(in_channels = 2)
        self.network = self.network.to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr= cfg["training"]["learning_rate"]    )
        self.cfg = cfg #config
        self.K  = K #roll out length
        self.val_data = val_data 
        self.criterion = nn.MSELoss()
        #loss function
        self.global_step = 0
        #keeping track of steps
        self.mode = mode
        if not(self.mode == "tf" or self.mode == "sf"): #check if mode is either teacher forced or self forced.
            raise ValueError(f"Unknown Mode: {self.mode}")
        self.data_loader = torch.utils.data.DataLoader(dataset= train_data,batch_size = cfg["training"]["batch_size"], shuffle = True )
        #gets random batches of training 
    def train(self, num_epochs, ):          
       
        for epoch in range(num_epochs): #for each epoch
            self.network.train() #get model ready
            for x, y in self.data_loader: #for every data input and label in the random batch 
                x, y = x.to(self.device), y.to(self.device)  #send them to the device
                self.optimizer.zero_grad()
                outputs = self.network(x)
                loss = self.criterion(outputs, y)
                loss.backward()
                self.optimizer.step()
                self.global_step += 1 
            print(loss.item())
                #train  
    #def rollout(self, u_start, n_steps): 

