import os 
import numpy as np
import torch
import torch.nn as nn
from borgerModel import model
import wandb

class trainer: 
    def __init__(self,train_data, val_data, cfg, K, mode, mean, sd):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        n_x = train_data[0][0].shape[-1]
        self.network = model(in_channels = 2, n_x = n_x)
        self.network = self.network.to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr= cfg["training"]["learning_rate"])
        self.cfg = cfg #config
        self.K  = K #roll out length
        self.val_data = val_data 
        self.mean = mean
        self.sd = sd
        self.criterion = nn.MSELoss()
        #loss function
        self.global_step = 0
        #keeping track of steps
        self.mode = mode
        if not(self.mode == "tf" or self.mode == "sf"): #check if mode is either teacher forced or self forced.
            raise ValueError(f"Unknown Mode: {self.mode}")
        self.data_loader = torch.utils.data.DataLoader(dataset= train_data,batch_size = cfg["training"]["batch_size"], shuffle = True )
        #gets random batches of training 
    def train(self, num_epochs, run_name):    
        os.makedirs("checkpoints", exist_ok=True)
        best = float("inf")
        wandb.init(project="Burgers-SelfForcing", name=run_name, config=self.cfg)
        for epoch in range(num_epochs): #for each epoch
            #initiate wandb


            total= 0 
            self.network.train() #get model ready

            #train 

            for x, y in self.data_loader: #for every data input and label in the random batch 
                x, y = x.to(self.device), y.to(self.device)  #send them to the device
                self.optimizer.zero_grad()
                loss = self.compute_loss(x, y)
                loss.backward()
                self.optimizer.step()
                self.global_step += 1 
                total = total + loss.item() 
            # print(total / len(self.data_loader))

            #evaluate
            errors = self.evaluate(self.mean, self.sd)
            # print(errors) 
            #weights and biases log
            wandb.log({
                "train_loss": total / len(self.data_loader),
                "val_err_step1": errors[0].item(),
                "val_err_step10": errors[9].item(),
                "val_err_step50": errors[49].item(),
                "val_err_step99": errors[98].item(),
                "val_err_mean": errors.mean().item(),
            }, step=self.global_step)

            #save pathway for checkpoints 
            checkpoint = {
                "network": self.network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epoch": epoch,
                "global_step": self.global_step,
                "mean": float(self.mean),
                "sd": float(self.sd),
                "cfg": self.cfg,
            }
            torch.save(checkpoint, f"checkpoints/{run_name}_last.pt")

            #update with each current error 
            current = errors.mean().item()
            if current < best: 
                best = current 
                torch.save(checkpoint, f"checkpoints/{run_name}_best.pt")

        wandb.finish()

    def rollout(self, u_start, n_steps): 
        window = u_start
        predictions =[] #predictions that are then stacked and returned to be fed.
        for i in range(n_steps):
            frame = self.network(window) #roll out
            predictions.append(frame) 
            window = torch.stack([window[:,1], frame], dim=1) 
            #add the previous frame and the current frame as the window that is used to generate roll outs.
        final = torch.stack(predictions, dim = 1)    
        return final
    
    def compute_loss(self, inputs, targets): 
        if self.mode == "tf":
            targets = targets[:,0]
            outputs = self.network(inputs)
            loss = self.criterion(outputs, targets)
        elif self.mode == "sf":
            outputs = self.rollout(inputs, targets.shape[1])
            loss = self.criterion(outputs, targets)
        return loss

    def evaluate(self, mean, sd): 
        self.network.eval() 
        #set start frames and end frames 
        start = self.val_data.u[:, :2]
        truth = self.val_data.u[:, 2: 101]
        start = start.to(self.device)
        truth = truth.to(self.device)

        #evaluate 
        with torch.no_grad():
            predictions = self.rollout(start,99)
        predictions  = predictions * sd + mean
        truth = truth * sd + mean

        #compute error and average over 1 step
        error = torch.linalg.norm(predictions - truth, dim=-1)/torch.linalg.norm(truth, dim=-1)
        avg = error.mean(dim = 0)

        self.network.train()
        return avg 


