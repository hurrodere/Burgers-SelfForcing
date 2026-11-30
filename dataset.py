import numpy as np
import torch
class dataset: 
    def __init__(self):
        super().__init__()    
    def load_data(self):
        self.data = np.load("data/burgers_nu0.01.npz")
        #load the data 
        self.u = self.data["u"]

        #check shape
        # print(self.u.shape)
        return self.u
    
    def split_data(self, u, seed):
        n_traj = u.shape[0] 
        #indexing 

        rng = np.random.default_rng(seed) 
        perm = rng.permutation(n_traj)
        firstPoint = int(n_traj*.8)
        #first 80% index

        secondPoint= int(n_traj*.9)
        #90% index

        train = u[perm[:firstPoint]]
        #80% of data 

        val = u[perm[firstPoint:secondPoint]]
        #the next 10% 

        test = u[perm[secondPoint:]]
        #the last 10% of the data 

        #check shapes 
        # print(train.shape)
        # print(val.shape)
        # print(test.shape)
        return train, val, test


#test the data set(u, train, val, test) shapes
d = dataset()
u = d.load_data()
d.split_data(u, 0)
#check if any data is NaN or inf 
# print(np.isnan(u).any())
# print(np.isinf(u).any())