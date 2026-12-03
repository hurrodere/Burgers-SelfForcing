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
def normalization( train, val, test):
    tMean = np.mean(train)
    tSD = np.std(train)
    t = (train - tMean)/ tSD
    v = (val - tMean) / tSD
    te = (test- tMean) / tSD
    
    return t, v , te, tMean, tSD
    
    
#test the data set(u, train, val, test) shapes
d = dataset()
u = d.load_data()
train, val, test = d.split_data(u, 0)
fake_train = np.array([0., 2.])
fake_val = np.array([10., 12.])
normalization(train = take_train, val = fake_val, test = fake_val) #checking normalization. 
#check if any data is NaN or inf 
# print(np.isnan(u).any())
# print(np.isinf(u).any())


#Actual fitting data. 
train_n, val_n, test_n, mean, sd = normalization(train = train, val = val, test = test)

print("Mean:", mean)
print("Standard dev: " , sd)
print("Training stats:", train_n.mean(), train_n.std())
print("Validation stats: ", val_n.mean(), val_n.std())
