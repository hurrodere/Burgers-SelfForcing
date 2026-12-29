import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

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
    


class WindowedDataset(torch.utils.data.Dataset): 
    def __init__(self, u , K):
        super().__init__()
        self.u = torch.from_numpy(u).float()
        self.K = K
        self.n_traj = u.shape[0]
        self.n_frames = u.shape[1] 
        self.windows_per_traj = self.n_frames-K -1 
    def __len__(self): 
        return self.n_traj * self.windows_per_traj 
    def __getitem__(self, idx):
        traj, t = divmod(idx, self.windows_per_traj)
        return self.u[traj, t:t+2], self.u[traj ,t+2 : t+2+self.K]

        
    
# #test the data set(u, train, val, test) shapes
# d = dataset()
# u = d.load_data()
# train, val, test = d.split_data(u, 0)
# fake_train = np.array([0., 2.])
# fake_val = np.array([10., 12.])
# normalization(train = fake_train, val = fake_val, test = fake_val) #checking normalization. 
# #check if any data is NaN or inf 
# # print(np.isnan(u).any())
# # print(np.isinf(u).any())


# #Actual fitting data. 
# train_n, val_n, test_n, mean, sd = normalization(train = train, val = val, test = test)

# print("Mean:", mean)
# print("Standard dev: " , sd)
# print("Training stats:", train_n.mean(), train_n.std())
# print("Validation stats: ", val_n.mean(), val_n.std())

# #Testing windowed dataset class 

# u = np.zeros((2, 6, 3)) #2 trajectoreis 6 frames, 3 grid poitns
# for traj in range(2):
#     for frame in range(6):
#         u[traj, frame, :] = traj * 100 + frame
# ds = WindowedDataset(u, K=1)
# print(len(ds))
# print(ds[0])
# print(ds[1])
# print(ds[3])
# print(ds[4])#check outputs 


# u = np.zeros((2, 6, 3)) #2 trajectoreis 6 frames, 3 grid poitns
# for traj in range(2):
#     for frame in range(6):
#         u[traj, frame, :] = traj * 100 + frame #set each value to combination of each dimension number 

# ds = WindowedDataset(u, K=2)
# print(len(ds))  #check shape    


#real-data
# d = dataset() 
# u = d.load_data()
# train, val, test = d.split_data(u, 0)
# train_n, val_n, test_n, mean, sd = normalization(train, val, test)
# ds = WindowedDataset(train_n, K = 2)

# print(len(ds))
# print(ds[0][1].shape)
# print(ds[len(ds) - 1])
# print(ds[0][0].dtype)
# print(u.dtype)

# loader = DataLoader(ds, batch_size=3)
# inputs, targets = next(iter(loader))
# print(inputs.shape, targets.shape)