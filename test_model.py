import numpy as np
import pandas
import torch
import torch.nn as nn
import torch.nn.functional as F
from borgerModel import model

k = 2 #number of past frames 
network = model(in_channels = k)
x = torch.rand(8, k, 512)
out = network(x)
print(out.shape)
assert out.shape == (8, 512)
