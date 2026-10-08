import numpy as np
import pandas
import torch
import torch.nn as nn
import torch.nn.functional as F


class model(torch.nn.Module):
    def __init__(self,
                in_channels = 2, 
                dim = 512, 
                patchsize = 16,batch = 32): 
        self.PEmbed = nn.Conv2d(
            in_channels = in_channels, 
            out_channels = dim,
            kernel_size = patchsize,   
            stride = patchsize 
        )
     #only if you want to use a transformer then use  
    # self.transformer = nn.Transformer(
    #     d_model = dim,
    #     n_heads = 8, 
    #     n_encoderlayers = 6,
    #     n_decoderlayers = 6,
    #     dim_ffn = 598,
    #     dropout = 0.1 )
    
        self.encoder_layer = nn.TransformerEncoderLayer(
        d_model=512, 
        n_heads=4, 
        batch_first=True
        )
        self.encoderLayerWrap = nn.TransformerEncoder(self.encoder_layer, num_layers=3)
    def linearLayer(self, dim = 512, batch = 32, hidden_dim = 64 ):
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.activation = nn.swiglu()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.PEmbed(x)
        x = self.encoderLayerWrap(x)
        x = self.linearLayer(self, x)
        x = torch.flatten(x, start_dim = 1)
    
        return x
    

    