import numpy as np
import pandas
import torch
import torch.nn as nn
import torch.nn.functional as F


class model(torch.nn.Module):
    def __init__(self,n_x,
                in_channels = 2, 
                dim = 64, 
                patchsize = 16, hidden_dim = 216): 
        super().__init__()
        self.PEmbed = nn.Conv1d(
            in_channels = in_channels, 
            out_channels = dim,
            kernel_size = patchsize,   
            stride = patchsize 
        )
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, patchsize)
        self.position = nn.Parameter(torch.randn(1, n_x//patchsize, dim))
    
     #only if you want to use a transformer then use  
    # self.transformer = nn.Transformer(
    #     d_model = dim,
    #     n_heads = 8, 
    #     n_encoderlayers = 6,
    #     n_decoderlayers = 6,
    #     dim_ffn = 598,
    #     dropout = 0.1 )
    
        self.encoder_layer = nn.TransformerEncoderLayer(
        d_model=dim, 
        nhead=4, 
        batch_first=True
        )
        self.encoderLayerWrap = nn.TransformerEncoder(self.encoder_layer, num_layers=3)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.PEmbed(x)
        x = torch.transpose(x, 1, 2)
        x = x + self.position
        x = self.encoderLayerWrap(x)
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        x = torch.flatten(x, start_dim = 1)
    
        return x
    
    
    