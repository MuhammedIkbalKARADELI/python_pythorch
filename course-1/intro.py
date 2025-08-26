import torch
import torch.nn as nn

class NeuralNetwork(nn.Module):
    pass

x = torch.rand(64,10)
y = torch.rand(64,10)
z = x + y

print(z.shape)


"""
x = torch.rand(64,10)
torch.Size([64, 10])
"""
 
print(torch.__version__)  #  1.13.1+cpu


