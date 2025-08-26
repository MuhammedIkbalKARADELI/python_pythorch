import torch


device = "cuda" if torch.cuda.is_available() else "cpu"
# Eğer bizde cuda yokda cpu ya bakacak ve onla çalıştıracak


my_tensor2 = torch.tensor([[1,2,3], [4,5,6]], dtype=torch.float32, device=device, requires_grad=True)

print(my_tensor2)

"""

tensor([[1., 2., 3.],
        [4., 5., 6.]], requires_grad=True)

"""

print(my_tensor2.dtype) # torch.float32

print(my_tensor2.device) # cpu

print(my_tensor2.shape) # torch.Size([2, 3])

print(my_tensor2.requires_grad)  # True



# Other comman initialization methods

x = torch.empty(size=(3,3))
x = torch.zeros((3,3))
x = torch.rand((3,3))
x = torch.ones((3,3))
x = torch.eye(3,3)
x = torch.arange(start=0, end=5, step=1)  # tensor([0, 1, 2, 3, 4])
x = torch.linspace(start=0.1, end=1, steps=10) 
x = torch.empty(size=(1,5)).normal_(mean=0, std=1)
x = torch.empty(size=(1,5)).uniform_(0,1)
x = torch.diag(torch.ones(3))
print(x)




# How to intiallize and convert tesors to other types (int, float, double)

tensor = torch.arange(4)
print(tensor.bool())
print(tensor.short())
print(tensor.long())
print(tensor.half())
print(tensor.float())
print(tensor.double())

# Array to Tensor conversion and vice-versa

import numpy as np
np_array = np.zeros((5,5)) # numpy array oluşturduk
tensor = torch.from_numpy(np_array) # Numpy arrayi tensora a çevirdik
np_array_back = tensor.numpy()  # tensorumuzu numpy a array a çevrdik.
