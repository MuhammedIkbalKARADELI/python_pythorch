import torch
import torch.nn as nn # All neural netwroks modules
import torch.optim as optim  # For optimizers like SGD, Adam, etc.
import torch.nn.functional as F  # Parameters functions, like (some) activation functions
from torch.utils.data import DataLoader  
import torchvision.datasets as datastes
import torchvision.transforms as transforms # Transformations we can perform on our dataset for augmentation
import numpy as np 
from tqdm import tqdm 


# Create Fully connected Network

class NN(nn.Module):
    def __init__(self, input_size, num_classes): # (28x28 = 784) 

        """
        Here we define the layers of the network. We create two fully connected layers

        paramaters: 
        input_size: the size of the input, in this cae 784 (28x28)
        num_classes: the number of classes we want to predict, in thiss case 10 (0-9)
        """

        super(NN, self).__init__()
        # Our first linear layer take input_size, in this case 784 nodes to 50
        # and our second linear layer takes 50 to the num_classes we have, in this case 10
        self.fc1 = nn.Linear(input_size, 50)
        self.fc2 = nn.Linear(50,num_classes)

    def forward(self,x):
        """
        x here is the mnist images and we run it through fc1, fc2 that we create above
        we also add a relu activation functiion in between and for that (since it has no parameters)
        I recommended using nn.functional(F)

        """
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# model = NN(784, 10) 
# x = torch.randn(64, 784)  
# print(model(x).shape)


# Set Device 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# hyperparamaters
input_size = 784
num_classes = 10
learning_rate = 0.001
batch_size = 64
num_epochs = 1


# Load Data
train_dataset = datastes.MNIST(root="datasets/", train=True, transform=transforms.ToTensor(), download=True)
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

test_dataset = datastes.MNIST(root="datasets/", train=False, transform=transforms.ToTensor(), download=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=True)

# Initialize Networks
model = NN(input_size=input_size, num_classes=num_classes).to(device)

# Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)




# Train Network
for epoch in range(num_epochs):
    for batch_idx ,(data, targets) in enumerate(tqdm(train_loader)):
        # Get data to cuda if possible 
        data = data.to(device=device)
        targets = targets.to(device=device)
        
        # Get to correct shape 
        data  = data.reshape(data.shape[0], -1)

        # forward
        scores = model(data)
        loss = criterion(scores, targets)

        # backward
        optimizer.zero_grad()
        loss.backward()

        # gradient descent or adam step
        optimizer.step() 

# check accuracy on training  & test to see how good our model

def check_accuracy(loader, model):
    """
    Check accuracy of our trained model given a loader and a model
    """
    
    num_correct = 0
    num_samples = 0
    model.eval()

    # we don't need to keeep track of gradients here so we wrap it in torch.no_grad()
    with torch.no_grad():
        # Loop through the data

        for x,y in loader:
            # Move data to device 
            x = x.to(device=device)
            y = y.to(device=device)
            x = x.reshape(x.shape[0], -1)

            # Get to correct shape
            scores = model(x)
            _,predictions = scores.max(1)

            # check how many we got correct
            num_correct += (predictions == y).sum()

            # Keep track of number of samples
            num_samples += predictions.size(0)
        
    model.train()
    return num_correct / num_samples


# Check accuray on training & test to see how good our model

print(f"Accuracy on training set: {check_accuracy(train_loader, model)*100:.2f}")
print(f"Accuracy on test set: {check_accuracy(test_loader, model)*100:.2f}")

 








