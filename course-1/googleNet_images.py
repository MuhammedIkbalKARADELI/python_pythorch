import torch
import os
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision
from torch.utils.data import DataLoader # Gives the easier datasets managment and creates mini batches 
from customDataset import CatsAndDogsDataset
from tqdm import tqdm
import pandas as pd
import torch.utils.data as data
from sklearn.preprocessing import OneHotEncoder
import numpy as np

# Set device 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
in_channel = 3
num_classes = 10
learning_rate = 1e-3
batch_size = 32
num_epochs = 1

# Load Data


path_train = "train/"




files_train = os.listdir(path_train)


condition = []
for i in files_train:
    if i.split(".")[0] == "cat":
        condition.append("cat")
    elif i.split(".")[0] == "dog":
        condition.append("dog")
    else:
        condition.append("neither")



dataFrame = pd.DataFrame({"file name":files_train, "label":condition} )
y = pd.get_dummies(dataFrame.label)
z = y.cat
dataFrame = dataFrame["file name"]

dataFrame = pd.DataFrame({"file name":files_train, "label":z} )


transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]
    )


dataset = CatsAndDogsDataset(csv_file=dataFrame, root_dir=path_train,transform=transforms.ToTensor())



train_set, test_set = data.random_split(dataset,[20000, 5000])



train_loader = DataLoader(dataset=train_set, batch_size=batch_size, shuffle=True)

test_loader = DataLoader(dataset=test_set, batch_size=batch_size, shuffle=True)


# Model 
model = torchvision.models.googlenet(pretrained = True)  # Load Model
model.to(device)

# loss and optimizer 
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Train Network
for epoch in range(num_epochs):
    losses = []

    for batch_idx, (data, targets) in enumerate(tqdm(train_loader)):
        # Get data to cuda if possible
        data = np.array(data)
        data = torch.from_numpy(data)
        data = data.to(device)
        targets = np.array(targets)
        targets = torch.from_numpy(targets)
        targets = targets.to(device)

        # forward
        scores = model(data)
        loss = criterion(scores, targets)

        # backward
        optimizer.zero_grad()
        loss.backward()

        # gradient descent or adam step
        optimizer.step()
    
    print(f"Cost at epoch {epoch} is {sum(losses)/len(losses)}")

# Check accuracy on training & test to see how good our model
def check_accuracy(loader, model):
    num_correct = 0
    num_samples = 0
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device=device)
            y = y.to(device=device)

            scores = model(x)
            _, predictions = scores.max(1)
            num_correct += (predictions == y).sum()
            num_samples += predictions.size(0)
        
        print(f"Got {num_correct} / {num_samples} with accuracy {float(num_correct) / float(num_samples)*100:.2f}")


    model.train()
    

print("Checking accuracy on Training Set")
check_accuracy(train_loader, model=model)

print("Checking accuracy on Test Set")
check_accuracy(test_loader, model=model)