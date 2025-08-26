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

#print(train_loader)
print(type(train_loader))
