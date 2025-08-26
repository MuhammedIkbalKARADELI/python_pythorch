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
import os 
import pandas as pd
from torch.utils.data import Dataset
from skimage import io
import torch


# Set device 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
in_channel = 3
num_classes = 10
learning_rate = 1e-3
batch_size = 32
num_epochs = 1

# Load Data


path = "D:/Users/Program Work Space/python work space/projects/cat_dog_clasiffier/train/"


path_train = "train"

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

dataset = CatsAndDogsDataset(csv_file=dataFrame, root_dir=path,transform=transforms.ToTensor())

img_path = os.path.join(path, dataFrame.iloc[1, 0])
image = io.imread(img_path)

