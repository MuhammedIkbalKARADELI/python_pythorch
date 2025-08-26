


import os 
import pandas as pd
from torch.utils.data import Dataset
from skimage import io
import torch
import matplotlib.pyplot as plt



path = "D:/Users/Program Work Space/python work space/projects/cat_dog_clasiffier/train/"

files_train = os.listdir("train")
#print(files_train)


image = io.imread('train/dog.9997.jpg')
plt.imshow(image)
plt.show()
