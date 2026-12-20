#!/usr/bin/env python
# coding: utf-8

# In[1]:


import sys
print(sys.version)


# In[3]:


import torch
print(torch.__version__)


# In[14]:


import torch

torch.manual_seed(1)
vect = torch.arange(0,10)
print("original tensor",vect)
t_splits = torch.chunk(vect,5)
for i in t_splits:
    print(i)
print(len(t_splits))
print(t_splits[0].shape)
print(t_splits[1].shape)
print(t_splits[2].shape)


# In[22]:


import torch

A = torch.ones(3)
B = torch.zeros(2)

print("A:", A)
print("B:", B)


# In[23]:


C = torch.cat([A, B], axis=0)

print("C:", C)
print("Shape:", C.shape)


# In[17]:


A = torch.tensor([10, 20, 30])
B = torch.tensor([40, 50, 60])

C = torch.cat([A, B], dim=0)

print(C)


# In[26]:


import torch

A = torch.ones(3)
B = torch.zeros(3)

print("A:", A)
print("B:", B)
S = torch.stack([A, B], axis=0)

print("S:")
print(S)

print("Shape:", S.shape)


# In[34]:


id_matrix1 = torch.eye(3,3)
id_matrix2 = torch.eye(3,3)
result = torch.cat([id_matrix1,id_matrix2],axis=0)
print(result)
result_stack = torch.stack([id_matrix1,id_matrix2],axis=0)
print(result_stack,result_stack.shape)


# In[35]:


import torch
from torch.utils.data import DataLoader

t = torch.arange(6, dtype=torch.float32)

data_loader = DataLoader(t)

print(t)
print(data_loader)


# In[36]:


for item in data_loader:
    print(item)


# In[37]:


import torch
from torch.utils.data import DataLoader

t = torch.arange(12)

loader = DataLoader(t, batch_size=4)

for batch in loader:
    print(batch)


# In[12]:


import torch
from torch.utils.data import DataLoader
torch.manual_seed(1)
t = 2 * torch.randn(3,3)
dl = torch.eye(3,3)
dataloader = DataLoader(dl)
print(dl)
for dd in dataloader:
    print(dd)
print(t)
t_new = torch.chunk(t,3)
for chunk in t_new:
    print(chunk)




# In[15]:


z = torch.arange(21)
print(z)
loader = DataLoader(z,batch_size = 4,shuffle=False,drop_last=True)
for ff in loader:
    print(ff)


# In[18]:


import torch
from torch.utils.data import Dataset,DataLoader
torch.manual_seed(1)

t_x = torch.rand([4, 3], dtype=torch.float32)
t_y = torch.arange(4)

print(t_x)
print(t_y)

class  JoinDataset(Dataset):

    def __init__(self,x,y):
        self.x = x
        self.y = y

    def __len__(self):

        return len(self.x)

    def __getitem__(self,idx):

        return self.x[idx],self.y[idx]

dataset = JoinDataset(t_x,t_y)
print("Dataset size:", len(dataset))
print("First sample:", dataset[0])
print("Second sample:", dataset[1])

dataloader = DataLoader(dataset=dataset,batch_size=2,shuffle=True)
for i, batch in enumerate(dataloader, 1):

    print(f"Batch {i}:")
    print("x:", batch[0])
    print("y:", batch[1])


# In[19]:


for epoch in range(2):

    print(f"\nEpoch {epoch + 1}")

    for i, batch in enumerate(dataloader, 1):

        print(f"Batch {i}:")
        print("x:", batch[0])
        print("y:", batch[1])


# In[1]:


#creating a dataset from files on your local storage disk
get_ipython().system('python -m pip install pillow')


# In[12]:


import pathlib
from PIL import Image
import matplotlib.pyplot as plt 
import os
import numpy as np
imgdir_path = pathlib.Path('catdogimage')

file_list = sorted([
    str(path)
    for path in imgdir_path.glob('*.jpg')
])

print(file_list)
print("Number of images:", len(file_list))

fig = plt.figure(figsize=(10, 5))

for i, file in enumerate(file_list):

    img = Image.open(file)

    print('Image shape:', np.array(img).shape)

    ax = fig.add_subplot(2, 3,i+1)

    ax.set_xticks([])
    ax.set_yticks([])

    ax.imshow(img)

    ax.set_title(os.path.basename(file), size=8)

plt.tight_layout()
plt.show()

labels = [1 if 'dog' in os.path.basename(file) else 0
          for file in file_list]


# In[15]:


import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
class ImageDataset(Dataset):
    def __init__(self, file_list, labels, transform=None):
        self.file_list = file_list
        self.labels = labels
        self.transform = transform
    def __getitem__(self, index):
        img = Image.open(self.file_list[index])        
        if self.transform is not None:
            img = self.transform(img)
            label = self.labels[index]
        return img, label
    def __len__(self):
        return len(self.labels)

img_height, img_width = 80, 120

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((img_height, img_width)),
])

image_dataset = ImageDataset(file_list, labels, transform)
fig = plt.figure(figsize=(10, 6))
for i, example in enumerate(image_dataset):
    ax = fig.add_subplot(2, 3, i+1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.imshow(example[0].numpy().transpose((1, 2, 0)))
    ax.set_title(f'{example[1]}', size=15)

plt.tight_layout()
plt.show()


# In[ ]:




