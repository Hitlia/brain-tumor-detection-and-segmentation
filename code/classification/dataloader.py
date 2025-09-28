import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

class BrainTumorDataset(Dataset):
    def __init__(self, data_path="./data/raw_data", split="train", transform=None):

        self.data_path = data_path
        self.split = split
        self.transform = transform
        no_images = os.path.join(self.data_path, "no")
        yes_images = os.path.join(self.data_path, "yes")
        self.no_file_list = os.listdir(no_images)
        self.yes_file_list = os.listdir(yes_images)
        if split == "train":
            self.file_list = self.no_file_list[:int(len(self.no_file_list)*0.7)] + self.yes_file_list[:int(len(self.yes_file_list)*0.7)]
            self.num_samples = int(len(self.no_file_list)*0.7) + int(len(self.yes_file_list)*0.7)
        elif split == "val":
            self.file_list = self.no_file_list[int(len(self.no_file_list)*0.7):int(len(self.no_file_list)*0.9)] + self.yes_file_list[int(len(self.yes_file_list)*0.7):int(len(self.yes_file_list)*0.9)]
            self.num_samples = int(len(self.no_file_list)*0.9) + int(len(self.yes_file_list)*0.9) - int(len(self.no_file_list)*0.7) - int(len(self.yes_file_list)*0.7)
        elif split == "test":
            self.file_list = self.no_file_list[int(len(self.no_file_list)*0.9):] + self.yes_file_list[int(len(self.yes_file_list)*0.9):]
            self.num_samples = len(self.no_file_list) + len(self.yes_file_list) - int(len(self.no_file_list)*0.9) - int(len(self.yes_file_list)*0.9)
        else:
            self.file_list = self.no_file_list + self.yes_file_list
            self.num_samples = len(self.no_file_list) + len(self.yes_file_list)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):

        file_name = self.file_list[idx]
        if file_name[0] == 'n' or file_name[0] == 'N':
            image_path = os.path.join(self.data_path, "no", file_name)
            label = 0
        elif file_name[0] == 'y':
            image_path = os.path.join(self.data_path, "yes", file_name)
            label = 1
        
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (256, 256))
        image = np.array(image)
        image = self.normalize_image(image)
        
        # 应用变换
        if self.transform:
            image = self.transform(image=image)
        else:
            # 如果没有变换，至少转换为张量
            image = torch.from_numpy(image).unsqueeze(0).float()
        label = torch.FloatTensor([label])

        batch_data = {
            'input': image,  #1,256,256
            'target': label #1
        }
        return batch_data
    
    @staticmethod
    def normalize_image(image):
        """标准化图像"""
        # 去除异常值
        p99 = np.percentile(image, 99)
        p1 = np.percentile(image, 1)
        image = np.clip(image, p1, p99)
        
        # 标准化到[0, 1]
        if np.max(image) > np.min(image):
            image = (image - np.min(image)) / (np.max(image) - np.min(image))
        
        return image

def make_dataloaders(data_path,batch_size,splits=['train','val','test'],train_transforms=None,val_transforms=None):
    dataloaders = []
    if 'train' in splits:
        train_dataset = BrainTumorDataset(data_path,'train',train_transforms)
        train_loader = DataLoader(train_dataset,batch_size=batch_size,
                                shuffle=True,num_workers=0,drop_last=True,pin_memory=True)
        dataloaders.append(train_loader)
    if 'val' in splits:
        vali_dataset = BrainTumorDataset(data_path,'val',val_transforms)
        vali_loader = DataLoader(vali_dataset,batch_size=batch_size,
                                shuffle=False,num_workers=0,drop_last=True,pin_memory=True)
        dataloaders.append(vali_loader)
    if 'test' in splits:
        test_dataset = BrainTumorDataset(data_path,'test',val_transforms)
        test_loader = DataLoader(test_dataset,batch_size=batch_size,
                                shuffle=False,num_workers=0,drop_last=True,pin_memory=True)
        dataloaders.append(test_loader)
    return dataloaders