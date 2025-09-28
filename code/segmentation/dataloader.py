import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

class BrainTumorDataset(Dataset):
    def __init__(self, data_path="./data", split="train", transform=None):

        self.data_path = data_path
        self.split = split
        self.transform = transform
        images = os.path.join(self.data_path, "resized", self.split)
        self.file_list = os.listdir(images)
        self.num_samples = len(self.file_list) 

    def __len__(self):
        return self.num_samples

    def _get_data(self, file_name): 
        image_path = os.path.join(self.data_path, "resized", self.split, file_name)
        annotation_path = os.path.join(self.data_path, "annotation_resized", self.split, file_name)
        
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        image = np.array(image)
        image = self.normalize_image(image)
        
        annotation = cv2.imread(annotation_path, cv2.IMREAD_GRAYSCALE)
        annotation = np.array(annotation)
        # 二值化掩码（假设掩码是0-255的二值图像）
        annotation = (annotation > 128).astype(np.float32)
        
        # 应用变换
        if self.transform:
            augmented = self.transform(image=image, mask=annotation)
            image = augmented['image']
            annotation = augmented['mask']
        else:
            # 如果没有变换，至少转换为张量
            image = torch.from_numpy(image).unsqueeze(0).float()
            annotation = torch.from_numpy(annotation).unsqueeze(0).float()
        
        return image, annotation

    def __getitem__(self, idx):

        file_name = self.file_list[idx]
        image_path = os.path.join(self.data_path, "resized", self.split, file_name)
        annotation_path = os.path.join(self.data_path, "annotation_resized", self.split, file_name)
        
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        image = np.array(image)
        image = self.normalize_image(image)
        
        annotation = cv2.imread(annotation_path, cv2.IMREAD_GRAYSCALE)
        annotation = np.array(annotation)
        # 二值化掩码（假设掩码是0-255的二值图像）
        annotation = (annotation > 128).astype(np.float32)
        
        # 应用变换
        if self.transform:
            image, annotation = self.transform(image=image, mask=annotation)
        else:
            # 如果没有变换，至少转换为张量
            image = torch.from_numpy(image).unsqueeze(0).float()
            annotation = torch.from_numpy(annotation).unsqueeze(0).float()

        batch_data = {
            'input': image,  #1,256,256
            'target': annotation #1,256,256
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