import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

class BrainTumorDataset(Dataset):
    def __init__(self, data_path="./data/raw_data", split="pred", transform=None):

        self.data_path = data_path
        self.split = split
        self.transform = transform
        images = os.path.join(self.data_path, "pred")
        self.file_list = os.listdir(images)
        self.num_samples = len(self.file_list)
        
    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):

        file_name = self.file_list[idx]
        image_path = os.path.join(self.data_path, "pred", file_name)
        
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        rows, cols = image.shape
        image = cv2.resize(image, (256, 256))
        image = np.array(image)
        image = self.normalize_image(image)
        
        if self.transform:
            image = self.transform(image=image)
        else:
            # 如果没有变换，至少转换为张量
            image = torch.from_numpy(image).unsqueeze(0).float()

        batch_data = {
            'input': image,  #1,256,256
            'file_name': file_name,
            'rows': rows,
            'cols': cols,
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

def make_dataloaders(data_path,batch_size,transform):
    pred_dataset = BrainTumorDataset(data_path,'pred',transform)
    pred_loader = DataLoader(pred_dataset,batch_size=batch_size,
                                shuffle=False,num_workers=0,drop_last=True,pin_memory=True)
    return pred_loader