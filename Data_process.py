from torch.utils.data import Dataset
import torch
import pandas as pd
import cv2

# Cài đặt dữ liệu giả lập cho Dog và Cat
class DogCatDataset(Dataset):
    def __init__(self, mode='train', transform=None):
        self.transform = transform
        df = pd.read_csv(f'/kaggle/working/{mode}_data.csv')
        self.data = [i for i in df['path']]
        self.labels = [i for i in df['label']]

    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        image = cv2.imread(self.data[idx])
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label