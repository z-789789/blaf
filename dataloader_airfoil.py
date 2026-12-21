from torch.utils.data import Dataset
import h5py
import os
import numpy as np
import torch

def PositionalEncoder(x, y):
    freq = 2 ** torch.arange(0, 5, device=x.device, dtype=x.dtype).unsqueeze(0)
    x = (x + 1) * 2 / 3 - 1
    x = torch.FloatTensor(x).reshape(-1, 1)
    y = torch.FloatTensor(y).reshape(-1, 1)
    pe = torch.cat([
        torch.sin(torch.pi*x*freq),
        torch.cos(torch.pi*x*freq),
        torch.sin(torch.pi*y*freq),
        torch.cos(torch.pi*y*freq)
    ],dim=-1)
    return pe

dir_path = r'../'

key = 'p'
value_mean = 81426.49578499493
value_std = 13998.133867953127

def get_airfoil_ind_sensors():
    ind_lower = np.loadtxt('ind_lower.txt', dtype=int)
    ind_upper = np.loadtxt('ind_upper.txt', dtype=int)
    selected_lower = ind_lower[7:ind_lower.size:8]
    selected_upper = ind_upper[0:ind_upper.size:8]
    return np.concatenate([selected_lower, selected_upper], axis=-1)

class Dataset_train_batch(Dataset):
    def __init__(self):
        super().__init__()
        with h5py.File(os.path.join(dir_path, 'naca0012_train.h5')) as f:
            self.data = (torch.FloatTensor(f[key]) - value_mean) / (value_std + 1.e-8)
            x = torch.FloatTensor(f['x_coor'])
            y = torch.FloatTensor(f['y_coor'])
            
        self.pos_emb = PositionalEncoder(x, y)

        self.num_of_data = self.data.shape[0]
        
        self.batch_size = 50
        self.repeat_times = int(np.round(16339/2020))

        self.ind_sensors = get_airfoil_ind_sensors()
        self.sensors_pos_emb = self.pos_emb[self.ind_sensors].unsqueeze(0).expand(50,-1,-1)

        self.shuffled_ind = torch.randperm(self.num_of_data)
        
    def __len__(self):
        return self.repeat_times * 714 // 50
    
    def __getitem__(self, idx):
        if idx == 0: self.shuffled_ind = torch.tile(torch.randperm(self.num_of_data), (self.repeat_times,))
        pts_selected = np.random.randint(0, 16339, 2020)
        sensor_values = torch.concatenate([self.data[self.shuffled_ind[idx*50:(idx+1)*50]][:,self.ind_sensors].unsqueeze(-1), self.sensors_pos_emb], dim=-1)
        return sensor_values, self.pos_emb[pts_selected].unsqueeze(0).expand(50,-1,-1), self.data[self.shuffled_ind[idx*50:(idx+1)*50]][:,pts_selected].unsqueeze(-1)
    

class Dataset_test(Dataset):
    def __init__(self):
        super().__init__()
        with h5py.File(os.path.join(dir_path, 'naca0012_test.h5')) as f:
            self.data = (np.asarray(f[key]) - value_mean) / (value_std + 1.e-8)
            x = torch.FloatTensor(f['x_coor'])
            y = torch.FloatTensor(f['y_coor'])
        self.pos_emb = PositionalEncoder(x, y)

        self.num_of_data = self.data.shape[0]

        self.ind_sensors = get_airfoil_ind_sensors()
        self.sensors_pos_emb = self.pos_emb[self.ind_sensors]
        
    def __len__(self):
        return self.num_of_data
    
    def __getitem__(self, idx):
        sensor_values = np.concatenate([self.data[idx][self.ind_sensors].reshape(-1,1), self.sensors_pos_emb], axis=-1)
        return sensor_values, self.pos_emb[:], self.data[idx][:].reshape(-1, 1)
