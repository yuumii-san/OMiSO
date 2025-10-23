#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Train a CNN model and obtain uStim reponse predictions to all possible uStim patterns.

This script trains a CNN model using the merged training dataset across sessions
and use the trained model to obtain the uStim response predictions.

Author: Yuki Minai
Created: 2025-10-10
Version: 1.0.0
License: CC BY-NC 4.0
"""

import os

import numpy as np
import pandas as pd
import yaml
from scipy.io import loadmat
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
import torch.nn.functional as F

from models import CNNxLSTM

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class GridDataset(Dataset):
    """
    Grid format input dataset class for a CNN model.
    """
    def __init__(self, inputs1, inputs2, outputs):
        self.inputs1 = inputs1
        self.inputs2 = inputs2
        self.outputs = outputs
    
    def __len__(self):
        return len(self.inputs1)
    
    def __getitem__(self, idx):
        x1 = torch.tensor(self.inputs1[idx], dtype=torch.float32)  # Convert input to tensor
        x2 = torch.tensor(self.inputs2[idx], dtype=torch.float32)  # Convert input to tensor
        y = torch.tensor(self.outputs[idx], dtype=torch.float32) # Convert output to tensor
        return x1, x2, y
  
    
def train_stim_res_model(config_path):
    """
    Train a stimulation-response model

    Parameters:
        config_path (str): Path to the configuration file.
    """
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    input_path_base = config['input'].get('input_path_base', './')
    input_filename = config['input'].get('input_filename', [])
    cmp_path_base = config['input'].get('cmp_path_base', './')
    cmp_filename = config['input'].get('cmp_filename', '')
    target_dimensions_ind = config['input'].get('target_dimensions_ind', [0])
    kernel_size = config['cnn'].get('kernel_size', 3)
    train_val_split = config['train'].get('train_val_split', [])
    batch_size = config['train'].get('batch_size', 32)
    num_training_epochs = config['train'].get('num_training_epochs', [])
    lr = config['train'].get('lr', 0.001)
    optim = config['train'].get('optimizer', 'Adam')
    verbose = config['train'].get('verbose', False)
    output_path = config['output'].get('output_path', './')
    output_filename = config['output'].get('output_filename', './')

    print('Transform input stim_chan into 10x10 array format')
    cmp_map = loadmat(cmp_path_base + cmp_filename)
    ARRAY_MAP = cmp_map['arraymap']
    stim_chans_train = np.array(pd.read_csv(f"{input_path_base}{input_filename}_stim_chans.csv")['stim_chan'])
    
    arrays = []
    for sample_elec in stim_chans_train:
        array = np.zeros((10, 10))
        array[ARRAY_MAP == sample_elec] = 1
        arrays.append(array.reshape(10, 10, 1))
    arrays = np.array(arrays)  # shape (#data, 10, 10, 1)

    print('Load aligned latent activity data')
    zs_train_pre = np.array(pd.read_csv(f"{input_path_base}{input_filename}_zs_pre.csv"))
    zs_train_filtered_pre = zs_train_pre[:, target_dimensions_ind]
    zs_train_post = np.array(pd.read_csv(f"{input_path_base}{input_filename}_zs_post.csv"))
    zs_train_filtered_post = zs_train_post[:, target_dimensions_ind]

    print('Prepare dataset and dataloader')
    # Initialize dataset
    dataset = GridDataset(arrays, zs_train_filtered_pre, zs_train_filtered_post)

    # Split the dataset into train and validation sets (e.g. 80% train, 20% val)
    train_size = int(train_val_split[0] * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # Create DataLoader for each dataset
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)  # Set batch size as needed
    valid_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize a CNNxLSTM model, loss function, and optimizer
    fit_hist_dict_all = {}
    net = CNNxLSTM(len(target_dimensions_ind), seq_len=1, pre_state_dims=2, rnn_hidden_dim=32, rnn_layers=1, kernel_size=3)

    criterion = nn.MSELoss()
    loss_val_hist = []
    min_loss_val = np.inf
    min_loss_epoch = 0
    
    if optim == 'Adam':
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    elif optim == 'SGD':
        optimizer = torch.optim.SGD(net.parameters(), lr=lr)

    # Train a CNNxLSTM model
    print('Train a model')

    for epoch in range(num_training_epochs):  # loop over the dataset multiple times
        net.to(device)
        net.train()
        running_loss = 0.0

        for i, data in enumerate(train_dataloader):
            pattern = data[0]
            pattern = pattern.to(torch.float32).to(device)
            pre_activity = data[1]
            pre_activity = pre_activity.unsqueeze(1) # (batch_size, 1, pre_state_dims)
            pre_activity = pre_activity.to(torch.float32).to(device)
            labels = data[2]
            labels = labels.to(torch.float32).to(device)

            optimizer.zero_grad()
            outputs = net(pattern, pre_activity)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            if verbose:
                if i % 50 == 49: # print every 50 mini-batches
                    print(f'[{epoch + 1}, {i + 1:5d}] training loss: {running_loss / 50:.3f}')
                    running_loss = 0.0

        # Assess validation performance
        net.eval()
        running_loss_val = 0.0
        N_valid = len(valid_dataloader)
        for j, data in enumerate(valid_dataloader):
            pattern = data[0]
            pattern = pattern.to(torch.float32).to(device)
            pre_activity = data[1]
            pre_activity = pre_activity.unsqueeze(1) # (batch_size, 1, pre_state_dims)
            pre_activity = pre_activity.to(torch.float32).to(device)
            labels = data[2]
            labels = labels.to(torch.float32).to(device)

            outputs_val = net(pattern, pre_activity)
            loss_val = criterion(outputs_val, labels)
            running_loss_val += loss_val.item()
        avg_loss_val = running_loss_val / N_valid
        loss_val_hist.append(avg_loss_val)

        # Display the validation performance
        print(f'Epoch {epoch + 1}, validation loss {running_loss_val / N_valid:.3f}')

        # Save the best validation model so far
        if epoch==0:
            model_dir = f"{output_path}model/cnnxlstm/"

            # Create a directory if it does not exist
            isExist = os.path.exists(model_dir)
            if not isExist:
                os.makedirs(model_dir)

            model_path = f'{model_dir}{output_filename}.pth'
            torch.save(net.state_dict(), model_path) # save model 
        elif min_loss_val > avg_loss_val:
            min_loss_val = avg_loss_val
            min_loss_epoch = epoch
            torch.save(net.state_dict(), model_path) # save model

    print('Finish Training')