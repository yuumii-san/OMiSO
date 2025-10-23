"""
Invert a stimulation-response model

This script trains an inverse model to predict a stimulation pattern that
can induces a desired latent response using a trained stim-res model.

Author: Yuki Minai
Created: 2025-10-10
Version: 1.0.0
License: CC BY-NC 4.0
"""

import os
import json
import yaml
import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from scipy.io import loadmat

from models import MLP, CNNxLSTM

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
save_time = datetime.datetime.now().strftime("%Y%m%d%H%M%S")

# cmp file
CMP_PATH = "../data/arraymap/"
CMP_NAME = "array_map.mat"
ARRAY_MAP = loadmat(os.path.join(CMP_PATH, CMP_NAME))["arraymap"]

def invert_model(config_path):
    print("Load config")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Settings
    setting = config["setting"]
    target_dim = setting["target_dim"]
    target_dimension_str = setting["target_dimension_str"]
    num_pre_timestep = setting["num_pre_timestep"]
    search_space = setting["search_space"]
    uStim_electrodes = setting["uStim_electrodes"]
    
    if search_space == 'single':
        num_stim_elec = 1
    elif search_space == 'five':
        num_stim_elec = 5
    else:
        raise ValueError(f"Unsupported search_space: {search_space}")
    
    # Input/output config
    train_data_path_base = config["inputs_data"]["train_data_path_base"]
    train_data_filename = config["inputs_data"]["train_data_filename"]

    # Stimulation-response model config
    stim_res = config["stim_res_model"]
    stim_res_model_folder = stim_res["stim_res_model_folder"]
    stim_res_model_filename = stim_res["stim_res_model_filename"]
    num_bagging_models = 1

    # Inverse model config
    inv_cfg = config["inverse_model"]
    batch_size_inverse = inv_cfg["batch_size"]
    inverse_model_lr = inv_cfg["lr"]
    total_training_episode = inv_cfg["total_training_episode"]
    total_validation_episode = inv_cfg["total_validation_episode"]
    early_stop_patience = inv_cfg["early_stop_patience"]
    run_validation_every = inv_cfg["run_validation_everyXtrial"]

    # Output config
    output = config["output"]
    inverse_model_path = output["inverse_model_path"]
    inverse_model_filename = output["inverse_model_filename"]
    result_summary_output_path = output["result_summary_output_path"]
    result_summary_output_filename = output["result_summary_output_filename"]

    # Load pre-stimulation state data from the stim-res model training data
    data_pre = pd.read_csv(f"{train_data_path_base}{train_data_filename}_pre.csv", index_col=0)
    data_pre_filtered = np.array(data_pre[target_dimension_str])

    # Generate all possible stimulation patterns
    inputs, inputs_interpretable = [], []
    for elec in uStim_electrodes:
        mat = np.zeros((10, 10))
        mat[ARRAY_MAP == elec] = 1
        inputs.append(mat.reshape([1, 10, 10]))
        inputs_interpretable.append(str(elec))

    inputs = np.array(inputs)
    
    # Load stimulation-response model
    stim_res_model = CNNxLSTM(
        target_dim,
        seq_len=1,
        pre_state_dims=2,
        rnn_hidden_dim=32,
        kernel_size=3,
    ).to(device)
    model_path = os.path.join(stim_res_model_folder, stim_res_model_filename)
    stim_res_model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))

    # Prepare validation data
    idx_prestates_val = np.random.choice(len(data_pre_filtered), size=total_validation_episode, replace=True)
    prestates_val = torch.tensor(data_pre_filtered[idx_prestates_val], dtype=torch.float32).to(device)
    prestates_val = prestates_val.contiguous().view(total_validation_episode, -1)
    prestates_val_seq = prestates_val.unsqueeze(1)
    
    idx_patterns_val = np.random.choice(len(inputs), size=total_validation_episode, replace=True)
    patterns_val = torch.tensor(inputs).view(len(inputs), -1)[idx_patterns_val].to(torch.float32).to(device)
    patterns_val = patterns_val.contiguous().view(total_validation_episode, -1)
    patterns_val_img = patterns_val.view(len(patterns_val), 10, 10, 1)
            
    # Compute stim_res_model predictions for validation data
    stim_res_model.eval()
    with torch.no_grad():
        targets_val = stim_res_model(patterns_val_img, prestates_val_seq).unsqueeze(0)
    
    val_inputs = torch.cat((targets_val.squeeze(0), prestates_val_seq.squeeze(1)), dim=1)

    # Initialize inverse_model and optimizer
    inverse_model = MLP(target_dim + target_dim * num_pre_timestep, len(uStim_electrodes), nn.Sigmoid()).to(device)
    optimizer = torch.optim.AdamW(inverse_model.parameters(), lr=inverse_model_lr)

    print("Start training inverse model")
    l1_best = 100
    early_stop_counter_l1 = 0
    logs = {"train_loss": [], "valid_l1": [], "best_l1": []}    
    for ep in range(total_training_episode):
        # Sample random prestates and patterns
        idx_prestates = np.random.choice(len(data_pre_filtered), size=batch_size_inverse, replace=True)        
        prestates = torch.tensor(data_pre_filtered[idx_prestates], dtype=torch.float32).to(device)
        prestates_seq = prestates.unsqueeze(1)

        idx_patterns = np.random.choice(len(inputs), size=batch_size_inverse, replace=False)
        patterns = torch.tensor(inputs).view(len(inputs), -1)[idx_patterns].to(torch.float32).to(device)
        patterns_img = patterns.view(len(patterns), 10, 10, 1)
        
        # Get stim_res_model predictions to use them as target states
        stim_res_model.eval()
        with torch.no_grad():
            targets = stim_res_model(patterns_img, prestates_seq).unsqueeze(0)

        # Prepare input and output for the inverse model
        train_inputs = torch.cat((targets.squeeze(0), prestates_seq.squeeze(1)), dim=1)
        train_outputs = torch.zeros(batch_size_inverse, len(uStim_electrodes), device=device)
        for i, idx in enumerate(idx_patterns):
            train_outputs[i, idx] = 1
        
        # Model update
        train_pred = inverse_model(train_inputs.reshape(train_inputs.shape[0], 1, 1, -1))
        loss = F.binary_cross_entropy(train_pred, train_outputs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        logs["train_loss"].append(float(loss.detach().cpu()))
        
        if ep % run_validation_every == 0:
            # Get inverse model prediction and choose top k sutability electrode (k=num_stim_elec)
            val_outputs = inverse_model(val_inputs.reshape(val_inputs.shape[0], 1, 1, -1))
            val_stim_elec_ind = torch.topk(val_outputs, num_stim_elec).indices.cpu().numpy()
            val_stim_elec_10x10 = torch.tensor(inputs[val_stim_elec_ind]).view(len(patterns_val), 10, 10, 1).float().to(device)
            
            # Get stim_res_model predictions for the stim pattern predicted by the inverse model
            stim_res_model.eval()
            with torch.no_grad():
                stim_res_model_pred = stim_res_model(val_stim_elec_10x10, prestates_val_seq).unsqueeze(0)

            l1 = torch.mean(torch.abs(targets_val - stim_res_model_pred)).item()

            if l1 < l1_best:
                os.makedirs(inverse_model_path, exist_ok=True)
                torch.save(inverse_model.state_dict(), os.path.join(inverse_model_path, f"{inverse_model_filename}.pth"))
                l1_best = l1
                early_stop_counter_l1 = 0
            else:
                early_stop_counter_l1 += 1

            logs["valid_l1"].append(float(l1))
            logs["best_l1"].append(l1_best)

            if early_stop_counter_l1 > early_stop_patience:
                print(f"Early stopping at episode {ep}")
                break

    os.makedirs(result_summary_output_path, exist_ok=True)
    with open(os.path.join(result_summary_output_path, result_summary_output_filename), "w") as f:
        json.dump(logs, f)

    print("Training completed successfully.")
