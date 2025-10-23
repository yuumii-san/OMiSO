"""
Update the inverse model online using PPO-inspired loss.

Author: Yuki Minai
Created: 2025-10-10
Version: 1.0.0
License: CC BY-NC 4.0
"""

import os
import json
from datetime import datetime
import numpy as np
import torch
from torch import nn

from model_inverter import MLP

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def train_online_model(
    config, stim_elec_list, pre_state_list, post_state_list, target, stim_candidate_elecs, num_pre_timestep, target_dimensionality
    ):
    """
    Update the inverse model online using PPO-inspired loss
    
    Parameters:
        config (dict): Configuration for online model update.
        stim_elec_list (list of int): List of stimulated electrode used in each trial.
        pre_state_list (list of ndarray): List of pre-stimulation neural activity states for each trial.
        post_state_list (list of ndarray): List of post-stimulation neural activity states for each trial.
        target (ndarray): Target neural activity vector.
        stim_candidate_elecs (list of int): List of all candidate stimulation electrodes.
        num_pre_timestep (int): Number of pre-stimulation time steps used for modeling.
        target_dimensionality (int): Dimensionality of the target neural activity.

    Returns:
        str: Path to the updated inverse model file.
    """
    
    save_time_folder = datetime.now().strftime("%Y%m%d%H%M")
    save_time_file = datetime.now().strftime("%Y%m%d%H%M%S")
        
    # Load config
    reward_baseline = config["reward_baseline"]
    num_epoch = config['num_epoch']
    clip_val = config['clip_val']
    lr = config['lr']
    weight_decay = config['weight_decay']
    clip_output = config['clip_output']
    save_model_checkpoint = config['save_model_checkpoint']
    save_log = config['save_log']

    # Construct input tensor: [target, pre_state]
    pre_states = torch.from_numpy(np.array(pre_state_list)).float().reshape(
        len(pre_state_list), target_dimensionality * num_pre_timestep
    )
    targets = torch.tensor(target, dtype=torch.float32).repeat(len(pre_states), 1)
    inputs = torch.stack([
        torch.cat([
            torch.tensor(target, dtype=torch.float32, device=device).unsqueeze(0),
            pre_state.unsqueeze(0).to(device)
        ], dim=1).cpu()
        for pre_state in pre_states
    ])

    # Convert stimulated electrodes ID to indices
    stim_elec_indices_list = torch.tensor([
        [stim_candidate_elecs.index(stim_elec)]
        for stim_elec in stim_elec_list
    ], device=device)
    
    # Load inverse model
    model_path = f"../model/mlp/inverse_model.pth"
    input_dim = target_dimensionality + target_dimensionality * num_pre_timestep
    output_dim = len(stim_candidate_elecs)
    inverse_model = MLP(input_dim, output_dim, nn.Sigmoid()).to(device)
    inverse_model_orig = MLP(input_dim, output_dim, nn.Sigmoid()).to(device)
    inverse_model.load_state_dict(torch.load(model_path, weights_only=True))
    inverse_model_orig.load_state_dict(torch.load(model_path, weights_only=True))

    # Get the original inverse_model predictions
    with torch.no_grad():
        orig_outputs_all = inverse_model_orig(inputs.reshape(inputs.shape[0], 1, 1, inputs.shape[2]).to(device))
        orig_outputs_all = torch.clamp(orig_outputs_all, min=clip_output, max=1 - clip_output).detach() # To avoid log(0)   
        orig_log_suitabilities = torch.log(torch.gather(orig_outputs_all, dim=1, index=stim_elec_indices_list))        
    
    optimizer = torch.optim.AdamW(inverse_model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Update inverse model
    for pre_ind, (post_state, action_index, input_tensor, orig_log_suitability) in enumerate(
        zip(post_state_list, stim_elec_indices_list, inputs, orig_log_suitabilities)
    ):
        post_state_tensor = torch.tensor(post_state, dtype=torch.float32).reshape(1, target_dimensionality)
        rewards = -torch.sum(torch.abs(torch.tensor(target) - post_state_tensor), dim=1).to(device)
        advantage = rewards + reward_baseline
                
        for ep in range(num_epoch):            
            # Get inverse model prediciton
            inverse_model_out = inverse_model(input_tensor.reshape(1, 1, 1, inputs.shape[2]).to(device))
            inverse_model_out = torch.clamp(inverse_model_out, min=clip_output, max=1 - clip_output) # To avoid log(0)         
            
            # PPO-inspired loss
            curr_log_suitability = torch.log(torch.gather(inverse_model_out, dim=1, index=action_index.view(1, -1)))
            
            # Instead of computing the ratio directly from suitability (which could be very small or even zero), 
            # compute log difference first and then exponentiating it for numerical stability
            log_ratio = torch.clamp(curr_log_suitability - orig_log_suitability, -10, 10) # Clamp to avoid overflow or underflow when computing exp()
            ratio = torch.exp(log_ratio)
            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1 - clip_val, 1 + clip_val) * advantage
            loss = -torch.min(surr1, surr2).mean() # Take negative to run Gradient Ascent
            
            # Gradient update
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
    # Save updated model
    torch.save(inverse_model.state_dict(), model_path)
    if save_model_checkpoint:
        os.makedirs(f"../model/mlp/checkpoints/{save_time_folder}/", exist_ok=True)
        torch.save(inverse_model.state_dict(), f"../model/mlp/checkpoints/{save_time_folder}/inverse_model_{save_time_file}.pth")
    
    if save_log:
        log_dir = f"../output/closed_loop_experiment/online_model_update/{save_time_folder}/"
        os.makedirs(log_dir, exist_ok=True)

        log_data = {
            "num_epoch": num_epoch,
            "stim_candidate_elecs": stim_candidate_elecs,
            "pre_states": pre_states.tolist(),
            "targets": targets.tolist(),
            "inputs": inputs.tolist(),
            "stim_elec_indices": stim_elec_indices_list.cpu().tolist(),
            "post_states": torch.tensor(post_state_list).squeeze(1).tolist(),
        }

        with open(os.path.join(log_dir, f"online_model_update_log_{save_time_file}.json"), "w") as f:
            json.dump(log_data, f, indent=4)
    
    return model_path