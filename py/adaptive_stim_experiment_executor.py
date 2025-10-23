#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run an adaptive stimulation optimization experiment session.

This script runs an adaptive stimulation optimization session with OMiSO
by updating the inverse model online.

Author: Yuki Minai
Created: 2025-10-10
Version: 1.0.0
License: CC BY-NC 4.0
"""

import os
import sys
import copy
import random
import pickle
import numpy as np
import pandas as pd
import torch
import yaml
import datetime
import json
from matplotlib import pyplot as plt

sys.path.append("./util/")
from spike_data_generator import generate_spike_count_data_pre
from fa_trainer import fit_fa
from fa_loading_aligner import align_loadings
from model_inverter import MLP
from online_model_trainer import train_online_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_adaptive_stimulation_experiment(
    config_path_adaptive_experiment, config_path_spike_cnt_calib, config_path_fa, filename_ref, filename_calib, filename_loop
    ):
    """
    Run an adaptive brain stimulation experiment with OMiSO.

    Parameters:
        config_path_adaptive_experiment (str): Path to the configuration file.
        config_path_spike_cnt_calib (str): Path to the spike cnt configuration file.
        config_path_fa (str): Path to the fa configuration file.
        filename_ref (list of str): List of a reference session file name.
        filename_calib (list of str): List of a calibration firing rate file name.
        filename_loop (list of str): List of an online experiment firing rate file name.

    Returns:
        dict: Adaptive stimulation optimization experiment performance summary.
    """
    
    # Load config
    with open(config_path_adaptive_experiment, "r") as f:
        config = yaml.safe_load(f)
        
    # Experiment settings
    target = config["experiment"].get("target", [0, 0])
    target_dim = config["experiment"].get("target_dimension", [0, 1])
    bin_size_ms = config["experiment"].get("bin_size_ms", 50)
    num_trials = config["experiment"].get("num_trials", 1000)
    epsilon = config["experiment"].get("epsilon_init", 0.5)
    epsilon_floor = config["experiment"].get("epsilon_floor", 0.1)
    gamma = config["experiment"].get("gamma", 0.95)
    num_stim_elec = config["experiment"].get("num_stim_elec", 1)
    num_pre_timestep = config["experiment"].get("num_pre_timestep", 1)
    update_freq = config["experiment"].get("online_model_update_frequency", 5)
    stim_electrodes = config["experiment"].get("uStim_electrodes", [])

    # Model config
    model_path = config["model"].get("model_path", "./")
    model_filename = config["model"].get("model_filename", "")
    save_performance_summary = config['output'].get('save_performance_summary', True)

    # Load test firing rate data
    fr_test = np.loadtxt(f"../data/fr/fr_{filename_loop[0]}.csv", delimiter=",")

    print('Generate spike count data for calibration')
    generate_spike_count_data_pre(filename_calib, config_path_spike_cnt_calib)
        
    print('Fit FA using calibration data')
    fit_fa(filename_calib, config_path_fa)
    
    print('Align FA loading to a reference session')
    with open(f"../model/fa/fa_{filename_ref[0]}.pkl", "rb") as f:
        fa_ref = pickle.load(f)
    with open(f"../model/fa/fa_{filename_calib[0]}.pkl", "rb") as f:
        fa_calib = pickle.load(f)
    
    # Load usable channels
    usable_ref = pd.read_csv(f"../data/usable_channels/usable_channel_list_{filename_ref[0]}.csv", header=None)[0]
    usable_calib = pd.read_csv(f"../data/usable_channels/usable_channel_list_{filename_calib[0]}.csv", header=None)[0]
    usable_ref_bool = pd.read_csv(f"../data/usable_channels/usable_channel_bool_{filename_ref[0]}.csv", header=None)[0]
    usable_calib_bool = pd.read_csv(f"../data/usable_channels/usable_channel_bool_{filename_calib[0]}.csv", header=None)[0]

    # Align FA models
    aligned_L2 = align_loadings(fa_ref.fa_params["L"], fa_calib.fa_params["L"], usable_ref, usable_calib)
    fa_calib_aligned = copy.deepcopy(fa_calib)
    fa_calib_aligned.fa_params["L"] = aligned_L2
        
    print('Load inverse model')
    inverse_model = MLP(len(target_dim) + len(target_dim) * num_pre_timestep, num_stim_elec, torch.nn.Sigmoid()).to(device)
    inverse_model.load_state_dict(torch.load(f"{model_path}{model_filename}.pth", weights_only=True))
    inverse_model.eval()

    print(f"Run adaptive stimulation optimization for {num_trials} trials")
    bin_size_s = bin_size_ms / 1000.0

    # Run adaptive stimulation optimization
    pre_states_hist, post_states_hist, stim_chosen_hist = [], [], []
    pre_states, post_states, stim_chosen = [], [], []
    for trial in range(num_trials):
        
        # Generate pre-stimulation spike counts
        spikes_pre = np.random.poisson(fr_test[0, :] * bin_size_s)

        # Project to latent space (pre)
        z_pre, _ = fa_calib_aligned.estep(spikes_pre[usable_calib_bool].reshape(1, -1))
        z_pre = z_pre["z_mu"][0, target_dim].reshape(1, -1)
        
        # Predict the best stimulation parameter
        input_tensor = torch.cat((torch.tensor(target).unsqueeze(0).float(), torch.tensor(z_pre).float()), dim=1).to(device)
        outputs = inverse_model(input_tensor).cpu().detach().numpy()
        
        # Epsilon-greedy parameter selection
        if epsilon > epsilon_floor:
            epsilon *= gamma
        else:
            epsilon = epsilon_floor
        if random.random() < epsilon:
            chosen_idx = np.random.randint(len(stim_electrodes))
        else:
            chosen_idx = np.argmax(outputs)
            
        # Impose a pre-stim state dependency
        boost_rate = 10
        fr_test_pre_dependent = fr_test[chosen_idx + 1, :] + boost_rate * (spikes_pre > 0)
        
        # Generate post-stimulation spike counts based on the selected parameter
        spikes_post = np.random.poisson(fr_test_pre_dependent * bin_size_s)

        # Project to latent space (post)
        z_post, _ = fa_calib_aligned.estep(spikes_post[usable_calib_bool].reshape(1, -1))
        z_post = z_post["z_mu"][0, target_dim].reshape(1, -1)
        
        pre_states.append(z_pre)
        post_states.append(z_post)
        stim_chosen.append(stim_electrodes[chosen_idx])
        
        pre_states_hist.append(list(z_pre[0]))
        post_states_hist.append(list(z_post[0]))
        stim_chosen_hist.append(stim_electrodes[chosen_idx])
        
        # Update online model
        if (trial + 1) % update_freq == 0:
            print(f"Update online model at trial {trial + 1}")
            updated_model_path = train_online_model(config['online_model_update'], stim_chosen, pre_states, post_states, target, stim_electrodes, num_pre_timestep, len(target_dim))
            inverse_model.load_state_dict(torch.load(updated_model_path, weights_only=True))
            inverse_model.eval()
            pre_states, post_states, stim_chosen = [], [], []

    performance_summary = {
        "induced_activities": post_states_hist,
        "selected_chan_ind": stim_chosen_hist,
        "target": target,
    }
    if save_performance_summary:
        save_time = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        log_dir = f"../output/adaptive_stimulation_experiment/{save_time}/"
        
        isExist = os.path.exists(log_dir)
        if not isExist:
            os.makedirs(log_dir)
        
        log_path = f"{log_dir}adaptive_stimulation_performance_summary_{save_time}.json"
        with open(log_path, "w") as f:
            json.dump(performance_summary, f, indent=4)

    print("### Adaptive stimulation optimization experiment completed ###")
    
    return performance_summary


def visualize_performnace(config_path_adaptive_experiment, performance_summary, smoothing_window=10):
    """
    Visualize an adaptive stimulation optimization experiment performance.

    Parameters:
        config_path_adaptive_experiment (str): Path to the configuration file.
        performance_summary (dict): Experiment performance summary.
    """
    # Load config
    with open(config_path_adaptive_experiment, 'r') as f:
        config_adaptive_experiment = yaml.safe_load(f)
    output_path = config_adaptive_experiment['output'].get('path', '../')
    output_filename = config_adaptive_experiment['output'].get('filename', 'performance_summary.png')
        
    # Load performance summary data for each method
    induced_activities = np.array(performance_summary['induced_activities'])
    selected_chan_ind = np.array(performance_summary['selected_chan_ind'])
    target = np.array(performance_summary['target'])
    
    # Plot the distribution of induced activities
    plt.figure(figsize=(10,4))
    plt.subplot(1,3,1)
    plt.scatter(induced_activities[:,0], induced_activities[:,1], color='pink', s=20)
    plt.scatter(np.mean(induced_activities[:,0]), np.mean(induced_activities[:,1]), s=50, color='pink', edgecolors='deeppink')
    plt.scatter(target[0], target[1], color='red', s=50)
    plt.xlabel('Target dim 1', fontsize=15)
    plt.ylabel('Target dim 2', fontsize=15)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    ax = plt.gca()
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    
    # Plot the selected electrode
    plt.subplot(1,3,(2,3))
    x = list(range(len(induced_activities)))
    plt.scatter(x, selected_chan_ind+1, s=10, color='pink', marker='|')
    plt.xlabel('Trial number in session', fontsize=15)
    plt.ylabel('Stimulated electrode', fontsize=15)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.gca().spines['right'].set_visible(False)
    plt.gca().spines['top'].set_visible(False) 
    plt.ylim([1,96])
    plt.tight_layout()

    print(f"Saving figure to {output_path}{output_filename}")
    plt.savefig(f"{output_path}{output_filename}")
