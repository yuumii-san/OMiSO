#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Create a training dataset for a stimulation-response model by using latent space alignment.

This script aligns FA subspace of each session to a reference FA subspace
using FA+Procrustes method and creates CNNxLSTM training data.

Author: Yuki Minai
Created: 2025-10-10
Version: 1.0.0
License: CC BY-NC 4.0
"""

import sys
import copy
import numpy as np
import pandas as pd
import pickle

sys.path.append("./util/")
from fa import factor_analysis as fa_mdl
from fa_loading_aligner import align_loadings


def create_training_data(filename_ref, filename_train):
    """
    Create stimulation-response model training data by using latent space alignment.

    Parameters:
        filename_ref (str): Filename of a reference session.
        filename_train (list of str): List of filenames of training sessions.

    Returns:
        list: Training input arrays
        list: Training input pre-stim state
        list: Training output post-stim state
    """
        
    # Load reference FA model and usable channels
    fa_ref_path = f"../model/fa/fa_{filename_ref[0]}.pkl"
    with open(fa_ref_path, "rb") as f:
        fa_model_ref = pickle.load(f)
        
    usable_chan_path = f"../data/usable_channels/usable_channel_list_{filename_ref[0]}.csv"
    usable_chan_ref = pd.read_csv(usable_chan_path, header=None)[0].tolist()
    
    # Load training session data
    fa_models, usable_channels, usable_channels_bool, binned_spikes_pre, binned_spikes_post, stim_chans = [], [], [], [], [], []
    for fname in filename_train:
        # Load FA model
        with open(f"../model/fa/fa_{fname}.pkl", "rb") as f:
            fa_models.append(pickle.load(f))

        # Load usable channel info
        chan_path = f"../data/usable_channels/usable_channel_list_{fname}.csv"
        chan_bool_path = f"../data/usable_channels/usable_channel_bool_{fname}.csv"
        usable_channels.append(pd.read_csv(chan_path, header=None)[0].tolist())
        usable_channels_bool.append(pd.read_csv(chan_bool_path, header=None)[0].tolist())

        # Load spike data
        pre_path = f"../output/binned_spike_cnt/binned_spike_cnt_{fname}_pre.csv"
        post_path = f"../output/binned_spike_cnt/binned_spike_cnt_{fname}_post.csv"
        pre_df = pd.read_csv(pre_path)
        post_df = pd.read_csv(post_path)

        # Filter stimulation trials
        stim_mask = post_df["stim_chan"] != 0
        post_stim = post_df[stim_mask]
        pre_stim = pre_df[stim_mask]

        binned_spikes_post.append(post_stim.iloc[:, :-1].to_numpy()) # drop stim_chan column
        binned_spikes_pre.append(pre_stim.iloc[:, :-1].to_numpy()) # drop stim_chan column
        stim_chans.append(post_stim["stim_chan"].to_numpy())
        
   # Align loadings and compute posteriors
    aligned_zs_pre, aligned_zs_post, stim_chans_aligned = [], [], []
    for i, filename in enumerate(filename_train):
        # Align loadings (1: reference session, 2: align target session)
        L1, L2 = fa_model_ref.fa_params['L'], fa_models[i].fa_params['L']
        keep_chan1, keep_chan2 = usable_chan_ref, usable_channels[i]
        aligned_L2 = align_loadings(L1, L2, keep_chan1, keep_chan2)    
        
        # Update FA model with aligned loadings
        fa_model_aligned = copy.deepcopy(fa_models[i])
        fa_model_aligned.fa_params['L'] = aligned_L2
        
        # Compute posterior with aligned loading
        z_pre, _ = fa_model_aligned.estep(binned_spikes_pre[i][:, usable_channels_bool[i]])
        z_post, _ = fa_model_aligned.estep(binned_spikes_post[i][:, usable_channels_bool[i]])
        
        aligned_zs_pre.append(z_pre['z_mu'])                
        aligned_zs_post.append(z_post['z_mu'])    
        stim_chans_aligned.extend(stim_chans[i])
            
    aligned_zs_pre = np.vstack(aligned_zs_pre)
    aligned_zs_post = np.vstack(aligned_zs_post)

    # Save training data
    print("Saving aligned latent data (pre) to ../output/cnn_training_data/cnn_training_data_zs_pre.csv")
    pd.DataFrame(aligned_zs_pre, columns=range(aligned_zs_pre.shape[1])).to_csv(
        "../output/cnn_training_data/cnn_training_data_zs_pre.csv", index=False
    )
    
    print("Saving aligned latent data (post) to ../output/cnn_training_data/cnn_training_data_zs_post.csv")
    pd.DataFrame(aligned_zs_post, columns=range(aligned_zs_post.shape[1])).to_csv(
        "../output/cnn_training_data/cnn_training_data_zs_post.csv", index=False
    )

    print("Saving stimulation pattern data to ../output/cnn_training_data/cnn_training_data_stim_chans.csv")
    pd.DataFrame(stim_chans_aligned, columns=["stim_chan"]).to_csv(
        "../output/cnn_training_data/cnn_training_data_stim_chans.csv", index=False
    )

    return stim_chans_aligned, aligned_zs_pre, aligned_zs_post
