#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Run OMiSO using 96 single electrode uSgim patterns

Author: Yuki Minai
Created: 2025-10-10
Version: 1.0.0
License: CC BY-NC 4.0
"""
 
import numpy as np
import pandas as pd
import yaml

from spike_data_generator import generate_spike_count_data_pre, generate_spike_count_data_post
from fa_trainer import fit_fa
from train_data_creator import create_training_data
from model_trainer import train_stim_res_model
from model_inverter import invert_model
from adaptive_stim_experiment_executor import run_adaptive_stimulation_experiment, visualize_performnace


def main():
    print("Loading config paths")
    with open("../config/config_path.yaml", "r") as f:
        config_path = yaml.safe_load(f)

    base_path = config_path["config_path_base"]
    config_spike_cnt_ref = f"{base_path}{config_path['spike_cnt_ref']}.yaml"
    config_spike_cnt_train_pre = f"{base_path}{config_path['spike_cnt_train']}_pre.yaml"
    config_spike_cnt_train_post = f"{base_path}{config_path['spike_cnt_train']}_post.yaml"
    config_spike_cnt_calib = f"{base_path}{config_path['spike_cnt_calib']}.yaml"

    config_fa = f"{base_path}{config_path['fa']}"
    config_cnn = f"{base_path}{config_path['cnn']}"
    config_inversion = f"{base_path}{config_path['inversion']}"
    config_adaptive_experiment = f"{base_path}{config_path['adaptive_experiment']}"

    print("Loading data file names")
    with open(f"{base_path}{config_path['filenames']}", "r") as f:
        filenames = yaml.safe_load(f)

    filename_ref = filenames["reference"] # Align reference
    filenames_train = filenames["train"] # Stimulation-response model training data
    filename_calib = filenames["calib"] # Calibration data for adaptive stimulation optimization
    filename_loop = filenames["loop"] # Adaptive stimulation optimization experiment
        
    print('\n****************')
    print('Step 1. Run a reference session')
    generate_spike_count_data_pre([f"{f}_pre" for f in filename_ref], config_spike_cnt_ref)
        
    print('\n****************')
    print('Step 2. Fit FA using no stimulation trials in a reference session data')
    fit_fa(filename_ref, config_fa)
    
    print('\n****************')
    print('Step 3. Run stimulation-response model training data collection sessions')
    generate_spike_count_data_pre([f"{f}_pre" for f in filenames_train], config_spike_cnt_train_pre)
    generate_spike_count_data_post([f"{f}_pre" for f in filenames_train], [f"{f}_post" for f in filenames_train], config_spike_cnt_train_post)
    
    print('\n****************')
    print('Step 4. Fit FA using training data')
    fit_fa(filenames_train, config_fa)
    
    print('\n****************')
    print('Step 5. Align training FA loadings to a reference loading and create stimulation-response training data')
    create_training_data(filename_ref, filenames_train)
    
    print('\n****************')
    print('Step 6. Train stimulation-response model')
    train_stim_res_model(config_cnn)
    
    print('\n****************')
    print('Step 7. Invert stimulation-response model')
    invert_model(config_inversion)
    
    print('\n****************')
    print('Step 8. Run an adaptive stimulation optimization session with online model update')
    performance_summary = run_adaptive_stimulation_experiment(
        config_adaptive_experiment, config_spike_cnt_calib, config_fa, filename_ref, filename_calib, filename_loop
        )
    
    print('\n****************')
    print('Step 9. Visualize an adaptive stimulation performance')
    visualize_performnace(config_adaptive_experiment, performance_summary)
    
    
if __name__=="__main__":
    main()