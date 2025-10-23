"""
TODO: Add descroption

Author: Yuki Minai
Created: 2025-10-10
Version: 1.0.0
License: CC BY-NC 4.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class CNNxLSTM(nn.Module):
    """
    CNN x LSTM model
    CNN: Extract spatial feature from uStim pattern input (10x10)
    LSTM: Extract temporal feature from pre-uStim neural activity
    """
    def __init__(self, target_dims, seq_len, pre_state_dims, rnn_hidden_dim=32, rnn_layers=1, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size
        self.seq_len = seq_len
        self.pre_state_dims = pre_state_dims
        
        # LSTM
        self.rnn_hidden_dim = rnn_hidden_dim
        self.rnn_layers = rnn_layers
        self.rnn = nn.LSTM(input_size=pre_state_dims, 
                           hidden_size=rnn_hidden_dim, 
                           num_layers=rnn_layers, 
                           batch_first=True)
        
        # Initialize LSTM weights
        for name, param in self.rnn.named_parameters():
            if 'weight_ih' in name:  # Input-to-hidden weights
                torch.nn.init.xavier_normal_(param)
            elif 'weight_hh' in name:  # Hidden-to-hidden weights
                torch.nn.init.xavier_normal_(param)
            elif 'bias' in name:  # Bias terms
                torch.nn.init.zeros_(param)  # Usually initialized to zero

        # CNN
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.fc1 = nn.Linear(6*6*64, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32+self.rnn_hidden_dim, 32)
        self.fc5 = nn.Linear(32, 10)
        self.fc6 = nn.Linear(10, target_dims)        

        # Initialize CNN weights
        torch.nn.init.xavier_normal_(self.conv1.weight)
        torch.nn.init.xavier_normal_(self.conv2.weight)
        torch.nn.init.xavier_normal_(self.fc1.weight)
        torch.nn.init.xavier_normal_(self.fc2.weight)
        torch.nn.init.xavier_normal_(self.fc3.weight)
        torch.nn.init.xavier_normal_(self.fc4.weight)
        torch.nn.init.xavier_normal_(self.fc5.weight)
        torch.nn.init.xavier_normal_(self.fc6.weight)
        
    def forward(self, pattern, pre_activity):
        """
        pattern: (batch_size, 1, 10, 10)
        pre_activity: (batch_size, seq_len, pre_state_dims)
        """
        # --- Process pre-stimulation neural activity with RNN ---
        _, (embedded_state, _) = self.rnn(pre_activity)  
        embedded_state = embedded_state[-1]  # shape: (batch_size, rnn_hidden_dim)

        # --- Process stimulation pattern with CNN ---
        x = pattern.permute(0, 3, 1, 2) # From (B,H,W,C) -> (B,C,H,W)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = torch.flatten(x, 1)  
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))

        # --- Combine CNN + RNN features ---
        x = torch.cat((x, embedded_state), dim=1)
        x = F.relu(self.fc4(x))
        x = F.relu(self.fc5(x))
        x = self.fc6(x)

        return x
    
    
class MLP(nn.Module):
    def __init__(self, input_size, output_size, activation, layers=[32,64,128,64,32]):
        super().__init__()

        # Define layers with ReLU activation
        self.linear1 = torch.nn.Linear(input_size, layers[0])
        self.activation1 = torch.nn.ReLU()
        self.linear2 = torch.nn.Linear(layers[0], layers[1])
        self.activation2 = torch.nn.ReLU()
        self.linear3 = torch.nn.Linear(layers[1], layers[2])
        self.activation3 = torch.nn.ReLU()
        self.linear4 = torch.nn.Linear(layers[2], layers[3])
        self.activation4 = torch.nn.ReLU()
        self.linear5 = torch.nn.Linear(layers[3], layers[4])
        self.activation5 = torch.nn.ReLU()

        self.output_layer = torch.nn.Linear(layers[4], output_size)
        self.output_activation = activation
        
        # Initialize MLP weights
        torch.nn.init.xavier_normal_(self.linear1.weight)
        torch.nn.init.xavier_normal_(self.linear2.weight)
        torch.nn.init.xavier_normal_(self.linear3.weight)
        torch.nn.init.xavier_normal_(self.linear4.weight)
        torch.nn.init.xavier_normal_(self.linear5.weight)
        torch.nn.init.xavier_normal_(self.output_layer.weight)

    def forward(self, inputs):
        torch.autograd.set_detect_anomaly(True)
        x = inputs.view(inputs.size(0), -1)
        x = self.activation1(self.linear1(x))
        x = self.activation2(self.linear2(x))
        x = self.activation3(self.linear3(x))
        x = self.activation4(self.linear4(x))
        x = self.activation5(self.linear5(x))
        x = self.output_layer(x)
        x = self.output_activation(x)
        return x