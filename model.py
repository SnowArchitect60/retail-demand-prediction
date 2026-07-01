import torch
import torch.nn as nn

class RetailHybridNet(nn.Module):

    def __init__(self, 
                 num_features = 8, 
                 lstm_hidden = 64, 
                 fc_hidden = 64, 
                 dropout_rate = 0.2):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout_rate,
        )
        
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden + num_features, fc_hidden),
            nn.BatchNorm1d(fc_hidden),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(fc_hidden, fc_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(fc_hidden // 2, 2),
        )

    def forward(self, sales_sequence, features):
        _, (hidden, _) = self.lstm(sales_sequence)
        lstm_out = hidden[-1]
        combined = torch.cat([lstm_out, features], dim=1)
        return self.fc(combined)