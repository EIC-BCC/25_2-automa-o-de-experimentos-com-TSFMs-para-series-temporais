"""
LSTM Time Series Forecasting
=============================
This module provides an LSTM implementation for time series forecasting,
compatible with the daltoolbox framework used in this project.

Implements:
- LSTM+diff: LSTM with differencing preprocessing
- LSTM+diff+jitter: LSTM with differencing and jittering augmentation

Configuration matches the reference research:
- Single-layer recurrent architecture with input/hidden size = 6
- Linear output layer
- Hyperbolic tangent activation
- Training up to 10,000 epochs using Adam optimizer (lr=1e-3, batch_size=8)
- Sliding window of size 6
- Differencing normalization
- Optional jittering data augmentation

Author: TCC Project
License: Apache 2.0
"""

import logging
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Default configuration
DEFAULT_CONFIG = {
    'input_size': 6,
    'hidden_size': 6,
    'num_layers': 1,
    'epochs': 10000,
    'lr': 1e-3,
    'batch_size': 8,
    'jitter_std': 0.01,
    'early_stopping_patience': 100,
    'validation_split': 0.2,
}


class LSTMModel(nn.Module):
    """
    Single-layer LSTM for time series forecasting.
    
    Architecture:
    - LSTM layer with tanh activation
    - Linear output layer
    """
    
    def __init__(self, input_size: int = 6, hidden_size: int = 6, num_layers: int = 1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=1,  # univariate series
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        self.linear = nn.Linear(hidden_size, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len)
        x = x.unsqueeze(-1)  # (batch, seq_len, 1)
        lstm_out, _ = self.lstm(x)
        # Use last time step
        out = self.linear(lstm_out[:, -1, :])
        return out.squeeze(-1)


class TsLSTM:
    """
    LSTM Time Series Forecaster.
    
    Provides a complete pipeline for training and predicting with LSTM,
    including differencing and optional jittering augmentation.
    
    Attributes:
        input_size (int): Sliding window size
        hidden_size (int): LSTM hidden units
        epochs (int): Maximum training epochs
        lr (float): Learning rate
        batch_size (int): Training batch size
        use_jitter (bool): Whether to use jittering augmentation
        jitter_std (float): Standard deviation for jittering noise
    """
    
    def __init__(
        self,
        input_size: int = 6,
        hidden_size: int = 6,
        num_layers: int = 1,
        epochs: int = 10000,
        lr: float = 1e-3,
        batch_size: int = 8,
        use_jitter: bool = False,
        jitter_std: float = 0.01,
        early_stopping_patience: int = 100,
        validation_split: float = 0.2,
        device: str = 'cpu'
    ):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.use_jitter = use_jitter
        self.jitter_std = jitter_std
        self.early_stopping_patience = early_stopping_patience
        self.validation_split = validation_split
        self.device = device
        
        self.model = None
        self.trained = False
        self.last_diff_value = None  # For inverse differencing
        
        logger.info(f"TsLSTM initialized: input_size={input_size}, hidden_size={hidden_size}, "
                   f"epochs={epochs}, jitter={use_jitter}")
    
    def _apply_differencing(self, series: np.ndarray) -> np.ndarray:
        """Apply first-order differencing."""
        self.last_diff_value = series[-1]
        return np.diff(series)
    
    def _apply_jittering(self, data: np.ndarray) -> np.ndarray:
        """Apply jittering augmentation (doubles data size)."""
        noise = np.random.normal(0, self.jitter_std * np.std(data), data.shape)
        jittered = data + noise
        return np.concatenate([data, jittered], axis=0)
    
    def _create_windows(self, series: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create sliding window samples."""
        X, y = [], []
        for i in range(len(series) - self.input_size):
            X.append(series[i:i + self.input_size])
            y.append(series[i + self.input_size])
        return np.array(X), np.array(y)
    
    def fit(self, series: np.ndarray) -> 'TsLSTM':
        """
        Train the LSTM model on a time series.
        
        Args:
            series: 1D numpy array of time series values
            
        Returns:
            self: Trained model instance
        """
        logger.info(f"Training LSTM on series of length {len(series)}")
        
        # Apply differencing
        diff_series = self._apply_differencing(series)
        
        # Create sliding windows
        X, y = self._create_windows(diff_series)
        
        if len(X) == 0:
            raise ValueError(f"Not enough data to create windows. "
                           f"Need at least {self.input_size + 1} values after differencing.")
        
        # Apply jittering if enabled
        if self.use_jitter:
            X = self._apply_jittering(X)
            y = np.concatenate([y, y])  # Duplicate targets to match
            logger.info(f"Applied jittering: {len(X)} samples")
        
        # Split into train/validation
        split_idx = int(len(X) * (1 - self.validation_split))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        # Convert to tensors
        X_train_t = torch.FloatTensor(X_train).to(self.device)
        y_train_t = torch.FloatTensor(y_train).to(self.device)
        X_val_t = torch.FloatTensor(X_val).to(self.device)
        y_val_t = torch.FloatTensor(y_val).to(self.device)
        
        # Create data loader
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        
        # Initialize model
        self.model = LSTMModel(self.input_size, self.hidden_size, self.num_layers)
        self.model.to(self.device)
        
        # Training setup
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        
        # Early stopping variables
        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None
        
        # Training loop
        for epoch in range(self.epochs):
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            # Validation
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val_t)
                val_loss = criterion(val_outputs, y_val_t).item()
            
            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
            
            if patience_counter >= self.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break
            
            if (epoch + 1) % 500 == 0:
                logger.debug(f"Epoch {epoch + 1}/{self.epochs}, Val Loss: {val_loss:.6f}")
        
        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
        
        self.trained = True
        logger.info(f"Training completed. Best validation loss: {best_val_loss:.6f}")
        
        return self
    
    def predict(self, context: np.ndarray, steps_ahead: int = 1) -> np.ndarray:
        """
        Generate predictions.
        
        Args:
            context: Historical values to use as context (undifferenced)
            steps_ahead: Number of future steps to predict
            
        Returns:
            np.ndarray: Predicted values (undifferenced)
        """
        if not self.trained:
            raise RuntimeError("Model must be trained before prediction")
        
        self.model.eval()
        
        # Apply differencing to context
        diff_context = np.diff(context)
        
        # Store last value for inverse differencing
        last_value = context[-1]
        
        predictions = []
        current_window = diff_context[-self.input_size:].copy()
        
        with torch.no_grad():
            for _ in range(steps_ahead):
                # Predict next diff value
                x = torch.FloatTensor(current_window).unsqueeze(0).to(self.device)
                diff_pred = self.model(x).cpu().numpy()[0]
                
                # Inverse differencing
                pred = last_value + diff_pred
                predictions.append(pred)
                
                # Update for next step
                last_value = pred
                current_window = np.roll(current_window, -1)
                current_window[-1] = diff_pred
        
        return np.array(predictions)


def ts_lstm_create(
    input_size: int = 6,
    hidden_size: int = 6,
    epochs: int = 10000,
    use_jitter: bool = False,
    **kwargs
) -> TsLSTM:
    """
    Factory function to create an LSTM model.
    
    Args:
        input_size: Sliding window size
        hidden_size: LSTM hidden units
        epochs: Maximum training epochs
        use_jitter: Whether to use jittering augmentation
        **kwargs: Additional parameters
        
    Returns:
        TsLSTM: Configured LSTM model instance
    """
    config = DEFAULT_CONFIG.copy()
    config.update({
        'input_size': input_size,
        'hidden_size': hidden_size,
        'epochs': epochs,
        'use_jitter': use_jitter,
    })
    config.update(kwargs)
    
    return TsLSTM(**config)


def ts_lstm_fit(model: TsLSTM, series: Union[np.ndarray, List]) -> TsLSTM:
    """
    Train the LSTM model.
    
    Args:
        model: TsLSTM instance
        series: Time series data
        
    Returns:
        TsLSTM: Trained model
    """
    series = np.array(series).flatten()
    return model.fit(series)


def ts_lstm_predict(
    model: TsLSTM,
    context: Union[np.ndarray, List],
    steps_ahead: int = 1
) -> np.ndarray:
    """
    Generate predictions using the trained LSTM.
    
    Args:
        model: Trained TsLSTM instance
        context: Historical values
        steps_ahead: Number of future steps
        
    Returns:
        np.ndarray: Predicted values
    """
    context = np.array(context).flatten()
    return model.predict(context, steps_ahead)


# Example usage
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    
    # Create sample data
    np.random.seed(42)
    t = np.arange(100)
    series = 10 + 0.5 * t + np.sin(t / 5) * 3 + np.random.normal(0, 1, 100)
    
    # Split
    train = series[:80]
    test = series[80:]
    
    # Train LSTM+diff
    print("Training LSTM+diff...")
    model_diff = ts_lstm_create(use_jitter=False, epochs=1000)
    model_diff = ts_lstm_fit(model_diff, train)
    
    # Predict
    preds_diff = ts_lstm_predict(model_diff, train, steps_ahead=5)
    print(f"LSTM+diff predictions: {preds_diff}")
    print(f"Actual: {test[:5]}")
    
    # Train LSTM+diff+jitter
    print("\nTraining LSTM+diff+jitter...")
    model_jitter = ts_lstm_create(use_jitter=True, epochs=1000)
    model_jitter = ts_lstm_fit(model_jitter, train)
    
    # Predict
    preds_jitter = ts_lstm_predict(model_jitter, train, steps_ahead=5)
    print(f"LSTM+diff+jitter predictions: {preds_jitter}")
    print(f"Actual: {test[:5]}")

