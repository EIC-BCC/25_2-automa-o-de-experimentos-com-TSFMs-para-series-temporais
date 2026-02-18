"""
Lag-Llama Time Series Forecasting Integration

This module provides a wrapper around the Lag-Llama time series forecasting model,
making it compatible with the daltoolbox framework used in this project.

Author: TCC Project
License: Apache 2.0
"""

import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from gluonts.dataset.common import ListDataset
from torch.serialization import add_safe_globals
from gluonts.torch.distributions.studentT import StudentTOutput
from gluonts.torch.modules.loss import DistributionLoss, NegativeLogLikelihood

# Add safe globals for torch serialization
add_safe_globals([StudentTOutput, DistributionLoss, NegativeLogLikelihood])

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Setup paths
# File is at: llama/src/integrations/ts_lag_llama.py
# Model is at: llama/models/lag-llama.ckpt
FILE_PATH = Path(__file__)
MODEL_PATH = (FILE_PATH.parent.parent.parent / "models" / "lag-llama.ckpt").resolve()

# Add to Python path
NORMALIZED_PATH = FILE_PATH.parent.parent.parent.resolve()
sys.path.append(str(NORMALIZED_PATH))
# Add lag_llama directory to path for imports
LAG_LLAMA_PATH = NORMALIZED_PATH / "lag_llama"
sys.path.insert(0, str(LAG_LLAMA_PATH))

# Import Lag-Llama components
try:
    from lag_llama.gluon.estimator import LagLlamaEstimator
    logger.info("Lag-Llama estimator imported successfully")
except ImportError as e:
    logger.error(f"Failed to import Lag-Llama estimator: {e}")
    raise ImportError(
        f"Failed to import Lag-Llama components. "
        f"Ensure the lag_llama package is installed and accessible. Error: {e}"
    )

# Constants
DEFAULT_DATASET_INFO = {
    "start": "1970-01-01 00:00:00",
    "frequency": "M"  # Monthly
}

DEFAULT_TRAINING_PARAMS = {
    'epochs': 50,
    'num_batches_per_epoch': 50,
}


class LagLlamaConfigError(Exception):
    """Raised when there's a configuration error in Lag-Llama model setup."""
    pass


class LagLlamaDataError(Exception):
    """Raised when there's a data-related error in Lag-Llama model."""
    pass


class LagLlamaModelError(Exception):
    """Raised when there's a model-related error in Lag-Llama."""
    pass


def validate_model_checkpoint(model_path: Path) -> None:
    """
    Validate that the model checkpoint exists and is loadable.
    
    Args:
        model_path: Path to the model checkpoint
        
    Raises:
        LagLlamaConfigError: If checkpoint is missing or invalid
    """
    if not model_path.exists():
        raise LagLlamaConfigError(
            f"Model checkpoint not found at: {model_path}\n"
            f"Please ensure the lag-llama.ckpt file is in the models/ directory."
        )
    
    try:
        # Try to load the checkpoint to validate it
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = torch.load(model_path, map_location=device)
        
        if "hyper_parameters" not in model:
            raise LagLlamaConfigError(
                f"Invalid model checkpoint: missing 'hyper_parameters' key"
            )
        
        if "model_kwargs" not in model["hyper_parameters"]:
            raise LagLlamaConfigError(
                f"Invalid model checkpoint: missing 'model_kwargs' in hyper_parameters"
            )
        
        logger.info(f"Model checkpoint validated successfully: {model_path}")
        
    except Exception as e:
        raise LagLlamaConfigError(f"Failed to validate model checkpoint: {e}")


def format_time_series(
    x: Union[np.ndarray, List],
    dataset_info: Dict[str, str]
) -> ListDataset:
    """
    Format time series data for Lag-Llama using ListDataset.
    
    This function prepares the time series data in the format expected by
    the Lag-Llama estimator, including start date and frequency information.
    
    Args:
        x: Time series data as numpy array or list
        dataset_info: Dictionary with 'start' date and 'frequency'
        
    Returns:
        ListDataset: Formatted dataset for Lag-Llama
        
    Raises:
        LagLlamaDataError: If data formatting fails
    """
    try:
        # Ensure data is a 1D array
        if isinstance(x, np.ndarray):
            if len(x.shape) != 1:
                x = x.reshape(-1)
            x = x.tolist()
        elif not isinstance(x, list):
            raise LagLlamaDataError(
                f"Data must be numpy array or list, got {type(x)}"
            )
        
        # Validate dataset_info
        if "start" not in dataset_info:
            logger.warning("'start' not in dataset_info, using default")
            dataset_info["start"] = DEFAULT_DATASET_INFO["start"]
        
        if "frequency" not in dataset_info:
            logger.warning("'frequency' not in dataset_info, using default")
            dataset_info["frequency"] = DEFAULT_DATASET_INFO["frequency"]
        
        # Create ListDataset
        dataset = ListDataset(
            data_iter=[{
                "start": dataset_info["start"],
                "target": x
            }],
            freq=dataset_info["frequency"]
        )
        
        logger.debug(f"Formatted time series with {len(x)} observations")
        return dataset
        
    except Exception as e:
        logger.error(f"Failed to format time series: {e}")
        raise LagLlamaDataError(f"Failed to format time series data: {e}")


def ts_lag_llama_predict(
    dataset: Union[np.ndarray, List],
    steps_ahead: int = 1,
    epochs: int = 50,
    dataset_info: Optional[Dict[str, str]] = None,
    val_dataset: Optional[ListDataset] = None,
    zs: bool = False,
    num_samples: int = 100,
) -> List:
    """
    Generate predictions using the Lag-Llama model.
    
    This is the main prediction function callable from R via reticulate.
    It supports both zero-shot and fine-tuned prediction modes.
    
    Args:
        dataset: Time series data as numpy array or list
        steps_ahead: Number of future steps to predict
        epochs: Number of epochs for fine-tuning (ignored in zero-shot mode)
        dataset_info: Dictionary with 'start' date and 'frequency'
        val_dataset: Optional validation dataset for fine-tuning
        zs: If True, use zero-shot mode; if False, fine-tune the model
        num_samples: Number of samples to generate for probabilistic forecasting
        
    Returns:
        List of forecast objects with mean attribute
        
    Raises:
        LagLlamaConfigError: If configuration is invalid
        LagLlamaDataError: If data is invalid
        LagLlamaModelError: If prediction fails
        
    Example:
        >>> data = np.array([1, 2, 3, 4, 5])
        >>> predictions = ts_lag_llama_predict(data, steps_ahead=3, zs=True)
    """
    # Validate inputs
    if steps_ahead <= 0:
        raise LagLlamaConfigError(
            f"steps_ahead must be positive, got {steps_ahead}"
        )
    
    if epochs <= 0:
        raise LagLlamaConfigError(
            f"epochs must be positive, got {epochs}"
        )
    
    if num_samples <= 0:
        raise LagLlamaConfigError(
            f"num_samples must be positive, got {num_samples}"
        )
    
    # Validate model checkpoint
    validate_model_checkpoint(MODEL_PATH)
    
    # Use default dataset_info if not provided
    if dataset_info is None:
        dataset_info = DEFAULT_DATASET_INFO.copy()
        logger.info(f"Using default dataset_info: {dataset_info}")
    
    # Validate dataset
    if isinstance(dataset, np.ndarray):
        if len(dataset) == 0:
            raise LagLlamaDataError("Dataset is empty")
    elif isinstance(dataset, list):
        if len(dataset) == 0:
            raise LagLlamaDataError("Dataset is empty")
    else:
        raise LagLlamaDataError(
            f"Dataset must be numpy array or list, got {type(dataset)}"
        )
    
    # Determine device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    try:
        # Load model checkpoint
        logger.info(f"Loading model from: {MODEL_PATH}")
        model = torch.load(MODEL_PATH, map_location=device)
        estimator_args = model["hyper_parameters"]["model_kwargs"]
        
        # Create estimator
        logger.info("Creating Lag-Llama estimator")
        estimator = LagLlamaEstimator(
            ckpt_path=str(MODEL_PATH),
            prediction_length=steps_ahead,
            context_length=len(dataset) if isinstance(dataset, (list, np.ndarray)) else len(dataset),
            
            # Trainer arguments
            trainer_kwargs={"max_epochs": epochs},
            num_batches_per_epoch=DEFAULT_TRAINING_PARAMS['num_batches_per_epoch'],
            
            # Model hyperparameters from checkpoint
            input_size=estimator_args["input_size"],
            n_layer=estimator_args["n_layer"],
            n_embd_per_head=estimator_args["n_embd_per_head"],
            n_head=estimator_args["n_head"],
            scaling=estimator_args["scaling"],
            time_feat=estimator_args["time_feat"],
        )
        
        # Format dataset
        logger.info("Formatting dataset")
        formatted_dataset = format_time_series(dataset, dataset_info)
        
        # Create predictor
        if zs:
            # Zero-shot prediction
            logger.info("Running zero-shot prediction")
            predictor = estimator.create_predictor(
                transformation=estimator.create_transformation(),
                module=estimator.create_lightning_module()
            )
        else:
            # Fine-tuning
            logger.info(f"Fine-tuning model for {epochs} epochs")
            predictor = estimator.train(
                training_data=formatted_dataset,
                validation_data=val_dataset
            )
        
        # Generate forecasts
        logger.info(f"Generating {num_samples} forecast samples")
        forecasts = predictor.predict(
            dataset=formatted_dataset,
            num_samples=num_samples
        )
        
        # Convert to list and return
        result = list(forecasts)
        logger.info(f"Prediction completed successfully: {len(result)} forecasts generated")
        
        return result
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise LagLlamaModelError(f"Failed to generate predictions: {e}")


# Example usage
if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.DEBUG)
    
    # Create sample data
    logger.info("Creating sample data")
    sample_data = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    
    # Test zero-shot prediction
    logger.info("\nTesting zero-shot prediction...")
    try:
        predictions = ts_lag_llama_predict(
            dataset=sample_data,
            steps_ahead=3,
            zs=True
        )
        
        logger.info("Predictions generated successfully")
        for i, pred in enumerate(predictions):
            logger.info(f"Forecast {i}: mean = {pred.mean}")
            
    except Exception as e:
        logger.error(f"Test failed: {e}")
        raise
