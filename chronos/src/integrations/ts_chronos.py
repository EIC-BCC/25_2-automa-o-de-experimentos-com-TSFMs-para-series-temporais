"""
Chronos Time Series Forecasting Integration

This module provides a wrapper around Amazon's Chronos time series forecasting model,
making it compatible with the daltoolbox framework used in this project.

Author: TCC Project
License: Apache 2.0
"""

import logging
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd
import torch
from chronos import ChronosPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Constants
ALLOWED_MODELS = [
    "amazon/chronos-t5-small",
    "amazon/chronos-t5-base",
    "amazon/chronos-t5-large",
]

ALLOWED_DEVICES = ["cuda", "cpu", "mps"]

DEFAULT_MODEL_CONFIG = {
    'model': "amazon/chronos-t5-small",
    'device_map': "cpu",
    'num_samples': 50,
    'temperature': 0.8,
    'top_k': 100,
    'top_p': 0.9,
    'limit_prediction_length': True,
}


class ChronosConfigError(Exception):
    """Raised when there's a configuration error in Chronos model setup."""
    pass


class ChronosDataError(Exception):
    """Raised when there's a data-related error in Chronos model."""
    pass


class TsChronosNet:
    """
    Chronos Time Series Network Wrapper
    
    This class wraps Amazon's Chronos model for time series forecasting,
    providing a simplified interface for use with the daltoolbox framework.
    
    Attributes:
        model_name (str): Name of the Chronos model being used
        device_map (str): Device where the model runs (cuda/cpu/mps)
        torch_dtype (torch.dtype): PyTorch data type for tensors
        prediction_length (int): Number of steps to forecast
        num_samples (int): Number of samples for probabilistic forecasting
        temperature (float): Sampling temperature for predictions
        top_k (int): Top-K sampling parameter
        top_p (float): Nucleus sampling parameter
        limit_prediction_length (bool): Whether to limit prediction length
        pipeline (ChronosPipeline): The underlying Chronos pipeline
    
    Example:
        >>> import pandas as pd
        >>> df = pd.DataFrame({'value': [1, 2, 3, 4, 5]})
        >>> model = TsChronosNet(
        ...     df_test=df,
        ...     data_target='value',
        ...     prediction_length=3
        ... )
    """
    
    def __init__(
        self,
        df_test: pd.DataFrame,
        data_target: str,
        model: Literal[
            "amazon/chronos-t5-small",
            "amazon/chronos-t5-base",
            "amazon/chronos-t5-large"
        ] = "amazon/chronos-t5-small",
        device_map: Literal["cuda", "cpu", "mps"] = "cpu",
        torch_dtype: torch.dtype = torch.bfloat16,
        prediction_length: int = 12,
        num_samples: int = 20,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        limit_prediction_length: bool = True,
    ):
        """
        Initialize the Chronos time series forecasting model.
        
        Args:
            df_test: DataFrame containing the time series data
            data_target: Name of the target column in df_test
            model: Chronos model variant to use
            device_map: Device to run the model on
            torch_dtype: PyTorch data type for tensors
            prediction_length: Number of future time steps to predict
            num_samples: Number of samples to draw for each prediction
            temperature: Sampling temperature (higher = more random)
            top_k: Top-K sampling parameter
            top_p: Nucleus sampling probability
            limit_prediction_length: Whether to limit the prediction length
            
        Raises:
            ChronosConfigError: If model or device_map are invalid
            ChronosDataError: If df_test or data_target are invalid
        """
        # Validate inputs
        self._validate_inputs(df_test, data_target, model, device_map, prediction_length)
        
        # Store configuration
        self.model_name = model
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.prediction_length = prediction_length
        self.num_samples = num_samples
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.limit_prediction_length = limit_prediction_length
        
        # Store data references
        self.df_test = df_test
        self.data_target = data_target
        
        # Initialize the pipeline
        logger.info(f"Loading Chronos model: {self.model_name}")
        try:
            self.pipeline = ChronosPipeline.from_pretrained(
                self.model_name,
                device_map=self.device_map,
                torch_dtype=self.torch_dtype,
            )
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise ChronosConfigError(f"Failed to load Chronos model: {e}")
        
        # Prepare context data
        self.context_series = None
        self._prepare_context()
    
    def _validate_inputs(
        self,
        df_test: pd.DataFrame,
        data_target: str,
        model: str,
        device_map: str,
        prediction_length: int
    ) -> None:
        """Validate initialization inputs."""
        # Validate model
        if model not in ALLOWED_MODELS:
            raise ChronosConfigError(
                f"Invalid model '{model}'. Allowed models are: {ALLOWED_MODELS}"
            )
        
        # Validate device
        if device_map not in ALLOWED_DEVICES:
            raise ChronosConfigError(
                f"Invalid device_map '{device_map}'. Allowed devices are: {ALLOWED_DEVICES}"
            )
        
        # Validate DataFrame
        if not isinstance(df_test, pd.DataFrame):
            raise ChronosDataError(
                f"df_test must be a pandas DataFrame, got {type(df_test)}"
            )
        
        if df_test.empty:
            raise ChronosDataError("df_test DataFrame is empty")
        
        # Validate target column
        if data_target not in df_test.columns:
            raise ChronosDataError(
                f"Target column '{data_target}' not found in DataFrame. "
                f"Available columns: {df_test.columns.tolist()}"
            )
        
        # Validate prediction length
        if prediction_length <= 0:
            raise ChronosConfigError(
                f"prediction_length must be positive, got {prediction_length}"
            )
        
        if len(df_test) < prediction_length:
            logger.warning(
                f"DataFrame has {len(df_test)} rows but prediction_length is "
                f"{prediction_length}. Using all available data as context."
            )
    
    def _prepare_context(self) -> None:
        """Prepare the context series for prediction."""
        try:
            # Use all data except prediction_length for context
            context_len = max(len(self.df_test) - self.prediction_length, 1)
            data = self.df_test.iloc[:context_len]
            
            # Convert to tensor
            self.context_series = torch.tensor(
                data[self.data_target].values,
                dtype=torch.float32
            )
            
            logger.debug(f"Context prepared with {len(self.context_series)} observations")
        except Exception as e:
            logger.error(f"Failed to prepare context: {e}")
            raise ChronosDataError(f"Failed to prepare context data: {e}")
    
    def predict(self) -> torch.Tensor:
        """
        Generate predictions using the Chronos model.
        
        Returns:
            torch.Tensor: Predicted values
            
        Raises:
            ChronosDataError: If prediction fails
        """
        try:
            logger.info(f"Generating forecast for {self.prediction_length} steps ahead")
            
            forecast = self.pipeline.predict(
                inputs=self.context_series,
                prediction_length=self.prediction_length,
                num_samples=self.num_samples,
                temperature=self.temperature,
                top_k=self.top_k,
                top_p=self.top_p,
                limit_prediction_length=self.limit_prediction_length,
            )
            
            logger.info("Forecast generated successfully")
            return forecast[0]
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise ChronosDataError(f"Failed to generate predictions: {e}")


def ts_chronos_create(
    df: pd.DataFrame,
    target: str,
    pred_length: int,
    model: str = None,
    device_map: str = None,
    **kwargs
) -> TsChronosNet:
    """
    Create a Chronos model instance.
    
    This is the main factory function for creating Chronos models,
    callable from R via reticulate.
    
    Args:
        df: DataFrame containing the time series data
        target: Name of the target column
        pred_length: Number of steps to forecast
        model: Model variant (optional, defaults to small)
        device_map: Device to use (optional, defaults to cpu)
        **kwargs: Additional parameters for TsChronosNet
    
    Returns:
        TsChronosNet: Configured Chronos model instance
        
    Example:
        >>> df = pd.DataFrame({'value': [1, 2, 3, 4, 5]})
        >>> model = ts_chronos_create(df, 'value', 3)
    """
    # Validate inputs
    if df.empty:
        raise ChronosDataError("Cannot create model with empty DataFrame")
    
    if not target:
        raise ChronosDataError("Target column name must be provided")
    
    if pred_length <= 0:
        raise ChronosConfigError("pred_length must be positive")
    
    # Use defaults if not provided
    config = DEFAULT_MODEL_CONFIG.copy()
    if model:
        config['model'] = model
    if device_map:
        config['device_map'] = device_map
    config.update(kwargs)
    
    # Create and return model
    logger.info(f"Creating Chronos model with {pred_length} prediction length")
    return TsChronosNet(
        df_test=df,
        data_target=target,
        prediction_length=pred_length,
        **config
    )


def ts_chronos_fit(model: TsChronosNet, df_train: pd.DataFrame) -> TsChronosNet:
    """
    Fit the Chronos model (placeholder for compatibility).
    
    Note: Chronos models are pre-trained and don't require fitting
    for zero-shot prediction. This function exists for API compatibility
    with the daltoolbox framework.
    
    Args:
        model: Chronos model instance
        df_train: Training data (not used for zero-shot)
    
    Returns:
        TsChronosNet: The model instance (unchanged)
    """
    logger.info("Fit called (no-op for pre-trained Chronos model)")
    return model


def ts_chronos_predict(
    model: TsChronosNet,
    df_test: pd.DataFrame,
    target: str,
    pred_length: int
) -> pd.DataFrame:
    """
    Generate predictions using the Chronos model.
    
    This function is called from R via reticulate to generate forecasts.
    
    Args:
        model: Chronos model instance (not used, recreated for each call)
        df_test: DataFrame containing the time series data
        target: Name of the target column
        pred_length: Number of steps to forecast
    
    Returns:
        pd.DataFrame: DataFrame containing predictions
        
    Raises:
        ChronosDataError: If prediction fails
    """
    try:
        # Create a new model instance for this prediction
        logger.info("Creating model for prediction")
        model = ts_chronos_create(df_test, target, pred_length)
        
        # Generate forecast
        forecast = model.predict()
        
        # Extract median forecast
        forecast_median = np.quantile(forecast.numpy(), 0.5, axis=0)
        
        # Return as DataFrame
        result = pd.DataFrame(forecast_median, columns=['prediction'])
        logger.info(f"Prediction completed: {len(result)} values")
        
        return result
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise ChronosDataError(f"Failed to generate predictions: {e}")


# Example usage
if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.DEBUG)
    
    # Create sample data
    data_values = [120, 130, 125, 135, 140, 145, 150, 155, 160, 165, 170, 175, 180]
    df_test = pd.DataFrame({'sales': data_values})
    
    # Create model
    print("Creating Chronos model...")
    model = ts_chronos_create(
        df=df_test,
        target='sales',
        pred_length=3
    )
    
    # Make predictions
    print("\nGenerating predictions...")
    predictions = ts_chronos_predict(model, df_test, 'sales', 3)
    
    # Display results
    print("\nForecasted Values:")
    print(predictions)
