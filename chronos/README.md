# Chronos Model - Architecture and Usage Guide

## Overview

This directory contains the Chronos time series forecasting model integration for the time series prediction project. Chronos is a pre-trained transformer-based model from Amazon that excels at zero-shot time series forecasting.

## Directory Structure

```
chronos/
├── src/
│   ├── config/
│   │   ├── config.yaml          # Training configuration
│   │   └── yaml_test.py         # Config validation script
│   ├── fine_tuning/
│   │   ├── train_test.py        # Main training script
│   │   ├── arrow_test.py        # Data format testing
│   │   ├── climate-data.arrow   # Example training data
│   │   └── noise-data.arrow     # Example noise data
│   ├── integrations/
│   │   ├── ts_chronos.py        # Python implementation
│   │   └── ts_chronos.R         # R wrapper
│   └── zero shot/
│       └── exemplo.R            # Zero-shot examples
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Installation

### Python Dependencies

**Note:** The bootstrap script (`scripts/bootstrap.py`) automatically clones and installs Chronos from the official GitHub repository. For manual installation:

```bash
# Install base dependencies
cd chronos
pip install -r requirements.txt

# Clone and install Chronos from GitHub
git clone https://github.com/amazon-science/chronos-forecasting.git ../aws_chronos
pip install -e ../aws_chronos[all]
```

Required packages (installed via requirements.txt):
- numpy>=1.24.0
- pandas>=2.0.0
- torch>=2.0.0
- transformers>=4.30.0
- gluonts>=0.14.0

**Chronos itself** is installed from the cloned git repository (`chronos/aws_chronos/`), not from PyPI.

### R Dependencies

```r
install.packages(c("reticulate", "daltoolbox"))
```

## Usage

### Python Usage

```python
from chronos.src.integrations.ts_chronos import ts_chronos_create, ts_chronos_predict
import pandas as pd

# Create sample data
df = pd.DataFrame({'value': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})

# Create model
model = ts_chronos_create(
    df=df,
    target='value',
    pred_length=3,
    model='amazon/chronos-t5-small',  # Options: small, base, large
    device_map='cpu'                   # Options: cpu, cuda, mps
)

# Generate predictions
predictions = ts_chronos_predict(model, df, 'value', 3)
print(predictions)
```

### R Usage

```r
library(reticulate)
source("chronos/src/integrations/ts_chronos.R")

# Check environment
check_chronos_environment()

# Create model
model <- ts_chronos(
  model = "amazon/chronos-t5-small",  # Options: small, base, large
  device = "cpu"                      # Options: cpu, cuda, mps
)

# Prepare data
data <- c(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)

# Make predictions (zero-shot)
predictions <- predict(model, x = data, steps_ahead = 3)
print(predictions)
```

## Model Variants

Chronos comes in three sizes:

| Variant | Parameters | Speed | Accuracy | Use Case |
|---------|-----------|-------|----------|----------|
| **small** | ~20M | Fast | Good | Quick experiments |
| **base** | ~200M | Medium | Better | Production use |
| **large** | ~700M | Slow | Best | High accuracy needed |

## Configuration for Fine-tuning

Edit `src/config/config.yaml` to customize training:

```yaml
# Data settings
training_data_paths: 
  - './climate-data.arrow'
probability:
  - 1.0

# Model architecture
model_id: google/t5-efficient-small
model_type: seq2seq
random_init: true
tie_embeddings: true

# Training parameters
context_length: 512
prediction_length: 64
max_steps: 200000
per_device_train_batch_size: 32
learning_rate: 0.001

# Tokenizer settings
tokenizer_class: "MeanScaleUniformBins"
tokenizer_kwargs:
  low_limit: -15.0
  high_limit: 15.0
```

## Fine-tuning

To fine-tune Chronos on your data:

```bash
cd chronos/src/fine_tuning
python train_test.py
```

The training script will:
1. Load configuration from `config/config.yaml`
2. Prepare datasets
3. Initialize the model
4. Train and save checkpoints to `output/`

## Integration with daltoolbox

Chronos follows the daltoolbox interface pattern:

```r
# Create model object
model <- ts_chronos()

# Fit (no-op for pre-trained model)
model <- fit(model, x = train_data)

# Predict
predictions <- predict(model, x = test_data, steps_ahead = 10)
```

## Key Features

✅ **Zero-shot forecasting** - No training required  
✅ **Multiple model sizes** - Choose based on your needs  
✅ **GPU acceleration** - Supports CUDA and MPS  
✅ **Fine-tuning support** - Adapt to your domain  
✅ **Probabilistic forecasts** - Get uncertainty estimates  
✅ **R and Python** - Use from both languages

## Error Handling

The implementation includes comprehensive error handling:

- **ChronosConfigError**: Configuration issues
- **ChronosDataError**: Data format problems
- **Validation checks**: Input validation before prediction
- **Informative messages**: Clear error messages

## Logging

Logging is configured at multiple levels:

```python
import logging
logging.basicConfig(level=logging.INFO)  # INFO, DEBUG, WARNING, ERROR
```

## Best Practices

1. **Start with small model** for experiments
2. **Use appropriate context length** (typically 512)
3. **Check data format** before prediction
4. **Monitor memory usage** with large models
5. **Use GPU** when available for faster inference

## Troubleshooting

### Model fails to load
- Check internet connection (models download on first use)
- Verify disk space for model cache
- Check PyTorch installation

### Out of memory
- Use smaller model variant
- Reduce batch size in config
- Use CPU instead of GPU

### Predictions are poor
- Try larger model variant
- Consider fine-tuning on domain data
- Check data quality and scale

## References

- [Chronos Paper](https://arxiv.org/abs/2403.07815)
- [HuggingFace Models](https://huggingface.co/amazon/chronos-t5-small)
- [GitHub Repository](https://github.com/amazon-science/chronos-forecasting)

## Support

For issues with:
- **Model integration**: Check this README
- **Configuration**: See `config/config.yaml`
- **R interface**: See R documentation in code
- **Python implementation**: See Python docstrings

## License

Apache 2.0 (consistent with Chronos license)

