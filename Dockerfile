# Dockerfile for LLM Time Series Prediction Project
# ==================================================
# This Dockerfile creates a complete environment with R, Python, and all dependencies
# needed to run time series forecasting experiments with ARIMA, Chronos, and Lag-Llama.
#
# Author: TCC Project
# License: Apache 2.0

FROM rocker/r-ver:4.3.0

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    R_HOME=/usr/local/lib/R \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

# Install system dependencies
RUN apt-get update && apt-get install -y \
    # Build essentials
    build-essential \
    cmake \
    git \
    wget \
    curl \
    # Python
    python3 \
    python3-pip \
    python3-dev \
    python3-venv \
    # R dependencies
    libxml2-dev \
    libcurl4-openssl-dev \
    libssl-dev \
    libfontconfig1-dev \
    libharfbuzz-dev \
    libfribidi-dev \
    libfreetype6-dev \
    libpng-dev \
    libtiff5-dev \
    libjpeg-dev \
    # Additional utilities
    libgit2-dev \
    libssh2-1-dev \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Create symbolic link for python
RUN ln -sf /usr/bin/python3 /usr/bin/python

# Upgrade pip and install Python build tools
RUN pip3 install --no-cache-dir --upgrade pip setuptools wheel

# Install Python dependencies for Chronos
RUN pip3 install --no-cache-dir \
    numpy \
    pandas \
    torch \
    transformers \
    accelerate \
    chronos-forecasting \
    gluonts \
    tensorboard \
    pytorch-lightning \
    pyyaml \
    typer

# Install Python dependencies for Lag-Llama
RUN pip3 install --no-cache-dir \
    ujson \
    einops

# Install Lag-Llama from GitHub (if available)
# Note: This may fail if the repository is not public. In that case, you'll need to
# copy the lag-llama code into the Docker image manually
# RUN pip3 install --no-cache-dir git+https://github.com/time-series-foundation-models/lag-llama.git

# Install R packages from CRAN
RUN R -e "install.packages(c( \
    'devtools', \
    'remotes', \
    'dplyr', \
    'ggplot2', \
    'stringi', \
    'stringr', \
    'reticulate', \
    'yaml', \
    'jsonlite', \
    'tidyverse' \
    ), repos='https://cloud.r-project.org/')"

# Install daltoolbox from GitHub
RUN R -e "remotes::install_github('cefet-rj-dal/daltoolbox', upgrade='never')"

# Install tspredit from GitHub
RUN R -e "remotes::install_github('cefet-rj-dal/tspredit', upgrade='never')"

# Configure reticulate to use system Python
RUN R -e "reticulate::use_python('/usr/bin/python3', required=TRUE)"

# Set working directory
WORKDIR /workspace

# Copy project files
COPY . /workspace/

# Create results directory
RUN mkdir -p /workspace/results/chronos \
    /workspace/results/lag_llama \
    /workspace/results/arima

# Make Python scripts executable
RUN chmod +x /workspace/scripts/run_chronos.py \
    /workspace/scripts/run_llama.py 2>/dev/null || true

# Expose port for Jupyter/RStudio if needed
EXPOSE 8787 8888

# Default command: bash shell
CMD ["/bin/bash"]

# Usage examples:
# ==============
#
# Build the image:
#   docker build -t llm-prediction .
#
# Run Chronos experiments:
#   docker run --rm -v $(pwd)/results:/workspace/results llm-prediction \
#     python3 scripts/run_chronos.py
#
# Run Lag-Llama experiments (zero-shot):
#   docker run --rm -v $(pwd)/results:/workspace/results llm-prediction \
#     python3 scripts/run_llama.py --mode zero-shot
#
# Run Lag-Llama experiments (fine-tuned):
#   docker run --rm -v $(pwd)/results:/workspace/results llm-prediction \
#     python3 scripts/run_llama.py --mode fine-tuned --epochs 50
#
# Run ARIMA experiments (using R):
#   docker run --rm -v $(pwd)/results:/workspace/results llm-prediction \
#     Rscript datasets/climate/wf_arima.R
#
# Interactive shell:
#   docker run --rm -it -v $(pwd)/results:/workspace/results llm-prediction
#
# With GPU support:
#   docker run --rm --gpus all -v $(pwd)/results:/workspace/results llm-prediction \
#     python3 scripts/run_chronos.py --device cuda

