# Chronos Time Series Forecasting - R Interface
#
# This module provides an R interface to the Chronos time series forecasting model.
# It uses reticulate to call Python functions from R.
#
# Author: TCC Project
# License: Apache 2.0

library(reticulate)

# Constants - Set path relative to this file's location
# Try multiple possible paths
CHRONOS_PYTHON_SCRIPT <- NULL
possible_paths <- c(
  file.path(getwd(), "chronos", "src", "integrations", "ts_chronos.py"),
  file.path(".", "chronos", "src", "integrations", "ts_chronos.py"),
  "./ts_chronos.py"
)
for (path in possible_paths) {
  if (file.exists(path)) {
    CHRONOS_PYTHON_SCRIPT <- normalizePath(path)
    break
  }
}
if (is.null(CHRONOS_PYTHON_SCRIPT)) {
  CHRONOS_PYTHON_SCRIPT <- file.path(getwd(), "chronos", "src", "integrations", "ts_chronos.py")
}

# =============================================================================
# MAIN CONSTRUCTOR
# =============================================================================

#' Create a Chronos Time Series Model
#'
#' @description
#' Creates a Chronos model object for time series forecasting using Amazon's
#' pre-trained Chronos models. This is a wrapper around the Python implementation.
#'
#' @param model Character string specifying which Chronos model variant to use.
#'   Options: "amazon/chronos-t5-small", "amazon/chronos-t5-base", "amazon/chronos-t5-large"
#' @param device Character string specifying the device to use.
#'   Options: "cpu", "cuda", "mps"
#'
#' @return A Chronos model object (ts_chronos)
#' @export
#'
#' @examples
#' \dontrun{
#' # Create a Chronos model
#' model <- ts_chronos()
#' 
#' # Fit and predict (zero-shot)
#' model <- fit(model, training_data)
#' predictions <- predict(model, x = test_data, steps_ahead = 10)
#' }
ts_chronos <- function(model = "amazon/chronos-t5-small", device = "cpu") {
  # Validate inputs
  valid_models <- c("amazon/chronos-t5-small", "amazon/chronos-t5-base", "amazon/chronos-t5-large")
  valid_devices <- c("cpu", "cuda", "mps")
  
  if (!model %in% valid_models) {
    stop(sprintf(
      "Invalid model '%s'. Must be one of: %s",
      model,
      paste(valid_models, collapse = ", ")
    ))
  }
  
  if (!device %in% valid_devices) {
    stop(sprintf(
      "Invalid device '%s'. Must be one of: %s",
      device,
      paste(valid_devices, collapse = ", ")
    ))
  }
  
  # Create base object using daltoolbox structure
  obj <- list(
    model_type = "chronos",
    model_variant = model,
    device = device,
    model = NULL,
    python_loaded = FALSE,
    fitted = FALSE
  )
  
  # Set class
  class(obj) <- c("ts_chronos", "ts_reg", "list")
  
  return(obj)
}

# =============================================================================
# S3 METHODS
# =============================================================================

#' Fit Chronos Model
#'
#' @description
#' Fits the Chronos model on training data. Note that Chronos models are 
#' pre-trained and don't require fitting for zero-shot prediction. This 
#' function exists for API compatibility with the daltoolbox framework.
#'
#' @param obj A ts_chronos object
#' @param x Training data (numeric vector or data frame)
#' @param y Not used (for compatibility)
#' @param ... Additional arguments
#'
#' @return The fitted model object
#' @export
fit.ts_chronos <- function(obj, x, y = NULL, ...) {
  # Validate inputs
  if (is.null(x) || length(x) == 0) {
    stop("Training data 'x' must be provided and non-empty")
  }
  
  # Load Python module if not already loaded
  if (!obj$python_loaded) {
    obj <- load_python_module(obj)
  }
  
  # Convert to data frame if needed
  if (!is.data.frame(x)) {
    if (is.numeric(x)) {
      df_train <- data.frame(value = as.numeric(x))
    } else {
      stop("Training data 'x' must be numeric or a data frame")
    }
  } else {
    df_train <- x
  }
  
  # Store training data reference
  obj$train_data <- df_train
  obj$fitted <- TRUE
  
  # Call Python fit function (no-op for pre-trained model)
  tryCatch({
    obj$model <- ts_chronos_fit(obj$model, df_train)
  }, error = function(e) {
    warning(sprintf("Fit operation encountered an issue: %s", e$message))
  })
  
  return(obj)
}


#' Predict with Chronos Model
#'
#' @description
#' Make predictions using the Chronos model. This performs zero-shot
#' time series forecasting using the pre-trained Chronos model.
#'
#' @param obj A ts_chronos object
#' @param x Input time series data (numeric vector or data frame)
#' @param y Not used (for compatibility)
#' @param steps_ahead Number of future steps to predict
#' @param ... Additional arguments
#'
#' @return Numeric vector of predictions
#' @export
#'
#' @examples
#' \dontrun{
#' # Create and use model
#' model <- ts_chronos()
#' pred <- predict(model, x = ts_data, steps_ahead = 10)
#' }
predict.ts_chronos <- function(obj, x, y = NULL, steps_ahead = NULL, ...) {
  # Validate inputs
  if (is.null(x) || length(x) == 0) {
    stop("Input data 'x' must be provided and non-empty")
  }
  
  if (is.null(steps_ahead)) {
    # Default: predict same length as input (from ts_arima pattern)
    steps_ahead <- ifelse(is.data.frame(x), nrow(x), length(x))
    message(sprintf("steps_ahead not specified, using default: %d", steps_ahead))
  }
  
  if (steps_ahead <= 0) {
    stop("steps_ahead must be a positive integer")
  }
  
  # Load Python module if not already loaded
  if (!obj$python_loaded) {
    obj <- load_python_module(obj)
  }
  
  # Convert to data frame if needed
  if (!is.data.frame(x)) {
    if (is.numeric(x)) {
      df_test <- data.frame(value = as.numeric(x))
      target <- "value"
    } else {
      stop("Input data 'x' must be numeric or a data frame")
    }
  } else {
    df_test <- x
    # Use the last column as target (typical convention)
    target <- colnames(df_test)[ncol(df_test)]
  }
  
  # Ensure steps_ahead is integer
  steps_ahead <- as.integer(steps_ahead)
  
  # Call Python prediction function (from .GlobalEnv where it was loaded)
  tryCatch({
    pred_df <- .GlobalEnv$ts_chronos_predict(obj$model, df_test, target, steps_ahead)
    
    # Extract predictions as numeric vector
    predictions <- as.numeric(pred_df[[1]])
    
    return(predictions)
    
  }, error = function(e) {
    stop(sprintf(
      "Prediction failed: %s\nCheck that data format is correct and Python environment is configured.",
      e$message
    ))
  })
}


#' Print Method for ts_chronos
#'
#' @param x A ts_chronos object
#' @param ... Additional arguments
#' @export
print.ts_chronos <- function(x, ...) {
  cat("Chronos Time Series Model\n")
  cat("==========================\n")
  cat("Model variant: ", x$model_variant, "\n")
  cat("Device: ", x$device, "\n")
  cat("Python loaded: ", x$python_loaded, "\n")
  
  if (x$fitted) {
    cat("Status: Fitted\n")
    if (!is.null(x$train_data)) {
      n_obs <- ifelse(is.data.frame(x$train_data), nrow(x$train_data), length(x$train_data))
      cat("Training data size: ", n_obs, " observations\n")
    }
  } else {
    cat("Status: Not fitted (zero-shot mode available)\n")
  }
  
  invisible(x)
}


#' Summary Method for ts_chronos
#'
#' @param object A ts_chronos object
#' @param ... Additional arguments
#' @export
summary.ts_chronos <- function(object, ...) {
  print(object)
  
  cat("\nModel Information:\n")
  cat("- Pre-trained: Yes (Amazon Chronos)\n")
  cat("- Type: Transformer-based (T5)\n")
  cat("- Mode: Zero-shot forecasting\n")
  
  invisible(object)
}


#' Evaluate Method for ts_chronos
#'
#' @param object A ts_chronos object
#' @param y_true Actual values
#' @param y_pred Predicted values
#' @param ... Additional arguments
#' @export
evaluate.ts_chronos <- function(object, y_true, y_pred, ...) {
  # Calculate SMAPE (Symmetric Mean Absolute Percentage Error)
  smape <- mean(abs(y_pred - y_true) / ((abs(y_true) + abs(y_pred)) / 2))
  
  # Calculate R-squared
  ss_res <- sum((y_true - y_pred)^2)
  ss_tot <- sum((y_true - mean(y_true))^2)
  r2 <- 1 - (ss_res / ss_tot)
  
  return(list(
    smape = smape,
    R2 = r2,
    mse = mean((y_true - y_pred)^2),
    mae = mean(abs(y_true - y_pred))
  ))
}

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

#' Load Python Module for Chronos
#'
#' @description
#' Internal function to load the Python module via reticulate.
#'
#' @param obj A ts_chronos object
#' @return The updated object with python_loaded set to TRUE
#' @keywords internal
load_python_module <- function(obj) {
  # Configure Python environment  
  # Find project root (where .venv is located)
  project_root <- getwd()
  while (!file.exists(file.path(project_root, ".venv", "bin", "python")) && project_root != "/") {
    project_root <- dirname(project_root)
  }
  
  venv_python <- file.path(project_root, ".venv", "bin", "python")
  
  if (file.exists(venv_python)) {
    # Set environment variable before reticulate initializes
    Sys.setenv(RETICULATE_PYTHON = venv_python)
  } else {
    Sys.setenv(RETICULATE_PYTHON = Sys.which("python3"))
  }
  
  # NOW load reticulate (after setting RETICULATE_PYTHON)
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("Package 'reticulate' is required. Install with: install.packages('reticulate')")
  }
  library(reticulate)
  
  # Check if Python script exists
  if (!file.exists(CHRONOS_PYTHON_SCRIPT)) {
    stop(sprintf(
      "Python script not found at: %s\n  Please ensure the Chronos Python files are in the correct location.",
      CHRONOS_PYTHON_SCRIPT
    ))
  }
  
  # Load Python module
  tryCatch({
    reticulate::source_python(CHRONOS_PYTHON_SCRIPT)
    obj$python_loaded <- TRUE
    message("Python module loaded successfully")
  }, error = function(e) {
    stop(sprintf(
      "Failed to load Python module: %s\n  Check that Python dependencies are installed: chronos-forecasting, torch, transformers",
      e$message
    ))
  })
  
  return(obj)
}


#' Check Python Environment for Chronos
#'
#' @description
#' Check if the Python environment is properly configured for Chronos.
#'
#' @export
#'
#' @examples
#' \dontrun{
#' check_chronos_environment()
#' }
check_chronos_environment <- function() {
  cat("Checking Python Environment for Chronos\n")
  cat("========================================\n\n")
  
  # Check if reticulate is available
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("Package 'reticulate' is required but not installed.\n",
         "Install with: install.packages('reticulate')")
  }
  
  # Check Python
  tryCatch({
    py_config <- reticulate::py_config()
    cat("Python version: ", py_config$version, "\n")
    cat("Python executable: ", py_config$python, "\n\n")
    
    # Check required packages
    required_packages <- c("torch", "pandas", "numpy", "chronos")
    
    cat("Required Python packages:\n")
    for (pkg in required_packages) {
      has_pkg <- reticulate::py_module_available(pkg)
      status <- if (has_pkg) "\u2713 installed" else "\u2717 NOT installed"
      cat(sprintf("  %-20s: %s\n", pkg, status))
    }
    
    cat("\nEnvironment check complete.\n")
    
  }, error = function(e) {
    stop("Python environment check failed: ", e$message)
  })
}


#' Get Chronos Model Information
#'
#' @description
#' Get information about available Chronos model variants.
#'
#' @export
#'
#' @examples
#' \dontrun{
#' get_chronos_models()
#' }
get_chronos_models <- function() {
  models <- data.frame(
    variant = c("small", "base", "large"),
    full_name = c(
      "amazon/chronos-t5-small",
      "amazon/chronos-t5-base",
      "amazon/chronos-t5-large"
    ),
    parameters = c("~20M", "~200M", "~700M"),
    description = c(
      "Fastest, lower accuracy",
      "Balanced speed and accuracy",
      "Slowest, highest accuracy"
    ),
    stringsAsFactors = FALSE
  )
  
  return(models)
}
