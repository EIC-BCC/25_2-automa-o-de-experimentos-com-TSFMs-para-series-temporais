# Lag-Llama Time Series Forecasting - R Interface
#
# This module provides an R interface to the Lag-Llama time series forecasting model.
# It uses reticulate to call Python functions from R.
#
# Author: TCC Project
# Date: 2025
# License: Apache 2.0

# Note: reticulate is loaded lazily in load_python_module() after setting RETICULATE_PYTHON
# DO NOT load reticulate here or it will initialize with wrong Python before we can configure it

# Constants - Set path relative to this file's location
# Try multiple possible paths
LAG_LLAMA_PYTHON_SCRIPT <- NULL
possible_paths <- c(
  file.path(getwd(), "llama", "src", "integrations", "ts_lag_llama.py"),
  file.path(".", "llama", "src", "integrations", "ts_lag_llama.py"),
  "./ts_lag_llama.py"
)
for (path in possible_paths) {
  if (file.exists(path)) {
    LAG_LLAMA_PYTHON_SCRIPT <- normalizePath(path)
    break
  }
}
if (is.null(LAG_LLAMA_PYTHON_SCRIPT)) {
  LAG_LLAMA_PYTHON_SCRIPT <- file.path(getwd(), "llama", "src", "integrations", "ts_lag_llama.py")
}

# =============================================================================
# MAIN CONSTRUCTOR
# =============================================================================

#' Create a Lag-Llama Time Series Model
#'
#' @description
#' Creates a Lag-Llama model object for time series forecasting.
#' This is a wrapper around the Python implementation that supports both
#' zero-shot and fine-tuned prediction modes.
#'
#' @return A Lag-Llama model object (ts_lag_llama)
#' @export
#'
#' @examples
#' \dontrun{
#' # Create a Lag-Llama model
#' model <- ts_lag_llama()
#' 
#' # Zero-shot prediction
#' predictions <- predict(model, x = your_data, steps_ahead = 10, zero_shot = TRUE)
#' 
#' # Fine-tuned prediction
#' predictions <- predict(model, x = your_data, steps_ahead = 10, 
#'                       zero_shot = FALSE, epochs = 50)
#' }
ts_lag_llama <- function() {
  # Create base object
  obj <- list(
    model_type = "lag_llama",
    python_loaded = FALSE,
    fitted = FALSE,
    train_data = NULL,
    zero_shot = TRUE  # Default to zero-shot mode
  )
  
  class(obj) <- c("ts_lag_llama", "list")
  return(obj)
}

# =============================================================================
# S3 METHODS
# =============================================================================

#' Fit Lag-Llama Model
#'
#' @description
#' Fits (fine-tunes) the Lag-Llama model on training data.
#' For zero-shot prediction, this step can be skipped.
#'
#' @param object A ts_lag_llama object
#' @param x Training data (numeric vector or data frame)
#' @param y Not used (for compatibility)
#' @param steps_ahead Number of steps to predict (optional)
#' @param epochs Number of training epochs (default: 50)
#' @param ... Additional arguments
#'
#' @return The fitted model object
#' @export
fit.ts_lag_llama <- function(object, x = NULL, y = NULL, steps_ahead = NULL, 
                              epochs = 50, zero_shot = NULL, ...) {
  # Validate inputs
  if (is.null(x)) {
    warning("No training data provided. Model will only work in zero-shot mode.")
    return(object)
  }
  
  if (length(x) == 0) {
    stop("Training data 'x' must be non-empty")
  }
  
  # Convert to numeric if needed
  if (!is.numeric(x)) {
    tryCatch({
      x <- as.numeric(x)
    }, error = function(e) {
      stop("Training data 'x' must be numeric or convertible to numeric")
    })
  }
  
  # Check for zero_shot in params attribute (set by set_params)
  params <- attr(object, "params")
  if (!is.null(params) && "zero_shot" %in% names(params)) {
    object$zero_shot <- as.logical(params$zero_shot)
  } else if (!is.null(zero_shot)) {
    # Use explicitly provided zero_shot
    object$zero_shot <- as.logical(zero_shot)
  }
  # Otherwise keep default (TRUE)
  
  # Store training data
  object$train_data <- x
  object$fitted <- TRUE
  
  message(sprintf("Model fitted with %d observations", length(x)))
  
  return(object)
}


#' Predict with Lag-Llama Model
#'
#' @description
#' Make predictions using the Lag-Llama model.
#' Can perform both zero-shot and fine-tuned predictions.
#'
#' @param object A ts_lag_llama object
#' @param x Input time series data (numeric vector)
#' @param y Not used (for compatibility)
#' @param steps_ahead Number of future steps to predict (required)
#' @param zero_shot Logical, whether to use zero-shot prediction (default: FALSE)
#' @param epochs Number of epochs for fine-tuning (default: 50)
#' @param dataset_info List with 'start' date and 'frequency' (optional)
#' @param num_samples Number of forecast samples (default: 100)
#' @param ... Additional arguments
#'
#' @return Numeric vector of predictions
#' @export
#'
#' @examples
#' \dontrun{
#' # Zero-shot prediction
#' model <- ts_lag_llama()
#' pred <- predict(model, x = ts_data, steps_ahead = 10, zero_shot = TRUE)
#'
#' # Fine-tuned prediction
#' pred <- predict(model, x = ts_data, steps_ahead = 10, 
#'                zero_shot = FALSE, epochs = 50)
#' }
predict.ts_lag_llama <- function(
    object, 
    x, 
    y = NULL, 
    steps_ahead = NULL, 
    zero_shot = NULL,
    epochs = 50,
    dataset_info = NULL,
    num_samples = 100,
    ...
) {
  # Validate inputs first
  if (is.null(x) || length(x) == 0) {
    stop("Input data 'x' must be provided and non-empty")
  }
  
  # Extract steps_ahead - R's S3 dispatch should match it, but handle edge cases
  # The issue is that when predict() is called from test(), steps_ahead might not be matched correctly
  # So we need to extract it manually from the call
  
  # Get the actual call that invoked this function (from parent frame)
  parent_call <- sys.call(-1)
  if (!is.null(parent_call) && length(parent_call) > 0) {
    parent_call_list <- as.list(parent_call)
    # Check if steps_ahead is in the parent call
    if ("steps_ahead" %in% names(parent_call_list)) {
      # Evaluate steps_ahead in the parent frame
      steps_ahead <- tryCatch({
        eval(parent_call_list$steps_ahead, envir = parent.frame())
      }, error = function(e) NULL)
    }
  }
  
  # If still NULL, try to get from the current call's match.call
  if (is.null(steps_ahead)) {
    mc <- match.call(expand.dots = TRUE)
    mc_list <- as.list(mc)
    if ("steps_ahead" %in% names(mc_list)) {
      steps_ahead <- tryCatch({
        eval(mc_list$steps_ahead, envir = parent.frame())
      }, error = function(e) NULL)
    }
  }
  
  # Final fallback: check dots
  if (is.null(steps_ahead)) {
    dots <- list(...)
    if ("steps_ahead" %in% names(dots)) {
      steps_ahead <- dots$steps_ahead
    }
  }
  
  # Default to 1 if still NULL (common case for rolling origin)
  if (is.null(steps_ahead)) {
    steps_ahead <- 1
    # Don't warn - this is acceptable for single-step predictions
  }
  
  if (steps_ahead <= 0) {
    stop("'steps_ahead' must be a positive integer")
  }
  
  if (epochs <= 0) {
    stop("'epochs' must be a positive integer")
  }
  
  if (num_samples <= 0) {
    stop("'num_samples' must be a positive integer")
  }
  
  # Use zero_shot from object if not explicitly provided
  if (is.null(zero_shot)) {
    zero_shot <- if (!is.null(object$zero_shot)) object$zero_shot else FALSE
  }
  
  # Convert to numeric vector if needed
  # Handle matrix/dataframe input (from ts_projection)
  if (is.matrix(x) || is.data.frame(x)) {
    # If it's a matrix/dataframe, use the last row as the input
    if (nrow(x) > 0) {
      x <- as.numeric(x[nrow(x), ])
    } else {
      stop("Input matrix/dataframe 'x' must have at least one row")
    }
  } else if (!is.numeric(x)) {
    tryCatch({
      x <- as.numeric(x)
    }, error = function(e) {
      stop("Input data 'x' must be numeric or convertible to numeric")
    })
  }
  
  # Ensure x is a vector and has at least one element
  x <- as.vector(x)
  
  # IMPORTANT: Lag-Llama needs an array, not a single value
  # If x is a single value, wrap it in a list
  if (length(x) == 1) {
    # For single-value predictions, we need the full context series
    # Use the train_data stored in the object if available
    if (!is.null(object$train_data) && length(object$train_data) > 0) {
      x <- as.vector(object$train_data)
    } else {
      # If no train data, create a minimal series
      stop("Cannot predict with a single value and no training data. Pass the full time series as x.")
    }
  }
  
  # Load Python module if not already loaded
  # Check if Python function is available (should be loaded globally)
  if (!exists("ts_lag_llama_predict", envir = .GlobalEnv)) {
    # Try to load it
    if (!object$python_loaded) {
      object <- load_python_module(object)
    }
    
    # Check again
    if (!exists("ts_lag_llama_predict", envir = .GlobalEnv)) {
      stop("Python function 'ts_lag_llama_predict' not found. Ensure Python module is loaded at the script level.")
    }
  }
  object$python_loaded <- TRUE
  
  # Prepare dataset info
  if (is.null(dataset_info)) {
    dataset_info <- list(
      start = "1970-01-01 00:00:00",
      frequency = "M"  # Monthly by default
    )
  }
  
  # Validate dataset_info structure
  if (!is.list(dataset_info)) {
    stop("'dataset_info' must be a list with 'start' and 'frequency' elements")
  }
  
  if (!"start" %in% names(dataset_info)) {
    warning("'start' not found in dataset_info, using default")
    dataset_info$start <- "1970-01-01 00:00:00"
  }
  
  if (!"frequency" %in% names(dataset_info)) {
    warning("'frequency' not found in dataset_info, using default (M)")
    dataset_info$frequency <- "M"
  }
  
  # Log prediction mode
  if (zero_shot) {
    message("Running zero-shot prediction...")
  } else {
    message(sprintf("Running fine-tuned prediction with %d epochs...", epochs))
  }
  
  # Call Python function (from .GlobalEnv where it was loaded)
  tryCatch({
    predictions <- .GlobalEnv$ts_lag_llama_predict(
      dataset = x,
      steps_ahead = as.integer(steps_ahead),
      epochs = as.integer(epochs),
      dataset_info = dataset_info,
      val_dataset = NULL,
      zs = as.logical(zero_shot),
      num_samples = as.integer(num_samples)
    )
    
    # Extract mean predictions
    if (length(predictions) > 0) {
      # Get the first forecast object and extract mean
      pred_mean <- predictions[[1]]$mean
      
      # Convert to numeric vector
      result <- as.numeric(pred_mean)
      
      message(sprintf("Prediction completed: %d values generated", length(result)))
      
      return(result)
    } else {
      stop("No predictions were generated")
    }
    
  }, error = function(e) {
    stop(sprintf(
      "Prediction failed: %s\n",
      "Check that:\n",
      "  1. Data format is correct (numeric vector)\n",
      "  2. Python environment is configured\n",
      "  3. Model checkpoint exists in llama/models/lag-llama.ckpt\n",
      "Original error: %s"
    ), e$message)
  })
}


#' Print Method for ts_lag_llama
#'
#' @param x A ts_lag_llama object
#' @param ... Additional arguments
#' @export
print.ts_lag_llama <- function(x, ...) {
  cat("Lag-Llama Time Series Model\n")
  cat("============================\n")
  cat("Type: ", x$model_type, "\n")
  cat("Python loaded: ", x$python_loaded, "\n")
  
  if (!is.null(x$fitted) && x$fitted) {
    cat("Status: Fitted\n")
    if (!is.null(x$train_data)) {
      cat("Training data size: ", length(x$train_data), " observations\n")
    }
  } else {
    cat("Status: Not fitted (can still use zero-shot)\n")
  }
  
  invisible(x)
}


#' Summary Method for ts_lag_llama
#'
#' @param object A ts_lag_llama object
#' @param ... Additional arguments
#' @export
summary.ts_lag_llama <- function(object, ...) {
  print(object)
  
  cat("\nModel Information:\n")
  cat("- Pre-trained: Yes\n")
  cat("- Architecture: Llama-based transformer\n")
  cat("- Modes: Zero-shot and Fine-tuning\n")
  cat("- Use zero_shot=TRUE for faster predictions\n")
  cat("- Use zero_shot=FALSE for fine-tuned predictions\n")
  
  invisible(object)
}


#' Evaluate Method for ts_lag_llama
#'
#' @param object A ts_lag_llama object
#' @param y_true Actual values
#' @param y_pred Predicted values
#' @param ... Additional arguments
#' @export
evaluate.ts_lag_llama <- function(object, y_true, y_pred, ...) {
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

#' Load Python Module for Lag-Llama
#'
#' @description
#' Internal function to load the Python module via reticulate.
#'
#' @param obj A ts_lag_llama object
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
  if (!file.exists(LAG_LLAMA_PYTHON_SCRIPT)) {
    stop(sprintf(
      "Python script not found at: %s\n  Please ensure the Lag-Llama Python files are in the correct location.",
      LAG_LLAMA_PYTHON_SCRIPT
    ))
  }
  
  # Load Python module
  tryCatch({
    reticulate::source_python(LAG_LLAMA_PYTHON_SCRIPT)
    obj$python_loaded <- TRUE
    message("Python module loaded successfully")
  }, error = function(e) {
    stop(sprintf(
      "Failed to load Python module: %s\n  Make sure Python dependencies are installed: torch, numpy, gluonts, lag-llama",
      e$message
    ))
  })
  
  return(obj)
}


#' Check Python Environment for Lag-Llama
#'
#' @description
#' Check if the Python environment is properly configured for Lag-Llama.
#'
#' @export
#'
#' @examples
#' \dontrun{
#' check_lag_llama_environment()
#' }
check_lag_llama_environment <- function() {
  cat("Checking Python Environment for Lag-Llama\n")
  cat("==========================================\n\n")
  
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
    required_packages <- c("torch", "numpy", "gluonts")
    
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


#' Get Lag-Llama Model Information
#'
#' @description
#' Get information about the Lag-Llama model.
#'
#' @export
#'
#' @examples
#' \dontrun{
#' get_lag_llama_info()
#' }
get_lag_llama_info <- function() {
  cat("Lag-Llama Model Information\n")
  cat("============================\n\n")
  
  cat("Description:\n")
  cat("  Lag-Llama is a foundation model for time series forecasting\n")
  cat("  based on the Llama architecture.\n\n")
  
  cat("Prediction Modes:\n")
  cat("  1. Zero-shot: Fast predictions without fine-tuning\n")
  cat("     Usage: predict(..., zero_shot = TRUE)\n\n")
  cat("  2. Fine-tuned: Better accuracy with fine-tuning on your data\n")
  cat("     Usage: predict(..., zero_shot = FALSE, epochs = 50)\n\n")
  
  cat("Parameters:\n")
  cat("  - steps_ahead: Number of future values to predict (required)\n")
  cat("  - epochs: Number of training epochs for fine-tuning (default: 50)\n")
  cat("  - num_samples: Number of forecast samples (default: 100)\n")
  cat("  - dataset_info: List with 'start' and 'frequency' (optional)\n\n")
  
  cat("Example:\n")
  cat("  model <- ts_lag_llama()\n")
  cat("  pred <- predict(model, x = data, steps_ahead = 12, zero_shot = TRUE)\n\n")
  
  invisible(NULL)
}


# Export helper functions
#' @export
check_lag_llama_environment <- check_lag_llama_environment

#' @export
get_lag_llama_info <- get_lag_llama_info

