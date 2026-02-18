# Set RETICULATE_PYTHON to the correct Python executable for both Windows and Unix-based OS
venv_dir <- file.path(getwd(), ".venv")
if (.Platform$OS.type == "windows") {
  py_path <- file.path(venv_dir, "Scripts", "python.exe")
} else {
  py_path <- file.path(venv_dir, "bin", "python")
}

Sys.setenv(RETICULATE_PYTHON = py_path)
library('daltoolbox')
library('tspredit')

data_gen <- paste(getwd(), "llama/src/integrations/generate_data.R", sep="/")
source(data_gen)

# python_src = system.file("ts_lag_llama.py", package = "daltoolbox")
python_src = paste(getwd(), "llama/src/integrations/ts_lag_llama.py", sep="/")

ts_lag_llama <- function() {
  obj <- ts_reg()
  
  class(obj) <- append("ts_lag_llama", class(obj))
  return(obj)
}


#' @export
fit.ts_lag_llama <- function(object, x=NULL, y = NULL, steps_ahead = NULL, ...) {
  return(object)
}


#' @export
predict.ts_lag_llama <- function(object, x, y = NULL, steps_ahead = NULL, zero_shot=FALSE, ...) {
  if (!exists("ts_lag_llama_predict")) {
    reticulate::source_python(python_src)
  }
  
  #zero_shot <- as.logical(zero_shot)
  
  predictions <- ts_lag_llama_predict(dataset=x, steps_ahead=steps_ahead, zs=zero_shot)
  return(predictions)
}

sin_data <- make_sin_ts(
  n = 500,
  period1 = 60,     # e.g., "monthly-ish" cycle in an index scale
  amp1 = 1.1,
  period2 = 7,      # shorter weekly-ish cycle
  amp2 = 0.35,
  trend_slope = 0.003,
  noise_sd = 0.12
)

ts <- ts_data(sin_data$y, 0)

samp <- ts_sample(ts, test_size = 1)
io_train <- ts_projection(samp$train)$output
io_test <- ts_projection(samp$test)$output

model <- ts_lag_llama()

# print(io_train)

prediction <- predict(model, io_train, steps_ahead=1, zero_shot=TRUE)

print("Prediction:")
print(prediction[[1]]$mean)
print("Expected:")
print(io_test)
# prediction <- as.vector(prediction)
#print(io_test)

