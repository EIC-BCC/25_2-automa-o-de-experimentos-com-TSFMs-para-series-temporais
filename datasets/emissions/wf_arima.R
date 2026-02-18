source("experiment.R")

dataset <- load("input/emissions.RData")
#dataset <- load("input/emissions-co2.RData")
dataset <- get("emissions")

for (j in (1:length(dataset))) {
  country <- names(dataset)[j]
  create_directories(country)
  filename <- sprintf("%s_%s", "arima", country)
  if (length(dataset[[j]]) == 61) #ch4 and n2o
    run_ml(x=dataset[[j]], filename=filename, base_model=ts_arima(), train_size=56, test_size=5)
  else #co2
    run_ml(x=dataset[[j]], filename=filename, base_model=ts_arima(), train_size=27, test_size=5)
}