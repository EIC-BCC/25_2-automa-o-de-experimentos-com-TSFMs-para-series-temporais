source("ts_chronos.R")

# loading DAL
library("daltoolbox")
library("harbinger")
library(ggplot2)


# Series for studying
#data(sin_data)
#dataframe <- data.frame(
#  x = seq_len(nrow(sin_data)),
#  y = sin_data$y
#)

#data(har_examples)
#dataset <- har_examples$example4
#dataframe <- data.frame(
#  x = seq_len(nrow(dataset)),
#  y = dataset$serie
#)

#fernandos example
#data(sin_data)
#ts <- ts_data(sin_data$y, 0)

#our test
df = read.csv("https://raw.githubusercontent.com/AileenNielsen/TimeSeriesAnalysisWithPython/master/data/AirPassengers.csv")
ts <- ts_data(df$X.Passengers, 0)
ts_head(ts, 0)


# Data windowing
#sw_size <- 10
#ts <- ts_data(dataframe$y, sw_size)

# Data sampling
#samp <- ts_sample(ts, test_size = 70)
#io_train <- ts_projection(samp$train)
#io_test <- ts_projection(samp$test)

# ARIMA training
#model <- ts_arima()
#model <- fit(model, x=io_train$input)

# Chronos training
model <- ts_chronos()
model <- fit(model, ts)

# Evaluation of adjustment
#adjust <- predict(model, x=io_train$input, steps_ahead=20)
#adjust <- as.vector(adjust)
#output <- as.vector(io_train$output)
#output <- output[1:20]
#v_adjust <- evaluate(model, output, adjust)
#ev_adjust$mse

# Prediction of test
prediction <- predict(model, x=ts, steps_ahead=64)
prediction <- as.vector(prediction)
output <- as.vector(ts)
#output <- output[1:64]
#ev_test <- evaluate(model, output, prediction)
#ev_test

# Plot results
#yvalues <- c(io_train$output, io_test$output)
#plot_ts_pred(y=ts, yadj=adjust, ypre=prediction) + theme(text = element_text(size=16))

ggplot() +
  geom_line(aes(x = seq_along(output), y = output), color = "black") +
  geom_line(aes(x = seq_along(prediction), y = prediction), color = "blue") +  
  labs(x = "Observações", y = "Valor", title = "Previsão da Série Temporal") +
  theme_minimal() +
  theme(text = element_text(size=16))
