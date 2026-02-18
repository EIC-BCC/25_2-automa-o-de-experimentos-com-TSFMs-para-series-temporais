set.seed(42)

make_sin_ts <- function(n = 400,
                        period1 = 50,      # primary season length
                        amp1 = 1,          # primary amplitude
                        period2 = NULL,    # optional second season (e.g., 7)
                        amp2 = 0.3,        # second amplitude
                        trend_slope = 0.002,
                        trend_intercept = 0,
                        noise_sd = 0.1) {
  t <- seq_len(n)
  
  # components
  trend <- trend_intercept + trend_slope * t
  season1 <- amp1 * sin(2 * pi * t / period1)
  season2 <- if (!is.null(period2)) amp2 * sin(2 * pi * t / period2) else 0
  noise <- rnorm(n, 0, noise_sd)
  
  y <- trend + season1 + season2 + noise
  
  data.frame(
    t = t,
    y = y,
    trend = trend,
    season1 = season1,
    season2 = if (is.null(period2)) NA_real_ else season2,
    noise = noise
  )
}

# --- Generate: linear trend + strong seasonal + weekly sub-seasonal ---
sin_data <- make_sin_ts(
  n = 500,
  period1 = 60,     # e.g., "monthly-ish" cycle in an index scale
  amp1 = 1.1,
  period2 = 7,      # shorter weekly-ish cycle
  amp2 = 0.35,
  trend_slope = 0.003,
  noise_sd = 0.12
)

# Quick look
plot(sin_data$t, sin_data$y, type = "l", lwd = 2,
     main = "Synthetic TS with Trend + Two Seasonalities",
     xlab = "t (index)", ylab = "y")

# If you prefer real dates (e.g., daily) just add:
# start_date <- as.Date("2023-01-01")
# sin_data$date <- start_date + (sin_data$t - 1)
# head(sin_data)