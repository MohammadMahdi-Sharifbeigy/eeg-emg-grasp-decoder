# Figure 5: how much of the accuracy is task timing? Cue and event timing models versus the decoder, and the trial swap.
source("paper/eeg_decoder/figures/theme.R")
TR <- c("Cue timing", "Decoder", "Event timing")
tk <- tidy("tracks") |> pivot_longer(c(decoder, cue, event), names_to = "model", values_to = "cc") |>
  mutate(model = factor(recode(model, decoder = "Decoder", cue = "Cue timing", event = "Event timing"), TR),
         subject = subj_order(subject))
cnn <- tidy("published") |> filter(model == "CNN-LSTM") |> group_by(subject) |> summarise(cc = mean(cc), .groups = "drop") |>
  mutate(subject = subj_order(subject))

panel <- function(proto, tag, ttl, ylab = TRUE) {
  d <- tk |> filter(protocol == proto)
  g <- ggplot(d, aes(model, cc, group = subject)) +
    geom_line(colour = "grey80", linewidth = 0.25) +
    geom_point(aes(colour = model), size = 1.1) +
    stat_summary(aes(group = 1), fun = mean, geom = "point", shape = 95, size = 6, colour = "black") +
    scale_colour_manual(values = COL[TR], guide = "none") +
    scale_y_continuous(limits = c(0.4, 1), breaks = seq(0.4, 1, 0.2)) +
    labs(x = NULL, y = if (ylab) "Correlation (mean over muscles)" else NULL, tag = tag, subtitle = ttl) +
    theme(plot.subtitle = element_text(size = 6.5, colour = "grey30"), axis.text.x = element_text(size = 6))
  if (proto == "published")
    g <- g + geom_hline(data = cnn, aes(yintercept = mean(cc)), linewidth = 0.4, linetype = "dashed", colour = COL[["CNN-LSTM"]]) +
      annotate("text", x = 1.5, y = mean(cnn$cc) - 0.035, label = "CNN-LSTM (published)", size = 2, colour = COL[["CNN-LSTM"]])
  g
}
pA <- panel("whole", "A", "Whole series held out")
pB <- panel("published", "B", "Published protocol", ylab = FALSE)

sw <- tidy("swap") |> group_by(subject) |> summarise(true = mean(r_true), swap = mean(r_swap), .groups = "drop") |>
  mutate(subject = subj_order(subject)) |> pivot_longer(c(true, swap), names_to = "k", values_to = "r") |>
  mutate(k = factor(k, c("true", "swap"), c("Own EEG", "Time-warped EEG\nof another trial")))
kept <- 100 * mean(sw$r[sw$k != "Own EEG"]) / mean(sw$r[sw$k == "Own EEG"])
pC <- ggplot(sw, aes(k, r, group = subject)) +
  geom_line(colour = "grey80", linewidth = 0.25) +
  geom_point(aes(colour = k), size = 1.1) +
  stat_summary(aes(group = 1), fun = mean, geom = "point", shape = 95, size = 6, colour = "black") +
  annotate("text", x = 1.5, y = 0.93, label = sprintf("%.0f%% kept", kept), size = 2.2) +
  scale_colour_manual(values = c("#0072B2", "#56B4E9"), guide = "none") +
  scale_y_continuous(limits = c(0.4, 1), breaks = seq(0.4, 1, 0.2)) +
  labs(x = NULL, y = NULL, tag = "C", subtitle = "Trial swap, whole series") +
  theme(plot.subtitle = element_text(size = 6.5, colour = "grey30"), axis.text.x = element_text(size = 6))

save_fig(pA + pB + pC + plot_layout(widths = c(1, 1, 0.8)), "fig5_tracks", 174, 75)
