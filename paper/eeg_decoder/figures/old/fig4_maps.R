# Figure 4: where the decoder looks. A: gradient-weighted attention map at lift-off (group mean); B: beta
# desynchronisation at lift-off (reference); C: deletion check; D: per-participant agreement of A with B.
source("paper/eeg_decoder/figures/theme.R")
xy <- tidy("electrode_xy"); gm <- tidy("group_maps") |> left_join(xy, by = "name")

# scalp map by inverse-distance interpolation (power 2) inside the head circle
scalp <- function(df, value, low, high, mid = NULL, label, tag) {
  g <- expand.grid(x = seq(-1, 1, length.out = 120), y = seq(-1, 1, length.out = 120)) |> filter(x^2 + y^2 <= 1)
  g$z <- vapply(seq_len(nrow(g)), function(i) {
    d2 <- (df$x - g$x[i])^2 + (df$y - g$y[i])^2 + 1e-4
    sum(df[[value]] / d2) / sum(1 / d2)
  }, numeric(1))
  th <- seq(0, 2 * pi, length.out = 200)
  head <- data.frame(x = cos(th), y = sin(th))
  nose <- data.frame(x = c(-0.09, 0, 0.09), y = c(0.995, 1.12, 0.995))
  sc <- scale_fill_gradient(low = low, high = high, name = label,
                            guide = guide_colourbar(title.position = "top", title.hjust = 0.5, nbin = 50), breaks = scales::breaks_pretty(3))
  ggplot() + geom_raster(data = g, aes(x, y, fill = z)) + sc +
    geom_path(data = head, aes(x, y), linewidth = 0.4) + geom_path(data = nose, aes(x, y), linewidth = 0.4) +
    geom_point(data = df, aes(x, y), size = 0.5, colour = "grey20") +
    geom_text(data = df |> filter(name %in% c("C3", "Cz", "C4", "CP1", "CP2")), aes(x, y, label = name), size = 1.9,
              vjust = -0.9, colour = "black") +
    coord_fixed(xlim = c(-1.05, 1.05), ylim = c(-1.05, 1.15), expand = FALSE) +
    labs(tag = tag) +
    theme_void(base_size = 7) + theme(plot.tag = element_text(size = 9, face = "bold"), legend.position = "bottom",
                                       legend.key.height = unit(4, "pt"), legend.key.width = unit(20, "pt"),
                                       legend.title = element_text(size = 6.5), legend.text = element_text(size = 6))
}
pA <- scalp(gm, "grad", "white", COL[["Decoder"]], label = "Share of attention", tag = "A")
pB <- scalp(gm |> mutate(erd = erd), "erd", "white", "#2166AC", label = "Beta desynchronisation (%)", tag = "B")

# C: deletion check (fraction of tokens x electrodes removed -> mean change in prediction)
de <- tidy("deletion") |> pivot_longer(c(top, random), names_to = "kind", values_to = "d") |>
  mutate(series = case_when(kind == "random" ~ "Random", method == "grad" ~ "Gradient-weighted", TRUE ~ "Plain rollout")) |>
  group_by(p, fraction, series) |> summarise(d = mean(d), .groups = "drop")
SC <- c(`Gradient-weighted` = COL[["Decoder"]], `Plain rollout` = "#E69F00", Random = "grey50")
pC <- ggplot(de, aes(fraction * 100, d, colour = series)) +
  geom_line(aes(group = interaction(p, series)), linewidth = 0.2, alpha = 0.25) +
  stat_summary(fun = mean, geom = "line", linewidth = 0.7) +
  stat_summary(fun = mean, geom = "point", size = 1.2) +
  scale_colour_manual(values = SC) + scale_x_continuous(breaks = c(5, 10, 20, 40)) +
  labs(x = "Removed (% of tokens and electrodes)", y = "Change in prediction", tag = "C") +
  theme(legend.position = c(0.68, 0.62), legend.margin = margin(0, 0, 0, 0))

# D: agreement of the attention map with the beta map, per participant
rho <- tidy("c3_rho") |> mutate(subject = subj_order(subject))
pD <- ggplot(rho, aes(rho, reorder(subject, rho))) +
  geom_vline(xintercept = 0, linewidth = 0.3, colour = "grey60") +
  geom_point(colour = COL[["Decoder"]], size = 1.3) +
  geom_vline(xintercept = mean(rho$rho), linetype = "dashed", linewidth = 0.3, colour = COL[["Decoder"]]) +
  scale_y_discrete(labels = function(x) sub("P", "", x)) +
  labs(x = "Spearman rho with beta map", y = "Participant", tag = "D") +
  theme(panel.grid.major.y = element_blank())

save_fig(pA + pB + pC + pD + plot_layout(nrow = 1, widths = c(1, 1, 1.15, 1)), "fig4_maps", 174, 66)
