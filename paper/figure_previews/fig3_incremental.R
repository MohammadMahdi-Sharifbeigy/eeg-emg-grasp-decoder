# Figure 3 preview: EEG adds nothing to kinematics (main evidence).
source("paper/figure_previews/theme.R")
DELTA <- 0.02
set.seed(42)

# --- A: offline fused output minus kinematic output ------------------------------------------
ver <- rd("results", "v2", "verdict.csv") |>
  mutate(sig = dF_p_swap <= 0.05, subject = factor(subject, paste0("P", 1:12)))
pA <- ggplot(ver, aes(x = "", y = dF_vaf_mean)) +
  geom_hline(yintercept = 0, linewidth = 0.3, colour = "grey40") +
  geom_point(aes(fill = sig), shape = 21, size = 1.6, stroke = 0.3, colour = "white",
             position = position_jitter(width = 0.12, height = 0, seed = 1)) +
  stat_summary(fun.data = mean_se, geom = "errorbar", width = 0.15, linewidth = 0.4) +
  stat_summary(fun = mean, geom = "point", shape = 21, size = 2.1, fill = "white", stroke = 0.6) +
  scale_fill_manual(values = c(`FALSE` = COL[["fused"]], `TRUE` = "black"),
                    labels = c(`FALSE` = "n.s.", `TRUE` = "p < 0.05"), guide = "none") +
  scale_y_continuous(limits = c(-0.5, 0.5)) +
  labs(x = "Offline", y = expression(VAF[fused] - VAF[K]~"(points)"), tag = "A")

# --- B: residual analysis --------------------------------------------------------------------
res <- rd("results", "v2", "residual.csv") |>
  group_by(subject, features) |> summarise(r = mean(r), null = mean(r_null_mean), .groups = "drop") |>
  mutate(features = factor(features, c("tokens", "bandpower"), c("EEG\ntokens", "Raw band\npower")))
pB <- ggplot(res, aes(features, r)) +
  geom_hline(yintercept = 0, linewidth = 0.3, colour = "grey40") +
  stat_summary(aes(y = null), fun = mean, geom = "crossbar", width = 0.5, linewidth = 0.25,
               colour = "grey55") +
  geom_point(colour = COL[["E"]], size = 0.9, alpha = 0.8,
             position = position_jitter(width = 0.1, height = 0, seed = 2)) +
  stat_summary(fun.data = mean_se, geom = "errorbar", width = 0.15, linewidth = 0.4) +
  stat_summary(fun = mean, geom = "point", shape = 21, size = 2.1, fill = "white", stroke = 0.6) +
  scale_y_continuous(limits = c(-0.1, 0.25)) +
  labs(x = NULL, y = "r (EEG prediction, K residual)", tag = "B")

# --- C: incremental test over horizons --------------------------------------------------------
bf <- rd("results", "v3", "step3_b_vs_f", "b_vs_f.csv")
all_seg <- bf |> filter(segment == "all")
boot_ci <- function(x, B = 10000) {
  m <- replicate(B, median(sample(x, replace = TRUE)))
  c(med = median(x), lo = unname(quantile(m, 0.05)), hi = unname(quantile(m, 0.95)))
}
eeg_ci <- all_seg |> filter(source == "eeg") |> group_by(horizon_ms) |>
  summarise(as.data.frame(t(boot_ci(eeg_skill))), .groups = "drop")
ctrl <- all_seg |> filter(source != "eeg") |> group_by(horizon_ms, source) |>
  summarise(med = median(eeg_skill), .groups = "drop") |>
  mutate(source = factor(source, c("phase_swap", "swap", "bandpower", "peripheral"),
                         c("Other trial, all events", "Other trial, LED", "Raw band power", "Peripheral channels")))
YL <- c(-0.08, 0.06)
pts <- all_seg |> filter(source == "eeg") |>
  mutate(out = eeg_skill < YL[1] | eeg_skill > YL[2], eeg_skill = pmin(pmax(eeg_skill, YL[1]), YL[2]))
hx <- c(0, 200, 500, 1000)
pC <- ggplot() +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = -DELTA, ymax = DELTA, fill = "grey93") +
  geom_hline(yintercept = c(0, DELTA), linewidth = c(0.3, 0.3), linetype = c("solid", "dashed"),
             colour = c("grey40", "grey30")) +
  geom_line(data = ctrl, aes(factor(horizon_ms), med, group = source, colour = source), linewidth = 0.35) +
  geom_point(data = pts, aes(factor(horizon_ms), eeg_skill, shape = out), colour = COL[["E"]], alpha = 0.4, size = 0.8,
             position = position_jitter(width = 0.08, height = 0, seed = 3)) +
  geom_errorbar(data = eeg_ci, aes(factor(horizon_ms), ymin = lo, ymax = hi), width = 0.12,
                colour = COL[["E"]], linewidth = 0.5) +
  geom_point(data = eeg_ci, aes(factor(horizon_ms), med), colour = COL[["E"]], size = 1.8) +
  geom_line(data = eeg_ci, aes(factor(horizon_ms), med, group = 1), colour = COL[["E"]], linewidth = 0.6) +
  annotate("text", x = 4.45, y = DELTA, label = "+Δ", hjust = 0, vjust = -0.3, size = 2.3) +
  scale_colour_manual(values = c("Other trial, all events" = COL[["phase_swap"]], "Other trial, LED" = COL[["swap"]],
                                 "Raw band power" = COL[["bandpower"]], "Peripheral channels" = COL[["peripheral"]])) +
  scale_shape_manual(values = c(`FALSE` = 16, `TRUE` = 6), guide = "none") +
  coord_cartesian(ylim = YL, xlim = c(1, 4.5), clip = "off") +
  labs(x = "Forecast horizon (ms)", y = "eeg_skill = 1 − MSE(F)/MSE(B)", tag = "C") +
  theme(legend.position = "inside", legend.position.inside = c(0.01, 0.99), legend.justification = c(0, 1),
        legend.key.width = unit(9, "pt"))

# --- D: per task phase ------------------------------------------------------------------------
seg_lab <- c(pre_move = "Pre-movement", reach = "Reach", load = "Load", hold = "Hold",
             release = "Release", other = "Rest", all = "All")
heat <- bf |> filter(source == "eeg") |> group_by(horizon_ms, segment) |>
  summarise(m = mean(eeg_skill), .groups = "drop") |>
  mutate(segment = factor(segment, rev(names(seg_lab)), rev(seg_lab)))
pD <- ggplot(heat, aes(factor(horizon_ms), segment, fill = m)) +
  geom_tile(colour = "white", linewidth = 0.4) +
  geom_text(aes(label = sprintf("%+.3f", m)), size = 2) +
  scale_fill_gradient2(low = "#B2182B", mid = "white", high = "#2166AC", midpoint = 0,
                       limits = c(-0.08, 0.08), oob = squish, name = "eeg_skill") +
  labs(x = "Forecast horizon (ms)", y = NULL, tag = "D") +
  theme(axis.line = element_blank(), axis.ticks = element_blank(), panel.grid.major.y = element_blank(),
        legend.position = "right", legend.title = element_text(size = 6.5),
        legend.key.height = unit(14, "pt"), legend.key.width = unit(5, "pt"))

# --- E: error relative to K ------------------------------------------------------------------
lad <- all_seg |> filter(source == "eeg") |>
  transmute(subject, horizon_ms, B = 100 * (mse_B / mse_K - 1), F = 100 * (mse_F / mse_K - 1)) |>
  pivot_longer(c(B, F), names_to = "cond", values_to = "pct") |>
  group_by(horizon_ms, cond) |> summarise(m = mean(pct), se = sd(pct) / sqrt(n()), .groups = "drop") |>
  mutate(cond = factor(cond, c("B", "F"), c("B = K + past events", "F = B + EEG")))
pE <- ggplot(lad, aes(factor(horizon_ms), m, colour = cond, group = cond)) +
  geom_hline(yintercept = 0, linewidth = 0.4, colour = COL[["K"]]) +
  geom_line(linewidth = 0.5, position = position_dodge(width = 0.25)) +
  geom_pointrange(aes(ymin = m - se, ymax = m + se), size = 0.18, linewidth = 0.35,
                  position = position_dodge(width = 0.25)) +
  annotate("text", x = 0.55, y = 0.4, label = "K", colour = COL[["K"]], size = 2.4, hjust = 0) +
  scale_colour_manual(values = c("B = K + past events" = COL[["B"]], "F = B + EEG" = COL[["F"]])) +
  labs(x = "Forecast horizon (ms)", y = "MSE change vs K (%)", tag = "E") +
  theme(legend.position = "inside", legend.position.inside = c(0.99, 0.99), legend.justification = c(1, 1))

top <- pA + pB + pC + plot_layout(widths = c(0.45, 0.8, 2.1))
bottom <- pD + pE + plot_layout(widths = c(1, 1.25))
fig <- top / bottom + plot_layout(heights = c(1, 0.95))
save_fig(fig, "fig3_incremental", 174, 118)
