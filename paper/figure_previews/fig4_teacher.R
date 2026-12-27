# Figure 4 preview: kinematics as a training teacher adds nothing to the EEG-only network.
source("paper/figure_previews/theme.R")
SCALE_COL <- c("0" = "grey55", "0.05" = "#9ECAE1", "0.1" = "#4292C6", "0.3" = "#08306B")

# --- A: test accuracy per participant -----------------------------------------------------------
sm <- rd("results", "v3", "step8_verdict", "student_means.csv") |>
  mutate(scale = factor(format(scale, drop0trailing = TRUE), names(SCALE_COL)))
gain <- sm |> select(subject, scale, student_r) |>
  group_by(subject) |> mutate(d = student_r - student_r[scale == "0"]) |> ungroup()
pA <- ggplot(sm, aes(scale, student_r)) +
  geom_line(aes(group = subject), colour = "grey80", linewidth = 0.25) +
  geom_point(aes(colour = scale), size = 0.9, alpha = 0.85) +
  stat_summary(fun.data = mean_se, geom = "errorbar", width = 0.15, linewidth = 0.4) +
  stat_summary(fun = mean, geom = "point", shape = 21, size = 2.1, fill = "white", stroke = 0.6) +
  scale_colour_manual(values = SCALE_COL, guide = "none") +
  scale_x_discrete(labels = c("0" = "0\n(no teacher)", "0.05" = "0.05", "0.1" = "0.1", "0.3" = "0.3")) +
  labs(x = "Teacher weight (scale)", y = "Pearson r, test series (EEG only)", tag = "A")

pA2 <- ggplot(gain |> filter(scale != "0"), aes(scale, d)) +
  geom_hline(yintercept = 0, linewidth = 0.3, colour = "grey40") +
  geom_point(aes(colour = scale), size = 0.9, alpha = 0.85,
             position = position_jitter(width = 0.1, height = 0, seed = 4)) +
  stat_summary(fun.data = mean_se, geom = "errorbar", width = 0.15, linewidth = 0.4) +
  stat_summary(fun = mean, geom = "point", shape = 21, size = 2.1, fill = "white", stroke = 0.6) +
  scale_colour_manual(values = SCALE_COL, guide = "none") +
  labs(x = "Teacher weight", y = expression(Delta*r~"vs no teacher"), tag = "B")

# --- C: the teacher was active during training ------------------------------------------------
files <- Sys.glob(file.path(ROOT, "outputs", "checkpoints_v3", "Eguided_g*", "s*", "P*", "metrics.csv"))
hist <- bind_rows(lapply(files, function(f) {
  read_csv(f, show_col_types = FALSE) |>
    mutate(scale = sub(".*Eguided_g([0-9.]+).*", "\\1", f))
})) |> group_by(scale, epoch) |>
  summarise(w = mean(w), share = mean(grad_share), n = n(), .groups = "drop") |>
  filter(n >= 18) |> mutate(scale = factor(scale, names(SCALE_COL)))
pC <- ggplot(hist, aes(epoch, share, colour = scale)) +
  annotate("rect", xmin = 40, xmax = 60, ymin = -Inf, ymax = Inf, fill = "grey93") +
  annotate("text", x = 50, y = Inf, label = "fade-out", vjust = 1.4, size = 2.1, colour = "grey35") +
  geom_line(linewidth = 0.5) +
  scale_colour_manual(values = SCALE_COL[-1], labels = paste("scale", names(SCALE_COL)[-1])) +
  coord_cartesian(xlim = c(0, 80)) +
  labs(x = "Epoch", y = "Teacher share of the gradient", tag = "C") +
  theme(legend.position = "inside", legend.position.inside = c(0.99, 0.99), legend.justification = c(1, 1))

fig <- pA + pA2 + pC + plot_layout(widths = c(1, 0.8, 1.2))
save_fig(fig, "fig4_teacher", 174, 58)
