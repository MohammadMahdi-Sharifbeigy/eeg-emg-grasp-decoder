# Figure 2 preview in style B (same data as fig2_timing.R).
source("paper/figure_previews/style_b.R")

v2 <- rd("results", "v2", "standard.csv")
tim <- rd("results", "v3", "step2_timing_baselines", "timing_baselines.csv") |> filter(rate == 500, horizon_ms == 0)
per_muscle <- bind_rows(
  v2 |> filter(output %in% c("K", "E")) |> transmute(subject, muscle, r, model = output),
  tim |> filter(variant %in% c("cue", "events_causal", "phase")) |>
    transmute(subject, muscle, r, model = recode(variant, events_causal = "events"))
)
lab <- c(cue = "LED cue only", events = "Past events (causal)", phase = "All events", E = "EEG only", K = "Kinematics")
per_subj <- per_muscle |> group_by(subject, model) |> summarise(r = mean(r), .groups = "drop") |>
  mutate(model = factor(model, rev(names(lab))))

# A: horizontal box + dots
pA <- ggplot(per_subj, aes(r, model)) +
  geom_boxplot(width = 0.55, outlier.shape = NA, linewidth = 0.3, colour = "grey30", fill = "white") +
  geom_point(aes(colour = model), size = 1.1, alpha = 0.9,
             position = position_jitter(height = 0.12, width = 0, seed = 7)) +
  scale_colour_manual(values = c(cue = COLB[["cue"]], events = COLB[["events"]], phase = COLB[["phase"]],
                                 E = COLB[["E"]], K = COLB[["K"]]), guide = "none") +
  scale_y_discrete(labels = lab) +
  scale_x_continuous(limits = c(0.45, 0.95), breaks = seq(0.5, 0.9, 0.1)) +
  labs(x = "Pearson r (test series)", y = NULL, tag = "A")

# B: per muscle, dot-and-line, facets off
mus <- per_muscle |> filter(model %in% c("cue", "phase", "E", "K")) |>
  group_by(model, muscle) |> summarise(m = mean(r), se = sd(r) / sqrt(n()), .groups = "drop") |>
  mutate(muscle = factor(muscle, MUSCLES), model = factor(model, c("K", "phase", "E", "cue")))
pB <- ggplot(mus, aes(muscle, m, colour = model, group = model)) +
  geom_ribbon(aes(ymin = m - se, ymax = m + se, fill = model), alpha = 0.18, colour = NA) +
  geom_line(linewidth = 0.7) + geom_point(size = 1.3) +
  scale_colour_manual(values = c(cue = COLB[["cue"]], phase = COLB[["phase"]], E = COLB[["E"]], K = COLB[["K"]]),
                      labels = lab, aesthetics = c("colour", "fill")) +
  scale_y_continuous(limits = c(0.4, 1), breaks = seq(0.4, 1, 0.1)) +
  labs(x = "Muscle", y = "Pearson r", tag = "B") +
  theme(legend.position = "bottom", legend.margin = margin(0, 0, 0, 0))

# C: retention as percent of own-trial accuracy
ps <- rd("results", "v3", "step7_evaluate_students", "phase_swap.csv") |> filter(condition == "E0")
sw <- rd("results", "v3", "step7_evaluate_students", "swap.csv") |> filter(condition == "E0")
ret <- ps |> group_by(subject) |> summarise(own = mean(r_true), all_events = mean(r_swap)) |>
  left_join(sw |> group_by(subject) |> summarise(led_only = mean(r_swap)), by = "subject") |>
  transmute(subject, `All events\naligned` = 100 * all_events / own, `LED only\naligned` = 100 * led_only / own) |>
  pivot_longer(-subject, names_to = "swap", values_to = "pct")
pC <- ggplot(ret, aes(swap, pct)) +
  stat_summary(fun = mean, geom = "col", width = 0.6, fill = COLB[["E"]], alpha = 0.25) +
  geom_point(colour = COLB[["E"]], size = 1, alpha = 0.9, position = position_jitter(width = 0.12, height = 0, seed = 8)) +
  geom_text(data = ret |> group_by(swap) |> summarise(m = mean(pct)), aes(swap, 103, label = paste0(round(m), "%")),
            vjust = -0.3, size = 2.4, fontface = "bold") +
  geom_hline(yintercept = 100, linetype = "dashed", linewidth = 0.3, colour = "grey40") +
  scale_y_continuous(limits = c(0, 110), breaks = c(0, 25, 50, 75, 100)) +
  labs(x = "EEG from another trial", y = "Accuracy kept (% of own-trial r)", tag = "C")

fig <- pA + pB + pC + plot_layout(widths = c(1.1, 1, 0.75))
save_fig(fig, "fig2_timing_styleB", 174, 62)
