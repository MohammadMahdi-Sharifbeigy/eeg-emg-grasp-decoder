# Figure 2 preview: task timing explains the EEG-only accuracy.
source("paper/figure_previews/theme.R")

# --- data -------------------------------------------------------------------------------------
v2 <- rd("results", "v2", "standard.csv")                                   # K, E, F per muscle
tim <- rd("results", "v3", "step2_timing_baselines", "timing_baselines.csv") |>
  filter(rate == 500, horizon_ms == 0)

per_muscle <- bind_rows(
  v2 |> filter(output %in% c("K", "E")) |> transmute(subject, muscle, r, model = output),
  tim |> filter(variant %in% c("cue", "events_causal", "phase")) |>
    transmute(subject, muscle, r, model = recode(variant, events_causal = "events"))
)
models <- c("cue", "events", "phase", "E", "K")
labels <- c(cue = "LED\ncue", events = "Past\nevents", phase = "All\nevents", E = "EEG\nonly", K = "Kine-\nmatics")
per_subj <- per_muscle |> group_by(subject, model) |> summarise(r = mean(r), .groups = "drop") |>
  mutate(model = factor(model, models))

# --- A: per participant -----------------------------------------------------------------------
pA <- ggplot(per_subj, aes(model, r)) +
  geom_line(aes(group = subject), colour = "grey80", linewidth = 0.25) +
  geom_point(aes(colour = model), size = 0.9, alpha = 0.8) +
  stat_summary(fun.data = mean_se, geom = "errorbar", width = 0.18, linewidth = 0.4) +
  stat_summary(fun = mean, geom = "point", shape = 21, size = 2.1, fill = "white", stroke = 0.6) +
  scale_colour_manual(values = c(cue = COL[["cue"]], events = COL[["events"]], phase = COL[["phase"]],
                                 E = COL[["E"]], K = COL[["K"]]), guide = "none") +
  scale_x_discrete(labels = labels) +
  scale_y_continuous(limits = c(0.4, 1), breaks = seq(0.4, 1, 0.1)) +
  annotate("text", x = 3.5, y = 0.42, label = "All events > EEG only in 12/12", size = 2.2, colour = "grey30") +
  labs(x = NULL, y = "Pearson r (test series)", tag = "A")

# --- B: per muscle ----------------------------------------------------------------------------
mus <- per_muscle |> filter(model %in% c("cue", "phase", "E", "K")) |>
  group_by(model, muscle) |> summarise(m = mean(r), se = sd(r) / sqrt(n()), .groups = "drop") |>
  mutate(muscle = factor(muscle, MUSCLES), model = factor(model, models))
pB <- ggplot(mus, aes(muscle, m, colour = model, group = model)) +
  geom_line(linewidth = 0.5) +
  geom_pointrange(aes(ymin = m - se, ymax = m + se), size = 0.15, linewidth = 0.35) +
  scale_colour_manual(values = c(cue = COL[["cue"]], phase = COL[["phase"]], E = COL[["E"]], K = COL[["K"]]),
                      labels = c(cue = "LED cue", phase = "All events", E = "EEG only", K = "Kinematics")) +
  scale_y_continuous(limits = c(0.4, 1), breaks = seq(0.4, 1, 0.1)) +
  labs(x = "Muscle", y = "Pearson r", tag = "B") +
  theme(legend.position = "inside", legend.position.inside = c(0.02, 0.02), legend.justification = c(0, 0))

# --- C: EEG of another trial ------------------------------------------------------------------
ps <- rd("results", "v3", "step7_evaluate_students", "phase_swap.csv") |> filter(condition == "E0")
sw <- rd("results", "v3", "step7_evaluate_students", "swap.csv") |> filter(condition == "E0")
swaps <- bind_rows(
  ps |> group_by(subject) |> summarise(own = mean(r_true), all_events = mean(r_swap)),
) |> left_join(sw |> group_by(subject) |> summarise(led_only = mean(r_swap)), by = "subject") |>
  pivot_longer(c(own, all_events, led_only), names_to = "eeg", values_to = "r") |>
  mutate(eeg = factor(eeg, c("own", "all_events", "led_only")))
ret <- swaps |> group_by(eeg) |> summarise(m = mean(r)) |> mutate(pct = m / m[eeg == "own"])
pC <- ggplot(swaps, aes(eeg, r)) +
  geom_line(aes(group = subject), colour = "grey80", linewidth = 0.25) +
  geom_point(colour = COL[["E"]], size = 0.9, alpha = 0.8) +
  stat_summary(fun.data = mean_se, geom = "errorbar", width = 0.18, linewidth = 0.4) +
  stat_summary(fun = mean, geom = "point", shape = 21, size = 2.1, fill = "white", stroke = 0.6) +
  geom_text(data = ret |> filter(eeg != "own"), aes(y = 0.92, label = percent(pct, 1)), size = 2.3) +
  scale_x_discrete(labels = c(own = "Own\ntrial", all_events = "Other,\nall events", led_only = "Other,\nLED only")) +
  scale_y_continuous(limits = c(0.3, 0.95), breaks = seq(0.3, 0.9, 0.1)) +
  labs(x = "EEG source", y = "Pearson r", tag = "C")

fig <- pA + pB + pC + plot_layout(widths = c(1.15, 1, 0.75))
save_fig(fig, "fig2_timing", 174, 62)
