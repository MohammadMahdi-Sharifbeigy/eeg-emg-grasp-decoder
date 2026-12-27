# Prediction figure preview (triptych successor): traces of one test stretch + lift-locked averages over all test lifts.
# Usage: Rscript fig_predictions.R A|B   (style)
args <- commandArgs(trailingOnly = TRUE); STYLE <- if (length(args)) args[1] else "A"
if (STYLE == "B") source("paper/figure_previews/style_b.R") else source("paper/figure_previews/theme.R")
PAL <- if (STYLE == "B") COLB else COL
P <- 1; LEN <- 20

tr <- bind_rows(lapply(c(4, 5), function(s)
  rd("paper", "results", "traces", sprintf("P%d_S%02d_traces.csv", P, s)) |> mutate(series = s)))
ev <- bind_rows(lapply(c(4, 5), function(s)
  rd("paper", "results", "traces", sprintf("P%d_S%02d_events.csv", P, s)) |> mutate(series = s)))
# one scale per muscle: 95th percentile of the recorded envelope over both test series
tr <- tr |> group_by(muscle) |> mutate(sc = quantile(actual, 0.95)) |>
  mutate(across(c(actual, K, E, F), ~ .x / sc)) |> ungroup() |>
  mutate(muscle = factor(muscle, MUSCLES))
lines_col <- c(Recorded = "grey35", Kinematics = PAL[["K"]], `EEG only` = PAL[["E"]], Fused = PAL[["fused"]])

# --- A: one stretch, chosen by rule: the 20 s stretch whose EEG-only r (mean over muscles) is the median
cand <- tr |> mutate(t0 = floor(t / 5) * 5) |> distinct(series, t0) |>
  filter(t0 + LEN <= max(tr$t))
score <- function(s0, t0) tr |> filter(series == s0, t >= t0, t < t0 + LEN) |> group_by(muscle) |>
  summarise(r = cor(actual, E), .groups = "drop") |> pull(r) |> mean()
n_lifts <- function(s0, t0) sum(ev$series == s0 & ev$event == "lift_off" & ev$t >= t0 + 1 & ev$t < t0 + LEN - 3)
cand <- cand[mapply(n_lifts, cand$series, cand$t0) >= 2, ]        # at least two complete lifts in the stretch
cand$rE <- mapply(score, cand$series, cand$t0)
pick <- cand |> filter(!is.na(rE)) |> arrange(abs(rE - median(rE, na.rm = TRUE))) |> slice(1)
SER <- pick$series; T0 <- pick$t0
message(sprintf("stretch: series %d, %d-%d s, mean EEG-only r %.2f (median over %d stretches)", SER, T0, T0 + LEN,
                pick$rE, sum(!is.na(cand$rE))))
# --- --------------------------------------------------------------------------
st <- tr |> filter(series == SER, t >= T0, t < T0 + LEN)
long <- st |> select(t, muscle, Kinematics = K, `EEG only` = E, Fused = F) |>
  pivot_longer(-c(t, muscle), names_to = "out", values_to = "y") |>
  mutate(out = factor(out, names(lines_col)[-1]))
holds <- st |> filter(muscle == "AD") |> mutate(run = cumsum(hold != lag(hold, default = FALSE))) |>
  filter(hold) |> group_by(run) |> summarise(x0 = min(t), x1 = max(t))
evs <- ev |> filter(series == SER, t >= T0, t < T0 + LEN, event %in% c("led_on", "first_touch", "lift_off", "replace"))
rlab <- st |> group_by(muscle) |>
  summarise(lab = sprintf("r  K %.2f   E %.2f", cor(actual, K), cor(actual, E)), .groups = "drop")
pA <- ggplot(st, aes(t)) +
  geom_rect(data = holds, aes(xmin = x0, xmax = x1, ymin = -Inf, ymax = Inf), inherit.aes = FALSE,
            fill = if (STYLE == "B") "white" else "#FFF4D6") +
  geom_vline(data = evs, aes(xintercept = t, linetype = event), linewidth = 0.25, colour = "grey55") +
  geom_area(aes(y = actual), fill = "grey80", colour = "grey35", linewidth = 0.25) +
  geom_line(data = long, aes(t, y, colour = out, linewidth = out)) +
  geom_text(data = rlab, aes(x = T0 + LEN, y = Inf, label = lab), hjust = 1, vjust = 1.3, size = 1.9,
            colour = "grey25") +
  facet_grid(muscle ~ ., switch = "y") +
  scale_colour_manual(values = lines_col[-1]) +
  scale_linewidth_manual(values = c(Kinematics = 0.45, `EEG only` = 0.45, Fused = 0.3), guide = "none") +
  scale_linetype_manual(breaks = c("led_on", "first_touch", "lift_off", "replace"),
                        values = c(led_on = "dotted", first_touch = "dashed", lift_off = "solid", replace = "dotdash"),
                        labels = c(led_on = "LED on", first_touch = "Touch", lift_off = "Lift-off", replace = "Replace")) +
  scale_x_continuous(expand = c(0, 0), breaks = seq(T0, T0 + LEN, 5), labels = function(x) x - T0) +
  scale_y_continuous(breaks = NULL) +
  labs(x = sprintf("Time (s), P%d test series %d from %d s", P, SER, T0), y = "Envelope (normalised per muscle)", tag = "A") +
  theme(strip.placement = "outside", strip.text.y.left = element_text(angle = 0, face = "bold"),
        panel.spacing = unit(2, "pt"), legend.position = "top", legend.box = "horizontal",
        legend.margin = margin(0, 0, -4, 0))

# --- B: lift-locked averages over all test lifts -----------------------------------------------
lo <- ev |> filter(event == "lift_off") |> select(series, lift, t_lo = t)
grid <- seq(-2, 4, by = 0.02)
locked <- tr |> select(series, t, muscle, actual, K, E) |>
  inner_join(lo, by = "series", relationship = "many-to-many") |>
  mutate(rel = round((t - t_lo) / 0.02) * 0.02) |> filter(rel >= -2, rel <= 4) |>
  pivot_longer(c(actual, K, E), names_to = "out", values_to = "y") |>
  group_by(out, muscle, rel) |> summarise(m = mean(y), se = sd(y) / sqrt(n()), n = n(), .groups = "drop") |>
  mutate(out = factor(out, c("actual", "K", "E"), c("Recorded", "Kinematics", "EEG only")))
pB <- ggplot(locked, aes(rel, m, colour = out, fill = out)) +
  geom_vline(xintercept = 0, linewidth = 0.25, colour = "grey55") +
  geom_ribbon(aes(ymin = m - se, ymax = m + se), alpha = 0.2, colour = NA) +
  geom_line(aes(linewidth = out)) +
  facet_grid(muscle ~ .) +
  scale_colour_manual(values = lines_col[1:3], aesthetics = c("colour", "fill"), guide = "none") +
  scale_linewidth_manual(values = c(Recorded = 0.55, Kinematics = 0.4, `EEG only` = 0.4), guide = "none") +
  scale_y_continuous(breaks = NULL) +
  labs(x = "Time from lift-off (s)", y = NULL, tag = "B",
       subtitle = sprintf("Mean ± SE over %d test lifts", nrow(lo))) +
  theme(strip.text.y = element_blank(), panel.spacing = unit(2, "pt"),
        plot.subtitle = element_text(size = 6.5, colour = "grey30", margin = margin(0, 0, 2, 0)))

fig <- pA + pB + plot_layout(widths = c(2.6, 1))
save_fig(fig, paste0("fig_predictions_style", STYLE), 174, 100)
