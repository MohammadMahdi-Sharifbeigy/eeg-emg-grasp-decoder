# Figure 2: predictions of the decoder on held-out series (whole-series split, seed 0).
# A: one 20 s stretch chosen by a fixed rule; B: lift-off averages over all test lifts; C: r per participant and muscle.
source("paper/eeg_decoder/figures/theme.R")
LEN <- 20

files <- list.files(TRACES, pattern = "_traces\\.csv$")
read_tr <- function(f) {
  m <- regmatches(f, regexec("P(\\d+)_S(\\d+)_traces", f))[[1]]
  read_csv(file.path(TRACES, f), show_col_types = FALSE) |> mutate(p = as.integer(m[2]), series = as.integer(m[3]))
}
tr <- bind_rows(lapply(files, read_tr))
ev <- bind_rows(lapply(sub("_traces", "_events", files), function(f) {
  m <- regmatches(f, regexec("P(\\d+)_S(\\d+)_events", f))[[1]]
  read_csv(file.path(TRACES, f), show_col_types = FALSE) |> mutate(p = as.integer(m[2]), series = as.integer(m[3]))
}))

# --- stretch rule: 20 s, at least two complete lifts, mean-over-muscles r closest to the median of all such stretches
cand <- tr |> filter(muscle == "AD") |> mutate(t0 = floor(t / 5) * 5) |> distinct(p, series, t0) |>
  group_by(p, series) |> filter(t0 + LEN <= max(tr$t[tr$p == first(p) & tr$series == first(series)])) |> ungroup()
n_lifts <- function(pp, s, t0) sum(ev$p == pp & ev$series == s & ev$event == "lift_off" & ev$t >= t0 + 1 & ev$t < t0 + LEN - 3)
cand <- cand[mapply(n_lifts, cand$p, cand$series, cand$t0) >= 2, ]
score <- function(pp, s, t0) tr |> filter(p == pp, series == s, t >= t0, t < t0 + LEN) |> group_by(muscle) |>
  summarise(r = cor(actual, pred), .groups = "drop") |> pull(r) |> mean()
cand$r <- mapply(score, cand$p, cand$series, cand$t0)
pick <- cand |> filter(!is.na(r)) |> arrange(abs(r - median(r, na.rm = TRUE))) |> slice(1)
message(sprintf("stretch: P%d S%02d %d-%d s, r %.3f (median over %d stretches %.3f)", pick$p, pick$series, pick$t0,
                pick$t0 + LEN, pick$r, sum(!is.na(cand$r)), median(cand$r, na.rm = TRUE)))
P <- pick$p; SER <- pick$series; T0 <- pick$t0

st <- tr |> filter(p == P, series == SER, t >= T0, t < T0 + LEN) |>
  group_by(muscle) |> mutate(sc = quantile(actual, 0.95)) |> mutate(across(c(actual, pred), ~ .x / sc)) |> ungroup() |>
  mutate(muscle = factor(muscle, MUSCLES))
rlab <- st |> group_by(muscle) |> summarise(lab = sprintf("r = %.2f", cor(actual, pred)), .groups = "drop")
lifts <- ev |> filter(p == P, series == SER, event == "lift_off", t >= T0, t < T0 + LEN)
pA <- ggplot(st, aes(t)) +
  geom_vline(data = lifts, aes(xintercept = t), linewidth = 0.25, colour = "grey60", linetype = "dashed") +
  geom_area(aes(y = actual, fill = "Recorded"), alpha = 0.6) +
  geom_line(aes(y = pred, colour = "Decoder"), linewidth = 0.45) +
  geom_text(data = rlab, aes(x = T0 + LEN, y = Inf, label = lab), hjust = 1, vjust = 1.4, size = 2, colour = "grey25") +
  facet_grid(muscle ~ ., switch = "y") +
  scale_colour_manual(values = COL["Decoder"]) + scale_fill_manual(values = c(Recorded = "grey80")) +
  scale_x_continuous(expand = c(0, 0), breaks = seq(T0, T0 + LEN, 5), labels = function(x) x - T0) +
  scale_y_continuous(breaks = NULL) +
  labs(x = "Time (s); dashed lines: lift-off", y = "Envelope (scaled per muscle)", tag = "A") +
  theme(strip.placement = "outside", strip.text.y.left = element_text(angle = 0, face = "bold"),
        panel.spacing = unit(2, "pt"), legend.position = "top", legend.margin = margin(0, 0, -4, 0))

# --- B: lift-off averages over all test lifts of all participants (each lift scaled by its participant and muscle)
sc_all <- tr |> group_by(p, muscle) |> summarise(sc = quantile(actual, 0.95), .groups = "drop")
lo <- ev |> filter(event == "lift_off") |> select(p, series, t_lo = t)
locked <- tr |> inner_join(sc_all, by = c("p", "muscle")) |> mutate(across(c(actual, pred), ~ .x / sc)) |>
  inner_join(lo, by = c("p", "series"), relationship = "many-to-many") |>
  mutate(rel = round((t - t_lo) / 0.02) * 0.02) |> filter(rel >= -2, rel <= 4) |>
  pivot_longer(c(actual, pred), names_to = "out", values_to = "y") |>
  group_by(out, muscle, rel) |> summarise(m = mean(y), se = sd(y) / sqrt(n()), .groups = "drop") |>
  mutate(out = factor(out, c("actual", "pred"), c("Recorded", "Decoder")), muscle = factor(muscle, MUSCLES))
pB <- ggplot(locked, aes(rel, m, colour = out, fill = out)) +
  geom_vline(xintercept = 0, linewidth = 0.25, colour = "grey60", linetype = "dashed") +
  geom_ribbon(aes(ymin = m - se, ymax = m + se), alpha = 0.2, colour = NA) +
  geom_line(linewidth = 0.45) +
  facet_grid(muscle ~ .) +
  scale_colour_manual(values = COL[c("Recorded", "Decoder")], aesthetics = c("colour", "fill"), guide = "none") +
  scale_y_continuous(breaks = NULL) +
  labs(x = "Time from lift-off (s)", y = NULL, tag = "B") +
  theme(strip.text.y = element_blank(), panel.spacing = unit(2, "pt"))

# --- C: r per participant and muscle, with the block-shuffle null
sr <- tidy("strict_r") |> mutate(subject = subj_order(subject), muscle = factor(muscle, MUSCLES))
pC <- ggplot(sr, aes(subject)) +
  geom_point(aes(y = E_r_shuffle_mean), shape = 95, size = 3, colour = "grey55") +
  geom_point(aes(y = r), colour = COL[["Decoder"]], size = 1) +
  facet_grid(. ~ muscle) +
  scale_y_continuous(limits = c(-0.05, 0.95), breaks = seq(0, 0.8, 0.2)) +
  scale_x_discrete(labels = function(x) sub("P", "", x)) +
  labs(x = "Participant", y = "Correlation r", tag = "C") +
  theme(axis.text.x = element_text(size = 5.5))

fig <- (pA + pB + plot_layout(widths = c(2.6, 1))) / pC + plot_layout(heights = c(2.6, 1))
save_fig(fig, "fig2_predictions", 174, 120)
