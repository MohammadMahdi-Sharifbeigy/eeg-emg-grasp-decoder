# Figure 3: comparison with the published CNN-LSTM, MLP and mLR under the published protocol.
source("paper/eeg_decoder/figures/theme.R")
MODELS <- c("Decoder", "CNN-LSTM", "MLP", "mLR (published)", "mLR (ours)")
pub <- tidy("published") |> mutate(model = factor(model, MODELS), muscle = factor(muscle, MUSCLES))

per_p <- pub |> group_by(subject, model) |> summarise(cc = mean(cc), .groups = "drop") |>
  mutate(subject = subj_order(subject))
ord <- per_p |> filter(model == "Decoder") |> arrange(cc) |> pull(subject)
per_p <- per_p |> mutate(subject = factor(subject, levels = ord))
SHAPES <- c(Decoder = 16, `CNN-LSTM` = 17, MLP = 15, `mLR (published)` = 1, `mLR (ours)` = 16)
pA <- ggplot(per_p, aes(cc, subject, colour = model, shape = model)) +
  geom_line(data = per_p |> filter(model %in% c("Decoder", "CNN-LSTM")), aes(group = subject), colour = "grey80",
            linewidth = 0.3) +
  geom_point(size = 1.4) +
  scale_colour_manual(values = COL[MODELS]) + scale_shape_manual(values = SHAPES) +
  scale_y_discrete(labels = function(x) sub("P", "", x)) +
  labs(x = "Correlation coefficient (mean over muscles)", y = "Participant (sorted by decoder)", tag = "A") +
  theme(legend.position = "top", legend.margin = margin(0, 0, -3, 0), panel.grid.major.y = element_blank(),
        panel.grid.major.x = element_line(linewidth = 0.2, colour = "grey92")) +
  guides(colour = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

per_m <- pub |> group_by(muscle, model) |> reframe(mean_se(cc))
pB <- ggplot(per_m, aes(muscle, y, colour = model, shape = model)) +
  geom_pointrange(aes(ymin = ymin, ymax = ymax), position = position_dodge(width = 0.65), size = 0.25, linewidth = 0.3) +
  scale_colour_manual(values = COL[MODELS], guide = "none") + scale_shape_manual(values = SHAPES, guide = "none") +
  scale_y_continuous(limits = c(0.3, 1), breaks = seq(0.4, 1, 0.2)) +
  labs(x = NULL, y = "Correlation coefficient (mean, SE over participants)", tag = "B")

save_fig(pA + pB + plot_layout(widths = c(1, 1.5)), "fig3_published", 174, 75)
