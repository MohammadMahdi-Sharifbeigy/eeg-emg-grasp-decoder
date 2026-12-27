# Figure 2: how well does the decoder predict the envelope?
local({ options(figures_from = getwd()); at <- c(unlist(lapply(sys.frames(), function(f) f$ofile)), sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)), "."); for (d in normalizePath(at, "/", FALSE)) while (dirname(d) != d) { if (file.exists(file.path(d, "paper/eeg_decoder/figures/style.R"))) { setwd(d); break }; d <- dirname(d) } })      # go to the project folder, wherever R was started; back again at the end
source("paper/eeg_decoder/figures/style.R")
a <- trace_plot(rd("f2_example"), rd("f2_events")) + labs(tag = "a", title = "Example from a test series")
b <- average_lift(rd("f2_people"), rd("f2_phases")) + labs(tag = "b", title = "Average lift")
r <- muscle(rd("f2_muscle")); m <- r |> group_by(muscle) |> summarise(v = mean(value), n = mean(null))
c <- ggplot(r, aes(value, 0)) + geom_segment(data = m, aes(x = n, xend = n, y = -.42, yend = .42), colour = COL[["shuffled EEG"]], linewidth = 1.1) + geom_point(aes(y = rep(c(-.2, .12, -.05, .22), 15)), shape = 21, size = 1.7, stroke = .3, fill = dec, colour = "white", alpha = .9) + geom_segment(data = m, aes(x = v, xend = v, y = -.42, yend = .42), linewidth = .8, colour = ink) +
  geom_text(data = m, aes(x = v, y = .72, label = sprintf("%.2f", v)), size = 2.1, fontface = "bold", colour = ink) + geom_text(data = muscle(data.frame(muscle = "AD", x = .28)), aes(x, .72, label = "time-shuffled EEG"), size = 1.9, colour = mute) + facet_grid(muscle ~ .) +
  scale_x_continuous(limits = c(0, 1), breaks = c(0, .5, 1), expand = c(0, 0)) + scale_y_continuous(breaks = NULL, limits = c(-.6, .95)) + labs(x = "Correlation r", y = NULL, tag = "c", title = "All 12 participants") + rows + theme(panel.grid.major.x = element_line(colour = grid_col, linewidth = .35), plot.margin = margin(4, 8, 3, 3))
o <- c("shuffled EEG", "cue timing", "another trial's EEG", "decoder", "event timing")
d <- people(rd("f2_refs"), o, c("Time-shuffled EEG,\nwithin windows", "LED timing\nonly, no EEG", "Another trial's EEG,\nevents aligned", "Decoder", "All event times,\nno EEG"), "Correlation r", c(0, 1), breaks = seq(0, 1, .25)) + labs(tag = "d", title = "What the accuracy means")
save_fig((a + b + c + plot_layout(widths = c(1.9, 1.2, 1))) / wrap_elements(full = d) + plot_layout(heights = c(1.75, 1)), "fig2_prediction", 132)
