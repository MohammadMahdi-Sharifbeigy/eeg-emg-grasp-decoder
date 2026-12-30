# Figure S2: the attention map of every participant and seed, their mean, and the participant's own beta power drop.
local({ options(figures_from = getwd()); at <- c(unlist(lapply(sys.frames(), function(f) f$ofile)), sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)), "."); for (d in normalizePath(at, "/", FALSE)) while (dirname(d) != d) { if (file.exists(file.path(d, "paper/eeg_decoder/figures/style.R"))) { setwd(d); break }; d <- dirname(d) } })      # go to the project folder, wherever R was started; back again at the end
source("paper/eeg_decoder/figures/style.R")
d <- rd("fs_maps"); be <- rd("fs_beta"); lim <- c(1.5, 8); r <- 6.1; cols <- c("seed 0", "seed 1", "seed 2", "mean", "beta drop"); H <- 131; al <- rd("fs_alike") |> filter(p1 == p2, s1 < s2); bs <- rd("fs_beta_shift")
score <- function(x0, x1, y, label, v) list(annotate("segment", x = x0, xend = x1, y = -y, yend = -y, linewidth = .3, colour = "#B9B4CC"), annotate("label", x = (x0 + x1) / 2, y = -y, label = sprintf("%s: %.2f", label, v), size = 1.95, colour = ink, fill = "white", border.colour = NA, label.padding = unit(1.2, "pt"), family = "Arial"))
g <- ggplot() + canvas(174, H)
for (i in 1:12) { p <- paste0("P", i); x0 <- if (i <= 6) 9 else 97; y <- 16 + ((i - 1) %% 6) * 17.7; g <- g + put(x0 - 6, y, p, 2.5, face = "bold")
  if (i %in% c(1, 7)) g <- g + put(x0 + 5 + (0:4) * 15.4, 7.2, cols, 2.1, mute)
  for (s in 0:2) { q <- filter(d, subject == p, seed == s); cx <- x0 + 5 + s * 15.4; g <- g + if (nrow(q)) mini_head(cx, -y, r, q$name, q$att, lim) else empty_head(cx, -y, r) }
  q <- d |> filter(subject == p) |> group_by(name) |> summarise(att = mean(att)); b <- filter(be, subject == p); g <- g + mini_head(x0 + 51.2, -y, r, q$name, q$att, lim) + mini_head(x0 + 66.6, -y, r, b$name, b$beta, c(0, 65), amber)
  same <- mean(al$score[al$p1 == p]); drop <- bs$score[bs$subject == p]; g <- g + score(x0 - .5, x0 + 41.3, y + 8.3, "match between seeds", same) + score(x0 + 45.7, x0 + 72.1, y + 8.3, "match with beta", drop) }
g <- g + colour_bar(40, 123.5, 34, lim, purple, "attention per electrode (%)", c(2, 4, 6, 8)) + colour_bar(112, 123.5, 34, c(0, 65), amber, "beta power drop (%)", c(0, 30, 60))
g <- g + put(87, 119.4, "Match of the hot spots: 1 is the same place, 0 is chance", 1.95, mute)
save_fig(g, "figS2_maps_participants", H)
