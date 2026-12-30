# Figure S7: the examples of Figures 2a and 3a for a typical and for the weakest participant, with ordinary stretches and lifts.
local({ options(figures_from = getwd()); at <- c(unlist(lapply(sys.frames(), function(f) f$ofile)), sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)), "."); for (d in normalizePath(at, "/", FALSE)) while (dirname(d) != d) { if (file.exists(file.path(d, "paper/eeg_decoder/figures/style.R"))) { setwd(d); break }; d <- dirname(d) } })      # go to the project folder, wherever R was started; back again at the end
source("paper/eeg_decoder/figures/style.R")
r <- rd("fs_example_r"); of <- function(name, k) rd(name) |> filter(kind == k) |> select(-kind)
head <- function(k, word) sprintf("%s participant: %s (r = %.2f)", word, r$subject[r$kind == k][1], mean(r$r[r$kind == k]))
full <- function(p) wrap_elements(full = p)
one <- function(k, word, tags) list(full(trace_plot(of("fs_example", k), of("fs_example_events", k), score = TRUE) + labs(tag = tags[1], title = head(k, word)) + theme(legend.margin = margin(-12, 0, -4, 0))), full(edge_plot(of("fs_example_curves", k), of("fs_example_marks", k), cap = 6) + labs(tag = tags[2], title = "Two lifts")))
t <- one("typical", "Typical", c("a", "b")); w <- one("weak", "Weakest", c("c", "d"))
save_fig(((t[[1]] + t[[2]] + plot_layout(widths = c(1, 1.12))) / (w[[1]] + w[[2]] + plot_layout(widths = c(1, 1.12)))), "figS7_examples", 168)
