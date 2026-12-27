# Shared style (style A) for the figures of the EEG-only decoder paper. Reads the tidy CSVs and traces only.
# Run from the repository root: Rscript paper/eeg_decoder/figures/run_all.R
suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(tidyr); library(readr); library(patchwork); library(scales)
})

ROOT <- getwd()
FIG_DIR <- file.path(ROOT, "paper", "eeg_decoder", "figures")
TIDY <- file.path(ROOT, "paper", "eeg_decoder", "results", "tidy")
TRACES <- file.path(ROOT, "paper", "eeg_decoder", "results", "traces")

# One colour per model, used in every figure (Okabe-Ito based)
COL <- c(
  Decoder = "#0072B2", `CNN-LSTM` = "#D55E00", MLP = "#E69F00",
  `mLR (published)` = "#CC79A7", `mLR (ours)` = "#CC79A7",
  `Cue timing` = "#999999", `Event timing` = "#555555", `Trial swap` = "#56B4E9",
  Recorded = "grey35"
)
MUSCLES <- c("AD", "BR", "FD", "ED", "FDI")

theme_paper <- function(base = 7) {
  theme_classic(base_size = base, base_family = "sans") %+replace% theme(
    axis.line = element_line(linewidth = 0.3, colour = "grey20"),
    axis.ticks = element_line(linewidth = 0.3, colour = "grey20"),
    axis.ticks.length = unit(1.5, "pt"),
    axis.text = element_text(size = base - 0.5, colour = "grey15"),
    axis.title = element_text(size = base),
    strip.background = element_blank(),
    strip.text = element_text(size = base, face = "bold", margin = margin(1, 1, 2, 1)),
    legend.key.size = unit(7, "pt"),
    legend.text = element_text(size = base - 0.5),
    legend.title = element_blank(),
    legend.background = element_blank(),
    panel.grid.major.y = element_line(linewidth = 0.2, colour = "grey92"),
    plot.margin = margin(3, 4, 3, 3),
    plot.tag = element_text(size = base + 2, face = "bold")
  )
}
theme_set(theme_paper())

mean_se <- function(x) data.frame(y = mean(x), ymin = mean(x) - sd(x) / sqrt(length(x)),
                                  ymax = mean(x) + sd(x) / sqrt(length(x)))

save_fig <- function(p, name, width_mm, height_mm) {
  ggsave(file.path(FIG_DIR, paste0(name, ".pdf")), p, width = width_mm, height = height_mm, units = "mm",
         device = cairo_pdf)
  ggsave(file.path(FIG_DIR, paste0(name, ".png")), p, width = width_mm, height = height_mm, units = "mm",
         dpi = 400, type = "cairo")
  message("saved ", name)
}

tidy <- function(name) read_csv(file.path(TIDY, paste0(name, ".csv")), show_col_types = FALSE)
subj_order <- function(x) factor(x, levels = paste0("P", 1:12))
