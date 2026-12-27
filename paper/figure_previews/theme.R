# Shared style for the paper figures (preview). Reads saved results only.
suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(tidyr); library(readr); library(patchwork); library(scales)
})

ROOT <- getwd()  # run from the repository root

# One colour per model, used in every figure (Okabe-Ito based)
COL <- c(
  K = "#D55E00",          # kinematic stream
  E = "#0072B2",          # EEG stream / EEG-only network
  fused = "#009E73",      # offline fused output
  B = "#7A5195",          # kinematics + past events
  F = "#0072B2",          # B + EEG history (EEG colour)
  cue = "#B8B8B8", events = "#8C8C8C", phase = "#4D4D4D", # timing models, light to dark
  swap = "#A6CEE3", phase_swap = "#6BAED6", bandpower = "#E7B800", peripheral = "#C51B7D"
)
MUSCLES <- c("AD", "ED", "BR", "FDI", "FD")  # ordered by timing-model accuracy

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
  out <- file.path(ROOT, "paper", "figure_previews")
  ggsave(file.path(out, paste0(name, ".pdf")), p, width = width_mm, height = height_mm, units = "mm",
         device = cairo_pdf)
  ggsave(file.path(out, paste0(name, ".png")), p, width = width_mm, height = height_mm, units = "mm",
         dpi = 400, type = "cairo")
  message("saved ", name)
}

rd <- function(...) read_csv(file.path(ROOT, ...), show_col_types = FALSE)
