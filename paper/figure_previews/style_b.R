# Style B: soft grey panels, white grid, no axis lines, muted palette, box + dots instead of paired lines.
source("paper/figure_previews/theme.R")

COLB <- c(K = "#C8553D", E = "#2F6690", fused = "#4D9078", B = "#8E6C8A", F = "#2F6690",
          cue = "#C9CED6", events = "#9AA5B1", phase = "#5C6B7A",
          phase_swap = "#81A4CD", swap = "#B9D2EA", bandpower = "#E0A458", peripheral = "#B5446E")

theme_b <- function(base = 7) {
  theme_minimal(base_size = base, base_family = "sans") %+replace% theme(
    panel.background = element_rect(fill = "#F3F4F6", colour = NA),
    panel.grid.major = element_line(colour = "white", linewidth = 0.45),
    panel.grid.minor = element_blank(),
    axis.text = element_text(size = base - 0.5, colour = "grey25"),
    axis.title = element_text(size = base, colour = "grey15"),
    axis.ticks = element_blank(),
    strip.text = element_text(size = base, face = "bold", hjust = 0, margin = margin(1, 1, 2, 1)),
    legend.key.size = unit(7, "pt"), legend.text = element_text(size = base - 0.5),
    legend.title = element_blank(), legend.background = element_blank(),
    plot.margin = margin(3, 5, 3, 3),
    plot.tag = element_text(size = base + 2, face = "bold")
  )
}
theme_set(theme_b())

box_dots <- function(fill_col) list(
  geom_boxplot(width = 0.5, outlier.shape = NA, linewidth = 0.3, colour = "grey30", fill = NA),
  geom_point(aes(colour = .data[[fill_col]]), size = 1, alpha = 0.85,
             position = position_jitter(width = 0.12, height = 0, seed = 7))
)
