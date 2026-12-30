# Look shared by every figure of the paper; the figure scripts load it. The data come from scripts/figure_data.py.
# The environment variable VIEW picks what a figure shows: "all seeds" (default; each participant is averaged over its
# seeds first) or one seed, for example "seed 0". One-seed versions go to a subfolder and say so in the corner.
lost <- Filter(function(p) !requireNamespace(p, quietly = TRUE), c("ggplot2", "dplyr", "tidyr", "patchwork", "mgcv")); if (length(lost)) stop("missing R packages. Run this once in R, then try again:\n  install.packages(c(", paste0('"', lost, '"', collapse = ", "), "))", call. = FALSE)
suppressPackageStartupMessages({library(ggplot2); library(dplyr); library(tidyr); library(patchwork); library(mgcv)})

FIGS <- "paper/eeg_decoder/figures"; VIEW <- Sys.getenv("VIEW", "all seeds")
NULL_DEV <- if (is.null(dev.list())) { pdf(NULL); dev.cur() }      # building panels must not leave an Rplots.pdf behind; closed again after saving, so RStudio shows later plots
rd <- function(name) {                                      # a table; if it has several views, the one being drawn
  d <- as_tibble(read.csv(file.path("paper/eeg_decoder/results/figures", paste0(name, ".csv")), check.names = FALSE))
  if ("view" %in% names(d)) { if (!VIEW %in% d$view) stop(name, " has no view '", VIEW, "'"); d <- d |> filter(view == VIEW) |> select(-view) }
  d
}
STATUS <- rd("status"); COMPLETE <- as.logical(STATUS$complete)
SEED_COL <- c(`0` = "#33206B", `1` = "#7A68C4", `2` = "#BDB2E6")
MUS <- c("AD", "BR", "FD", "ED", "FDI")
ink <- "#241F3D"; mute <- "#6A6880"; dec <- "#4B3F9E"; rec <- "#D8D5EA"; recline <- "#8C87A6"; grid_col <- "#ECEDF2"
reach <- "#FDF3E1"; hold <- "#F0EEF9"; even_col <- "#F7F7F9"
COL <- c(decoder = dec, `decoder, their split` = "#9C93D6", `cue timing` = "#D9820F", `cue timing, whole lift` = "#9A5200", `event timing` = "#5B6470", `shuffled EEG` = "#BFC4CC", `another trial's EEG` = "#9C93D6",
         `fixed delay after LED` = "#C9A227", `decoder moved in time` = "#BFC4CC", `their mLR` = "#7CC9C9", `CNN-LSTM (published)` = "#2AA198",
         `mLR (published)` = "#7CC9C9", `MLP (published)` = "#C3E4E4")
GRP <- c(sensorimotor = dec, edge = "#D9820F", other = "#9AA0AA")
purple <- colorRampPalette(c("#FFFFFF", "#DCD3EE", "#8F78C4", "#33206B")); amber <- colorRampPalette(c("#FFFFFF", "#FBE3C0", "#E59A35", "#7A3E06"))
around_even <- c("#B8660A", "#F3C98B", "#FFFFFF", "#A796D6", "#33206B")      # below, at (white) and above an even share

theme_paper <- function() theme_minimal(base_size = 7, base_family = "Arial") + theme(
  text = element_text(colour = ink), axis.text = element_text(colour = mute, size = 6.2), axis.title = element_text(size = 7),
  panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(), panel.grid.major.y = element_line(colour = grid_col, linewidth = .35),
  axis.line = element_line(colour = ink, linewidth = .3), axis.ticks = element_line(colour = ink, linewidth = .3), axis.ticks.length = unit(1.8, "pt"),
  strip.text = element_text(face = "bold", size = 7, colour = ink), legend.title = element_text(size = 6.2), legend.text = element_text(size = 6.2),
  plot.tag = element_text(face = "bold", size = 9.5, colour = ink, hjust = 0, vjust = 1), plot.tag.position = c(.004, .998),
  plot.title = element_text(size = 7.4, colour = ink, margin = margin(1.5, 0, 4, 11)), plot.title.position = "plot", plot.margin = margin(4, 5, 3, 3))
theme_set(theme_paper())
no_grid <- theme(panel.grid.major.y = element_blank())
no_axes <- theme(axis.text = element_blank(), axis.title = element_blank(), axis.line = element_blank(), axis.ticks = element_blank(), panel.grid.major.y = element_blank())
bar_guide <- function(length = 34, ...) guide_colourbar(barwidth = unit(3.5, "pt"), barheight = unit(length, "pt"), ticks = FALSE, ...)
flat_guide <- function(length = 58) guide_colourbar(direction = "horizontal", title.position = "top", title.hjust = .5, barwidth = unit(length, "pt"), barheight = unit(3.5, "pt"), ticks = FALSE)
muscle <- function(d) { d$muscle <- factor(d$muscle, MUS); d }
arrow_head <- function(size = 3.5) grid::arrow(length = unit(size, "pt"), type = "closed")

# ---- scalp ----------------------------------------------------------------------------------------------------------
XY <- rd("electrodes"); N <- 160
GR <- expand.grid(x = seq(-1, 1, length.out = N), y = seq(1, -1, length.out = N)); GR$inside <- GR$x^2 + GR$y^2 <= 1
surface <- function(name, v) {                              # thin-plate spline through the electrodes, inside the head
  d <- XY[match(name, XY$name), ]; d$v <- v
  z <- predict(gam(v ~ s(x, y, k = 30, bs = "tp"), data = d, sp = .002), GR); z[!GR$inside] <- NA; matrix(z, N, N)
}
head_outline <- function(lw = .5, cx = 0, cy = 0, r = 1) {
  a <- seq(0, 2 * pi, length.out = 200); e <- seq(0, pi, length.out = 30); p <- function(x, y) annotate("path", x = cx + r * x, y = cy + r * y, linewidth = lw, colour = ink)
  list(p(cos(a), sin(a)), p(c(-.1, 0, .1), c(.995, 1.12, .995)), p(-1 - .055 * sin(e), seq(-.16, .16, length.out = 30)), p(1 + .055 * sin(e), seq(-.16, .16, length.out = 30)))
}
head_frame <- list(coord_fixed(xlim = c(-1.08, 1.08), ylim = c(-1.03, 1.15), expand = FALSE), no_axes)
scalp <- function(name, v, lims, ramp = purple, ring = NULL, small = FALSE, legend = NULL, breaks = lims) {
  pal <- ramp(256); z <- surface(name, v); k <- pmin(pmax((z - lims[1]) / diff(lims), 0), 1); im <- matrix(pal[1 + round(k * 255)], N, N); im[is.na(z)] <- NA; e <- XY[match(name, XY$name), ]
  g <- ggplot() + annotation_raster(as.raster(t(im)), -1, 1, -1, 1, interpolate = TRUE)
  for (l in contourLines(seq(-1, 1, length.out = N), seq(-1, 1, length.out = N), z[, N:1], levels = seq(lims[1], lims[2], length.out = 6)[2:5])) g <- g + annotate("path", x = l$x, y = l$y, linewidth = .2, colour = "white", alpha = .9)
  g <- g + head_outline(if (small) .35 else .5) + annotate("point", x = e$x, y = e$y, size = if (small) .05 else .25, colour = ink)
  if (!is.null(ring)) {                                     # names sit outwards of the ring, inwards near the edge of the head
    r <- e[match(ring, e$name), ]; g <- g + annotate("point", x = r$x, y = r$y, shape = 21, size = 2.6, stroke = .55, colour = "white", fill = NA) +
    annotate("text", x = r$x + ifelse(r$x < 0, -.18, .18) * ifelse(sqrt(r$x^2 + r$y^2) > .6, -1, 1), y = r$y + ifelse(r$y < -.12, -.14, .13), label = ring, size = 2.1, fontface = "bold", colour = ink) }
  g + geom_point(data = data.frame(x = 9, y = 9, z = lims), aes(x, y, colour = z)) + scale_colour_gradientn(colours = pal, limits = lims, breaks = breaks, name = legend, guide = if (is.null(legend)) "none" else flat_guide()) +
    head_frame + theme(legend.position = "bottom", legend.margin = margin(-7, 0, 0, 0)) + if (small) theme(plot.title = element_text(hjust = .5, margin = margin(0, 0, 1, 0))) else theme(plot.title = element_text(margin = margin(1.5, 0, 2, 11)))
}

# ---- one column of participants per group: half violin, joined dots, mean ------------------------------------------
people <- function(d, order, labels = order, ylab, limits, room = .68, breaks = waiver(), digits = 2, join = TRUE, violin = TRUE, chance = NULL, bw = diff(limits) / 28) {
  d <- d |> mutate(x = match(source, order)) |> filter(!is.na(x)); m <- d |> group_by(source, x) |> summarise(v = mean(value), .groups = "drop"); g <- ggplot(d, aes(x + .1, value))
  if (!is.null(chance)) g <- g + geom_hline(yintercept = chance, linetype = "11", linewidth = .3, colour = ink)
  if (violin) { v <- d |> group_by(source, x) |> reframe({k <- density(value, bw = bw); tibble(y = k$y / max(k$y) * .3, z = k$x)}) |> filter(z >= limits[1], z <= limits[2])
    g <- g + geom_polygon(data = v |> group_by(source, x) |> reframe(px = c(x[1] - .06 - y, rep(x[1] - .06, length(y))), py = c(z, rev(z))), aes(px, py, group = source, fill = source), alpha = .35, inherit.aes = FALSE) }
  if (join) g <- g + geom_line(aes(group = subject), colour = mute, alpha = .28, linewidth = .25)
  g + geom_point(aes(fill = source), shape = 21, size = 1.7, stroke = .3, colour = "white") + geom_segment(data = m, aes(x = x - .07, xend = x + .27, y = v, yend = v), linewidth = .8, colour = ink) +
    geom_label(data = m, aes(x = x + .27, y = v + diff(limits) * .032, label = sprintf(paste0("%.", digits, "f"), v)), hjust = 0, size = 2.15, fontface = "bold", colour = ink, fill = "white", alpha = .8, border.colour = NA, label.padding = unit(.6, "pt")) +
    scale_fill_manual(values = COL, guide = "none") + scale_x_continuous(breaks = seq_along(order) + .1, labels = labels, limits = c(.55, length(order) + room), expand = c(0, 0)) + scale_y_continuous(limits = limits, breaks = breaks, expand = c(0, 0)) + labs(x = NULL, y = ylab)
}

save_fig <- function(fig, name, height, width = 174) {      # a red stamp until all 36 runs are in; a grey note on one-seed versions
  one <- VIEW != "all seeds"; stamp <- if (one) paste0("one run per participant (", VIEW, ")") else if (!COMPLETE) paste("preview:", STATUS$runs, "of 36 runs") else NULL
  if (!is.null(stamp)) fig <- wrap_elements(full = fig) + theme_void() + inset_element(ggplot() + annotate("text", x = 1, y = 1, label = stamp, hjust = 1, vjust = 1, size = 2, colour = if (one) mute else "#C0392B", family = "Arial") + coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) + theme_void(), .7, 1 - 3.6 / height, .995, 1 - .8 / height, align_to = "full")
  folder <- if (one) file.path(FIGS, gsub(" ", "", VIEW)) else FIGS; dir.create(folder, showWarnings = FALSE); file <- file.path(folder, name)
  ggsave(paste0(file, ".pdf"), fig, width = width, height = height, units = "mm", bg = "white", device = cairo_pdf)
  ggsave(paste0(file, ".png"), fig, width = width, height = height, units = "mm", bg = "white", dpi = 400, type = "cairo")
  if (!is.null(NULL_DEV) && NULL_DEV %in% dev.list()) invisible(dev.off(NULL_DEV))
  setwd(getOption("figures_from", getwd()))
  message("drawn ", name, " (", VIEW, if (!is.null(stamp) && !one) paste0(", ", stamp), ")")
}

strongest <- function(name, v, n) name[order(-v)][seq_len(n)]                      # labels follow the data, never a typed list
spread <- function(y, gap) { o <- order(-y); z <- y[o]; for (i in seq_along(z)[-1]) z[i] <- min(z[i], z[i - 1] - gap); z[order(o)] }   # label heights that keep their order and do not touch

# ---- small multiples on one canvas (supplement) -----------------------------------------------------------------------
as_image <- function(m, lims, ramp) { k <- pmin(pmax((m - lims[1]) / diff(lims), 0), 1); im <- matrix(ramp(256)[1 + round(k * 255)], nrow(m), ncol(m)); im[is.na(m)] <- NA; as.raster(im) }
ramp_even <- function(n) scales::gradient_n_pal(around_even, scales::rescale(c(.5, .75, 1, 1.35, 1.9)))(seq(0, 1, length.out = n))
mini_head <- function(cx, cy, r, name, v, lims, ramp = purple) { z <- surface(name, v); list(annotation_raster(t(as_image(z, lims, ramp)), cx - r, cx + r, cy - r, cy + r, interpolate = TRUE), head_outline(.3, cx, cy, r)) }
empty_head <- function(cx, cy, r) { a <- seq(0, 2 * pi, length.out = 80); list(annotate("path", x = cx + r * cos(a), y = cy + r * sin(a), linewidth = .25, colour = "#C9C5D8", linetype = "11"), annotate("text", x = cx, y = cy, label = "not\nyet", size = 1.7, colour = "#A9A5BC", lineheight = .85)) }
canvas <- function(w, h) list(coord_fixed(xlim = c(0, w), ylim = c(-h, 0), expand = FALSE), theme_void(base_family = "Arial"), theme(plot.margin = margin(0, 0, 0, 0)))
put <- function(x, y, label, size = 2.1, col = ink, face = "plain", hjust = .5, ...) annotate("text", x = x, y = -y, label = label, size = size, colour = col, fontface = face, hjust = hjust, family = "Arial", ...)
colour_bar <- function(x, y, w, lims, ramp, title, breaks) list(annotation_raster(as.raster(matrix(ramp(100), 1)), x, x + w, -y - 1.6, -y), put(x + w / 2, y - 1.8, title, 1.9, mute), put(x + w * (breaks - lims[1]) / diff(lims), y + 3.1, breaks, 1.9, mute))

# ---- one participant as an example (Figures 2a, 3a, S7) ------------------------------------------------------------------
rows <- theme(panel.spacing = unit(2.5, "pt"), strip.text = element_blank(), axis.line.y = element_blank()) + no_grid
muscle_strip <- theme(strip.text.y.left = element_text(angle = 0, hjust = 1, face = "bold", size = 7, colour = ink))
trace_plot <- function(ex, ev, score = FALSE) {             # 20 s, five muscles: recorded (shaded) and decoded (line), task steps behind
  ex <- muscle(ex) |> group_by(muscle) |> mutate(r = cor(a, d), s = max(quantile(a, .97), max(d) / 1.25), a = pmin(a / s, 1.25), d = d / s) |> ungroup()
  ev <- ev |> select(lift, event, t) |> pivot_wider(names_from = event, values_from = t)
  ph <- bind_rows(transmute(ev, x0 = hand_start, x1 = lift_off, k = "reach and grip"), transmute(ev, x0 = lift_off, x1 = replace, k = "hold")) |> mutate(x0 = pmax(x0, 0), x1 = pmin(x1, 20)) |> filter(x1 > x0)
  g <- ggplot(ex, aes(t)) + geom_rect(data = ph, aes(xmin = x0, xmax = x1, ymin = 0, ymax = 1.3, fill = k), inherit.aes = FALSE) + scale_fill_manual(values = c(`reach and grip` = reach, hold = hold), breaks = c("reach and grip", "hold"), name = NULL) +
    geom_area(aes(y = a), fill = rec) + geom_line(aes(y = a), colour = recline, linewidth = .18) + geom_ribbon(aes(ymin = 0, ymax = d), fill = dec, alpha = .13) + geom_line(aes(y = d), colour = dec, linewidth = .6) + geom_vline(data = filter(ev, led_on > 0, led_on < 20), aes(xintercept = led_on), linetype = "22", linewidth = .3, colour = mute) +
    facet_grid(muscle ~ ., switch = "y") + scale_x_continuous(expand = c(0, 0), breaks = seq(0, 20, 5)) + scale_y_continuous(breaks = NULL, limits = c(0, 1.3), expand = c(0, 0)) + labs(x = "Time (s); dashed: LED on", y = NULL) + rows + muscle_strip + theme(legend.position = "top", legend.justification = "right", legend.key.size = unit(6, "pt"), legend.margin = margin(-11, 0, -5, 0))
  if (score) g <- g + geom_text(data = distinct(ex, muscle, r), aes(x = 20.4, y = .65, label = sprintf("%.2f", r)), hjust = 0, size = 2, colour = ink) + geom_text(data = muscle(data.frame(muscle = "AD")), aes(x = 20.4, y = 1.15, label = "r"), hjust = 0, size = 2, colour = mute) + coord_cartesian(xlim = c(0, 20), clip = "off") + theme(plot.margin = margin(4, 17, 3, 3))
  g
}
edge_plot <- function(cv, mk, cap = 2.5) {                             # two neighbouring lifts, five muscles: onset and offset of both envelopes
  mk <- muscle(mk); last <- max(mk$offset, mk$offset_pred) + .6; cv <- muscle(cv) |> filter(t <= last); two <- sort(unique(mk$lift)); nm <- function(l) factor(c("One lift", "The next lift")[match(l, two)], c("One lift", "The next lift")); cv$lift <- nm(cv$lift); mk$lift <- nm(mk$lift)
  cv <- cv |> group_by(muscle) |> mutate(hi = min(max(v), cap), v = v / hi) |> ungroup(); half <- cv |> distinct(muscle, hi) |> mutate(h = .5 / hi); mk <- left_join(mk, half, by = "muscle")      # each muscle fills its row; half height is that of the whole series; a very high peak is cut by the row
  pts <- bind_rows(transmute(mk, muscle, lift, h, on = onset, off = offset, y = -.14, who = "recorded"), transmute(mk, muscle, lift, h, on = onset_pred, off = offset_pred, y = -.29, who = "decoder")); WHO <- c(recorded = recline, decoder = dec); led <- mk |> distinct(muscle, lift, led_off)
  note <- data.frame(muscle = factor("AD", MUS), lift = nm(two[1]))
  ggplot(filter(cv, source == "recorded"), aes(t, v)) + geom_vline(xintercept = 0, linetype = "22", linewidth = .3, colour = mute) + geom_vline(data = led, aes(xintercept = led_off), linetype = "22", linewidth = .3, colour = mute) + geom_area(fill = rec) + geom_line(colour = recline, linewidth = .4) + geom_line(data = filter(cv, source == "decoder"), colour = dec, linewidth = .65) + geom_hline(data = half, aes(yintercept = h), linetype = "11", linewidth = .3, colour = ink) +
    geom_segment(data = pts, aes(x = on, xend = off, y = y, yend = y, colour = who), linewidth = 1.3) + geom_point(data = pts, aes(on, h, fill = who), shape = 21, size = 1.7, stroke = .35, colour = "white") + geom_point(data = pts, aes(off, h, fill = who), shape = 21, size = 1.7, stroke = .35, colour = "white") +
    geom_text(data = cbind(note, t = .1, v = 1.2), label = "LED on", hjust = 0, size = 1.9, colour = mute) + geom_text(data = cbind(note, t = led$led_off[led$lift == "One lift"][1] + .1, v = 1.2), label = "LED off", hjust = 0, size = 1.9, colour = mute) +
    facet_grid(muscle ~ lift, switch = "y") + scale_fill_manual(values = WHO, guide = "none") + scale_colour_manual(values = WHO, breaks = names(WHO), labels = c("recorded", "decoded"), name = NULL) + scale_x_continuous(breaks = c(0, 2, 4, 6, 8), expand = c(0, 0)) + scale_y_continuous(breaks = NULL) + coord_cartesian(ylim = c(-.44, 1.36), expand = FALSE) + labs(x = "Time from LED on (s); bars: active", y = NULL) + no_grid +
    theme(strip.text.y.left = element_text(angle = 0, face = "bold", colour = ink), strip.placement = "outside", axis.line.y = element_blank(), panel.spacing.x = unit(7, "pt"), panel.spacing.y = unit(3, "pt"), legend.position = "top", legend.justification = "right", legend.key.width = unit(9, "pt"), legend.key.height = unit(5, "pt"), legend.margin = margin(-12, 0, -6, 0))
}
average_lift <- function(d, ph) {                           # mean lift of the group: every participant has the same weight and its own scale
  d <- muscle(d) |> group_by(subject, muscle) |> mutate(lo = quantile(a, .05), one = mean(a[t > ph$hand_start & t < ph$replace]) - lo, recorded = (a - lo) / one, decoded = (d - lo) / one) |> ungroup()      # 0: rest, 1: mean level from reach to put-down, both of the recorded envelope
  g <- d |> pivot_longer(c(recorded, decoded), names_to = "who", values_to = "v") |> group_by(muscle, who, t) |> summarise(m = mean(v), se = sd(v) / sqrt(n()), .groups = "drop"); r <- filter(g, who == "recorded"); WHO <- c(recorded = recline, decoded = dec)
  ggplot(g, aes(t, m)) + annotate("rect", xmin = ph$hand_start, xmax = 0, ymin = -Inf, ymax = Inf, fill = reach) + annotate("rect", xmin = 0, xmax = ph$replace, ymin = -Inf, ymax = Inf, fill = hold) + geom_area(data = r, fill = rec) + geom_ribbon(aes(ymin = m - se, ymax = m + se, group = who, fill = who), alpha = .3) + geom_line(aes(colour = who), linewidth = .6) + facet_grid(muscle ~ ., scales = "free_y") +
    scale_colour_manual(values = WHO, breaks = names(WHO), name = NULL) + scale_fill_manual(values = WHO, guide = "none") + scale_x_continuous(expand = c(0, 0), breaks = c(-2, 0, 2, 4)) + scale_y_continuous(breaks = NULL, expand = expansion(c(.02, .08))) + labs(x = "Time from lift-off (s)", y = NULL) + rows +
    theme(legend.position = "top", legend.justification = "right", legend.key.width = unit(9, "pt"), legend.key.height = unit(6, "pt"), legend.margin = margin(-11, 0, -5, 0))
}
