# Redraw every figure of the paper, from any folder, after
#   env/Scripts/python.exe -m pure_eeg.paper --step "accuracy,onset_offset,maps" --participants "1,3"      (the newly trained ones)
#   env/Scripts/python.exe -m paper.eeg_decoder.scripts.export_layers
#   env/Scripts/python.exe -m paper.eeg_decoder.scripts.figure_data
#   env/Scripts/python.exe -m paper.eeg_decoder.scripts.workflow_data            (Figure 1 only: one window of participant P4)
# Main figures: all seeds (each participant averaged over its seeds). The same figures for seed 0 alone go to seed0/.
# Figure 6 also needs:  env/Scripts/python.exe -m pure_eeg.paper --step electrodes
# Every figure gets its own R process (four at a time), so no figure can change the colours or settings of the next.
local({ options(figures_from = getwd()); at <- c(unlist(lapply(sys.frames(), function(f) f$ofile)), sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)), "."); for (d in normalizePath(at, "/", FALSE)) while (dirname(d) != d) { if (file.exists(file.path(d, "paper/eeg_decoder/figures/style.R"))) { setwd(d); break }; d <- dirname(d) } })      # go to the project folder, wherever R was started; back again at the end
lost <- Filter(function(p) !requireNamespace(p, quietly = TRUE), c("ggplot2", "dplyr", "tidyr", "patchwork", "mgcv")); if (length(lost)) stop("missing R packages. Run this once in R, then try again:\n  install.packages(c(", paste0('"', lost, '"', collapse = ", "), "))", call. = FALSE)
main <- c("fig2_prediction", "fig3_onset_offset", "fig4_attention", "fig5_layers", "fig6_what_it_needs", "fig7_comparison")
supplement <- c("figS1_accuracy_runs", "figS2_maps_participants", "figS3_maps_seeds", "figS4_layers_participants", "figS5_layers_seeds", "figS6_timing_runs", "figS7_examples", "figS8_plain_attention", "figS9_heights", "figS10_fillings", "figS11_retrained")
all_seeds <- c("fig1_workflow", main, supplement); one_seed <- c(main, "figS4_layers_participants")
jobs <- Map(function(name, view) list(name = name, view = view), c(all_seeds, one_seed), rep(c("all seeds", "seed 0"), c(length(all_seeds), length(one_seed))))
cl <- parallel::makeCluster(4); invisible(parallel::clusterCall(cl, setwd, getwd()))
out <- parallel::clusterApplyLB(cl, jobs, function(j) {
  Sys.setenv(VIEW = j$view)
  text <- suppressWarnings(system2(file.path(R.home("bin"), "Rscript"), shQuote(file.path("paper", "eeg_decoder", "figures", paste0(j$name, ".R"))), stdout = TRUE, stderr = TRUE))
  list(text = text, ok = is.null(attr(text, "status")) && !any(grepl("^Warning", text)), name = paste0(j$name, " (", j$view, ")"))
})
parallel::stopCluster(cl)
for (o in out) cat(if (o$ok) tail(o$text, 1) else c(paste("PROBLEM in", o$name), o$text), sep = "\n")
setwd(getOption("figures_from"))
bad <- Filter(function(o) !o$ok, out)
if (length(bad)) stop(length(bad), " of ", length(out), " figures had an error or a warning: ", paste(vapply(bad, `[[`, "", "name"), collapse = ", ")) else cat("all", length(out), "figures drawn\n")
