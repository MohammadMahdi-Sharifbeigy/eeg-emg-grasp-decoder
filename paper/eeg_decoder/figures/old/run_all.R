# Draw every data figure of the EEG-only decoder paper. Run from the repository root after
#   env/Scripts/python.exe -m paper.eeg_decoder.scripts.export_traces --participants all --device cuda
#   env/Scripts/python.exe -m paper.eeg_decoder.scripts.export_tidy
for (f in c("fig2_predictions", "fig3_published", "fig4_maps", "fig5_tracks"))
  source(file.path("paper", "eeg_decoder", "figures", paste0(f, ".R")), local = new.env())
