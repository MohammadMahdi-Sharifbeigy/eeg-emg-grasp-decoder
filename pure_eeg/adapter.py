"""EEGOnlyModel in the shape v2.interp expects: forward(kin, hist, eeg) and attention_layers() by stream.

v2.interp was written for the dual-stream KG-GT v2, whose forward takes (kin, hist, eeg). The adapter takes the same
three arguments and drops the first two, so the student only ever sees EEG. Pass empty tensors (B, T, 0) for kin and
hist: their time axis is all v2.interp reads from them.
"""
import torch.nn as nn


class InterpAdapter(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.student = model                               # registered, so recorded names start with "student."

    def forward(self, kin, hist, eeg):
        return self.student(eeg)                           # {"E", "mid", "fin"}; kin and hist are never used

    def attention_layers(self) -> dict:
        """The student's attention modules under stream "eeg", named as they appear inside the adapter."""
        layers = self.student.attention_layers()
        name = lambda n: f"student.{n}"
        return {"eeg": {k: name(v) if isinstance(v, str) else [name(n) for n in v] for k, v in layers.items()}}
