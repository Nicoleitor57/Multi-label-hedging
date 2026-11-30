"""Comparator heads and the hierarchy utilities used to score fallbacks.

Code outside this package reaches it through a few short hooks in training/trainer.py,
models/joint_model.py and main.py, which import lazily from here. The heads reuse the
same training loop as the flat head, so they stay comparable with it.
"""
