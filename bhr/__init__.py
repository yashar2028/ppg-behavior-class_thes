"""bhr – behaviour-aware heart rate.

Turns wearable heart-rate data into labelled, quality-checked and calibrated values and writes them as
Open mHealth heart-rate data points. Implements Tool_Specification_v0.1 (thesis Sections 3.7 / 5.2).

Steps: 1 recognise behaviour (recognition.py) -> 2 check quality (quality.py) -> 3 calibrate (calibration.py)
       -> 4 report (omh.py); 5 device classes via Recording.reduced(). pipeline.run() chains them.
"""
from .rules import load_rules
from .recording import Recording
from .pipeline import run, Result
from .calibration import BaselineStore

__all__ = ["load_rules", "Recording", "run", "Result", "BaselineStore"]
__version__ = "0.1.0"
