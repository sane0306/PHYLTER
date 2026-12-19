#!/usr/bin/env python3
"""Main Fig. 3c,d use the same latent-figure code as the SEA extended figure."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from figures.extended_data.figure_3 import main

if __name__=="__main__":main(default_dataset="rea")
