#!/usr/bin/env python3
"""Compatibility entry point for experiments.model_comparison.standard_vae."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.model_comparison.standard_vae import main

if __name__ == "__main__":
    main()
