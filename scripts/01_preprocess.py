"""Produce feature/target CSVs and the raw/processed column audit."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data.prepare import prepare_all

if __name__=="__main__":
    prepare_all()
