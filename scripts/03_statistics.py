"""Rebuild the verified A/B/C/D families and Friedman analyses."""
import argparse,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.metrics.inference import combined,analyze,DATASETS

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--runs",default="results/runs_all.csv")
    parser.add_argument("--output",type=Path,default=Path("results/statistics"))
    parser.add_argument("--family-d",type=Path,help="Optional alternative JSON list of {a,b,metric} contrasts, corrected together per dataset")
    args=parser.parse_args()
    analyze(combined(args.runs),DATASETS,args.output,json.loads(args.family_d.read_text()) if args.family_d else None)
