from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import audit_salvage_walk_contact_fit as audit
from experiments.salvage_walk_far_foot import OUT,BASE
audit.OUT=OUT;audit.BASE=BASE
if __name__=='__main__':audit.audit()
