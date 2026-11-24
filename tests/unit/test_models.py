import numpy as np
from phasetrace.models import evaluate_binary
def test_metrics():
    m=evaluate_binary(np.array([0,1,1,0]),np.array([.1,.9,.8,.2])); assert m['auroc']==1.0 and m['auprc']==1.0
