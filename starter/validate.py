import sys,pandas as pd,numpy as np
from pathlib import Path
CODES=['healthy','bearing_wear','imbalance','misalignment','winding_overheat','lubrication_loss','overload','cavitation']
def validate(path,test_path='test.csv'):
 p=pd.read_csv(path); t=pd.read_csv(test_path)
 if list(p.columns)!=['row_id','risk_7d','fault_type']: raise ValueError('Wrong columns')
 if p.row_id.duplicated().any() or set(p.row_id)!=set(t.row_id): raise ValueError('Wrong row IDs')
 if not p.risk_7d.between(0,1).all() or not p.fault_type.isin(CODES).all(): raise ValueError('Invalid values')
 return p
if __name__=='__main__':
 test_path = sys.argv[2] if len(sys.argv)>2 else ('data/test.csv' if Path('data/test.csv').exists() else 'test.csv')
 validate(sys.argv[1],test_path); print('OK!')
