import sys,pandas as pd
from sklearn.metrics import average_precision_score,f1_score
from validate import validate,CODES
p=validate(sys.argv[1]); y=pd.read_csv(sys.argv[2] if len(sys.argv)>2 else 'test_labels.csv').merge(p,on='row_id',validate='one_to_one'); mask=y.fault_7d!='healthy'; print('AP:',average_precision_score(mask,y.risk_7d)); print('Macro-F1:',f1_score(y.loc[mask,'fault_7d'],y.loc[mask,'fault_type'],labels=CODES[1:],average='macro',zero_division=0))
