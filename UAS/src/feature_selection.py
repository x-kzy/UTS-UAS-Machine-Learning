"""Seleksi fitur konstan dan korelasi.
Ekstrak fungsi asli notebook, bukan implementasi baru.
Panggil install(namespace) setelah konfigurasi/dependensi tersedia.
"""

SOURCE = r'''# Source: notebook cell 26, zero-based
def select_features(frame,columns,limit=CORR_LIMIT):
    data=frame[columns].copy()
    z=data.fillna(data.median()).fillna(0)
    c=z.corr()
    kept=[]; reasons=[]
    for col in columns:
        if z[col].var()==0:
            reasons.append((col,"konstan",None,np.nan))
            continue
        ref=next((k for k in kept if abs(c.loc[col,k])>=limit),None)
        if ref is None: kept.append(col)
        else: reasons.append((col,"korelasi tinggi",ref,c.loc[col,ref]))
    return kept,pd.DataFrame(reasons,columns=["fitur","alasan","pasangan","r"])'''

def install(namespace):
    exec(compile(SOURCE, __file__, "exec"), namespace)
    return namespace
