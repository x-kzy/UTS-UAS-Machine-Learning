"""Skor, persistensi, metrik, event dan sensitivitas label.
Ekstrak fungsi asli notebook, bukan implementasi baru.
Panggil install(namespace) setelah konfigurasi/dependensi tersedia.
"""

SOURCE = r'''# Source: notebook cell 18, zero-based
def persistent_alarm(flag,k=K_DEFAULT,state=None,return_state=False):
    if k<1 or flag.isna().any() or not flag.index.is_unique or not flag.index.is_monotonic_increasing:
        raise ValueError("Flag atau persistensi tidak valid.")
    last=None if state is None else state.get("last")
    prior=0 if state is None else int(state["run"])
    if len(flag)==0:
        out=pd.Series([],index=flag.index,dtype="uint8",name="alarm")
        return (out,{"last":last,"run":prior}) if return_state else out
    if last is not None and flag.index[0]<=last:
        raise ValueError("Urutan batch tidak valid.")
    v=flag.to_numpy(dtype=bool)
    contiguous=np.r_[last is not None and flag.index[0]-last==STEP,
                     np.diff(flag.index.asi8)==STEP.value]
    positions=np.arange(len(v))
    # Mulai lagi saat flag nol atau jendela tidak berurutan.
    reset=np.where(~v,positions,np.where(~contiguous,positions-1,-1))
    if contiguous[0] and v[0]:
        reset[0]=-1-prior
    else:
        reset[0]=0 if not v[0] else -1
    # Sentinel harus mempertahankan panjang run batch sebelumnya.
    reset[1:]=np.where((v[1:] & contiguous[1:]),-len(v)-prior-2,reset[1:])
    runs=positions-np.maximum.accumulate(reset)
    out=pd.Series((runs>=k).astype("uint8"),index=flag.index,name="alarm")
    new_state={"last":flag.index[-1],"run":int(runs[-1])}
    return (out,new_state) if return_state else out

def prediction(score,threshold,k=K_DEFAULT,state=None,return_state=False):
    pred=score.to_frame("score")
    pred["exceed"]=(score>threshold).astype("uint8")
    pred["alarm"],new_state=persistent_alarm(pred.exceed,k,state,True)
    return (pred,new_state) if return_state else pred

def predict(bundle,frame,q=Q_DEFAULT,k=K_DEFAULT):
    threshold=float(np.quantile(bundle["cal_scores"],q,method="higher"))
    return prediction(scores(bundle,frame),threshold,k)

def report_events(pred):
    rows=[]
    if pred.empty: return pd.DataFrame()
    scope_start,scope_end=pred.index.min()-STEP,pred.index.max()
    for i,event in enumerate(FAILURES.itertuples(),1):
        if event.end<scope_start or event.start>=scope_end: continue
        expected=meta.index[(meta.window_start<event.end)&(meta.index>event.start)&
                            (meta.index>scope_start)&(meta.window_start<scope_end)]
        labeled=pred.loc[meta.loc[pred.index,"event_number"].eq(i)]
        during=labeled.loc[(labeled.index>=event.start)&(labeled.index<=event.end)]
        alarms=during.index[during.alarm.eq(1)]
        first=alarms.min() if len(alarms) else pd.NaT
        rows.append(dict(event_id=event.event_id,start=event.start,end=event.end,
            expected=len(expected),usable=len(pred.index.intersection(expected)),
            reported_windows=len(labeled),decision_windows=len(during),
            coverage=len(pred.index.intersection(expected))/len(expected) if len(expected) else np.nan,
            detected=bool(len(alarms)),first_alarm=first,
            delay_min=(first-event.start).total_seconds()/60 if pd.notna(first) else np.nan))
    return pd.DataFrame(rows,columns=["event_id","start","end","expected","usable","reported_windows",
        "decision_windows","coverage","detected","first_alarm","delay_min"])

def alarm_segments(pred):
    t=pred.index[pred.alarm.eq(1)]
    columns=["start_alarm","last_alarm","windows","alarm_minutes","overlaps_report"]
    if not len(t): return pd.DataFrame(columns=columns)
    starts=np.r_[0,np.flatnonzero(np.diff(t.asi8)!=STEP.value)+1]
    ends=np.r_[starts[1:]-1,len(t)-1]
    left,right=t[starts],t[ends]
    length=ends-starts+1
    overlap=np.zeros(len(starts),dtype=bool)
    for event in FAILURES.itertuples():
        overlap|=(left<=event.end)&(right>=event.start)
    return pd.DataFrame(dict(start_alarm=left,last_alarm=right,windows=length,
                             alarm_minutes=length*5,overlaps_report=overlap),columns=columns)

def evaluate(pred,events=True):
    y=meta.loc[pred.index,"y_report"].to_numpy()
    a=pred.alarm.to_numpy()
    both=len(np.unique(y))==2
    tn,fp,fn,tp=confusion_matrix(y,a,labels=[0,1]).ravel()
    p,r,f,_=precision_recall_fscore_support(y,a,average="binary",zero_division=0)
    result=dict(n=len(y),positives=int(y.sum()),prevalence=float(y.mean()),
        AP=average_precision_score(y,pred.score) if both else np.nan,
        ROC_AUC=roc_auc_score(y,pred.score) if both else np.nan,
        precision=p,recall=r if y.sum() else np.nan,F1=f if y.sum() else np.nan,
        accuracy=accuracy_score(y,a),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),
        alarm_rate=float(a.mean()),outside_alarm_rate=fp/(fp+tn) if fp+tn else np.nan,
        outside_alarm_hours=fp*5/60)
    if events:
        ev=report_events(pred)
        observed=ev[ev.reported_windows>0]
        seg=alarm_segments(pred)
        result.update(events_observed=len(observed),events_detected=int(observed.detected.sum()),
            event_recall=float(observed.detected.mean()) if len(observed) else np.nan,
            median_delay_min=float(observed.delay_min.median()) if observed.delay_min.notna().any() else np.nan,
            outside_episodes=int((~seg.overlaps_report.astype(bool)).sum()))
    return result

def row_for(bundle,frame,**extra):
    t=time.perf_counter()
    pred=predict(bundle,frame)
    return dict(model=bundle["model"],tag=bundle["tag"],n_features=len(bundle["kept"]),
                n_model_features=bundle["n_model_features"],fit_seconds=bundle["fit_seconds"],predict_seconds=time.perf_counter()-t,
                converged=bundle["converged"],**evaluate(pred),**extra)

# Source: notebook cell 40, zero-based
def shifted_report_labels(index,delta_min):
    # Mengikuti konvensi label asli: ada sampel mentah dalam interval inklusif [start,end].
    delta=pd.Timedelta(minutes=delta_min)
    labels=pd.Series(0,index=index,dtype="uint8")
    for e in FAILURES.itertuples():
        lo,hi=e.start-delta,e.end+delta
        if lo>hi: continue
        start=raw.index.searchsorted(lo,side="left")
        stop=raw.index.searchsorted(hi,side="right")
        affected=(raw.index[start:stop].floor(WINDOW)+STEP).unique()
        labels.loc[labels.index.intersection(affected)]=1
    return labels

def weak_label_metrics(pred,delta_min):
    y=shifted_report_labels(pred.index,delta_min)
    p,r,f,_=precision_recall_fscore_support(y,pred.alarm,average="binary",zero_division=0)
    tn,fp,fn,tp=confusion_matrix(y,pred.alarm,labels=[0,1]).ravel()
    return dict(delta_min=delta_min,positives=int(y.sum()),AP=average_precision_score(y,pred.score) if y.nunique()==2 else np.nan,
                precision=p,recall=r if y.sum() else np.nan,F1=f if y.sum() else np.nan,FP=int(fp),FN=int(fn))'''

def install(namespace):
    exec(compile(SOURCE, __file__, "exec"), namespace)
    return namespace
