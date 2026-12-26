"""Pipeline dan model klasik.
Ekstrak fungsi asli notebook, bukan implementasi baru.
Panggil install(namespace) setelah konfigurasi/dependensi tersedia.
"""

SOURCE = r'''# Source: notebook cell 18, zero-based
def make_pipeline(model,params):
    steps=[("imputer",SimpleImputer(strategy="median",keep_empty_features=True)),
           ("constant_filter",VarianceThreshold()),("scaler",StandardScaler())]
    p={**DEFAULTS[model],**params}
    if model=="PCA_KMeans":
        steps.append(("pca",PCA(n_components=p.pop("pca_variance"),svd_solver="full")))
    if model in ["KMeans","PCA_KMeans"]:
        estimator=KMeans(**p,n_init=10,random_state=SEED,max_iter=300)
    elif model=="IsolationForest":
        estimator=IsolationForest(**p,contamination="auto",random_state=SEED,n_jobs=CPU_THREADS)
    elif model=="GMM":
        estimator=GaussianMixture(**p,n_init=2,random_state=SEED,max_iter=300)
    elif model=="OCSVM":
        estimator=OneClassSVM(**p,kernel="rbf",cache_size=256)
    else: raise ValueError(model)
    return Pipeline(steps+[("model",estimator)])

def scores(bundle,frame):
    pipe=bundle["pipeline"]
    frame=frame[bundle["columns"]]
    with threadpool_limits(limits=CPU_THREADS):
        values=np.square(pipe.transform(frame).min(axis=1)) if bundle["model"] in ["KMeans","PCA_KMeans"] else -pipe.score_samples(frame)
    assert np.isfinite(values).all()
    return pd.Series(values,index=frame.index,name="score")

def fit_bundle(model,columns,params=None,train=None,cal=None,tag=""):
    if train is None: train=X["train"]
    if cal is None: cal=X["calibration"]
    assert train.index.max()<cal.index.min()
    params={**DEFAULTS[model],**(params or {})}
    pipe=make_pipeline(model,params)
    t=time.perf_counter()
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", ConvergenceWarning)
        with threadpool_limits(limits=CPU_THREADS): pipe.fit(train[columns])
    elapsed=time.perf_counter()-t
    kept=list(np.asarray(columns)[pipe.named_steps["constant_filter"].get_support()])
    pca=pipe.named_steps.get("pca")
    bundle={"model":model,"params":params,"columns":list(columns),"kept":kept,
            "n_model_features":int(pca.n_components_) if pca is not None else len(kept),
            "pca_variance_actual":float(pca.explained_variance_ratio_.sum()) if pca is not None else np.nan,
            "pipeline":pipe,"fit_seconds":elapsed,"tag":tag}
    bundle["cal_scores"]=scores(bundle,cal)
    bundle["threshold"]=float(np.quantile(bundle["cal_scores"],Q_DEFAULT,method="higher"))
    final_est=pipe.named_steps["model"]
    convergence_warnings=[str(w.message) for w in recorded if issubclass(w.category,ConvergenceWarning)]
    if model=="GMM":
        status_ok=bool(final_est.converged_)
        status=f"GMM converged_={status_ok}"
    elif model=="OCSVM":
        status_ok=int(final_est.fit_status_)==0
        status=f"OCSVM fit_status_={final_est.fit_status_}; support vectors={len(final_est.support_)}"
    elif model in ["KMeans","PCA_KMeans"]:
        status_ok=int(final_est.n_iter_)<int(final_est.max_iter)
        status=f"KMeans iter={final_est.n_iter_}/{final_est.max_iter}"
    else:
        status_ok=True
        status="Isolation Forest: fit selesai; konvergensi iteratif tidak berlaku"
    bundle["converged"]=bool(status_ok and not convergence_warnings)
    bundle["fit_status_detail"]=status+("; "+" | ".join(convergence_warnings) if convergence_warnings else "")
    RUN_LOG.append(dict(tag=tag,model=model,params=json.dumps(params,sort_keys=True),n_train=len(train),
                        n_cal=len(cal),n_input=len(columns),n_kept=len(kept),n_model_features=bundle["n_model_features"],fit_seconds=elapsed,
                        train_end=str(train.index.max()),cal_start=str(cal.index.min()),converged=bundle["converged"],fit_status_detail=bundle["fit_status_detail"]))
    return bundle

def choose(rows):
    # AP tertinggi; toleransi 0.01 diperlakukan sebagai near-tie.
    # Di dalam near-tie, pilih model lebih sederhana, lalu fitur lebih sedikit.
    r=rows.loc[rows.converged & rows.AP.notna()].copy()
    assert len(r)>0
    r=r.loc[r.AP>=r.AP.max()-AP_TOL].assign(complexity=lambda d:d.model.map(COMPLEXITY))
    return r.sort_values(["complexity","n_features","AP","tag"],ascending=[True,True,False,True]).iloc[0]'''

def install(namespace):
    exec(compile(SOURCE, __file__, "exec"), namespace)
    return namespace
