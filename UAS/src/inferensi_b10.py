import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
CPU_THREADS=2
K_DEFAULT=3
STEP=pd.Timedelta("5min")

def build_completed_windows(sensor_frame, config, observed_until):
    """Agregasi [start,end); observed_until adalah batas waktu data telah tersedia."""
    analog, digital = config["analog"], config["digital"]
    required = analog + digital
    missing = sorted(set(required) - set(sensor_frame.columns))
    if missing:
        raise ValueError(f"Sensor wajib belum lengkap: {missing}")
    if not isinstance(sensor_frame.index, pd.DatetimeIndex):
        raise TypeError("Index sensor harus DatetimeIndex.")
    if sensor_frame.empty or not sensor_frame.index.is_unique or not sensor_frame.index.is_monotonic_increasing:
        raise ValueError("Sensor harus berisi timestamp unik, terurut, dan tidak kosong.")
    if sensor_frame.index.tz is not None:
        raise ValueError("Sumber tidak menyatakan zona waktu; gunakan waktu naive yang sama dengan sumber.")
    observed_until = pd.Timestamp(observed_until)
    if sensor_frame.index.max() >= observed_until:
        raise ValueError("Semua sampel harus lebih awal daripada observed_until.")
    source = sensor_frame[required].astype(float).replace([np.inf, -np.inf], np.nan).copy()
    for name in digital:
        source.loc[~source[name].isin([0., 1.]) & source[name].notna(), name] = np.nan
    delta = pd.Timedelta(config["window"])
    args = dict(rule=config["window"], label="right", closed="left", origin="start_day")
    a = source[analog].resample(**args).agg(["mean", "std"])
    a.columns = [f"{name}__{stat}" for name, stat in a.columns]
    d = source[digital].resample(**args).mean()
    d.columns = [f"{name}__duty" for name in digital]
    features = pd.concat([a, d], axis=1)
    features["pressure_gap_mean"] = (source.TP3 - source.Reservoirs).resample(**args).mean()
    load = pd.Series(np.where(source.Motor_current.notna(),
                              (source.Motor_current >= config["motor_load_ampere"]).astype(float), np.nan),
                     index=source.index)
    features["motor_load_fraction"] = load.resample(**args).mean()
    oil = source.Oil_temperature.resample(**args)
    features["oil_temperature_range"] = oil.max() - oil.min()
    # Empat fitur baru, dihitung hanya dari sampel dalam jendela.
    features["pressure_gap_std"] = (source.TP3-source.Reservoirs).resample(**args).std()
    features["motor_current_range"] = source.Motor_current.resample(**args).max()-source.Motor_current.resample(**args).min()
    features["h1_tp2_gap_mean"] = (source.H1-source.TP2).resample(**args).mean()
    # Transisi COMP hanya dihitung antarsampel dalam jendela yang sama.
    same = source.index.floor(config["window"]) == pd.Series(source.index.floor(config["window"])).shift().to_numpy()
    valid = source.COMP.notna() & source.COMP.shift().notna() & same
    changes = source.COMP.ne(source.COMP.shift()).astype(float).where(valid)
    features["comp_transition_rate"] = changes.resample(**args).mean()
    features = features.replace([np.inf, -np.inf], np.nan)
    features.index.name = "window_end"
    meta = pd.DataFrame(index=features.index)
    meta["window_start"] = meta.index - delta
    meta["n_observations"] = source.TP2.resample(**args).size().astype(int)
    meta["coverage_ratio"] = (meta.n_observations * config["cadence_seconds"] / delta.total_seconds()).clip(upper=1.)
    times = source.index.to_series()
    bin_start = source.index.floor(config["window"])
    same_bin = pd.Series(bin_start == pd.Series(bin_start).shift().to_numpy(), index=source.index)
    internal_gap = times.diff().dt.total_seconds().where(same_bin)
    meta["max_internal_gap_seconds"] = internal_gap.resample(**args).max().fillna(0.)
    first = times.resample(**args).min()
    last = times.resample(**args).max()
    meta["first_sample"] = first
    meta["last_sample"] = last
    meta["left_gap_seconds"] = (first - meta.window_start).dt.total_seconds()
    meta["right_gap_seconds"] = (pd.Series(meta.index, index=meta.index) - last).dt.total_seconds()
    counts = source[required].resample(**args).count()
    fractions = 1. - counts.div(meta.n_observations.replace(0, np.nan), axis=0)
    meta["max_sensor_missing_fraction"] = fractions.max(axis=1)
    meta["completed"] = meta.index <= observed_until
    checks = {
        "insufficient_samples": meta.n_observations < config["min_observations"],
        "large_internal_gap": meta.max_internal_gap_seconds > config["max_gap_seconds"],
        "large_left_gap": meta.left_gap_seconds.gt(config["max_gap_seconds"]) | first.isna(),
        "large_right_gap": meta.right_gap_seconds.gt(config["max_gap_seconds"]) | last.isna(),
        "excess_sensor_missing": meta.max_sensor_missing_fraction.gt(config["max_sensor_missing_fraction"]) | fractions.isna().all(axis=1),
        "unfinished_window": ~meta.completed,
    }
    for reason, invalid in checks.items():
        meta[reason] = invalid
    meta["usable"] = ~meta[list(checks)].any(axis=1) & features.notna().any(axis=1)
    return features, meta

def scores(bundle,frame):
    pipe=bundle["pipeline"]
    frame=frame[bundle["columns"]]
    with threadpool_limits(limits=CPU_THREADS):
        values=np.square(pipe.transform(frame).min(axis=1)) if bundle["model"] in ["KMeans","PCA_KMeans"] else -pipe.score_samples(frame)
    assert np.isfinite(values).all()
    return pd.Series(values,index=frame.index,name="score")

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

def infer_raw(sensor_frame, artifact, observed_until, state=None):
    features, quality = build_completed_windows(sensor_frame, artifact["feature_config"], observed_until)
    usable = features.loc[quality.usable]
    if usable.empty:
        return pd.DataFrame(columns=["score", "exceed", "alarm"], index=usable.index), quality, state
    score = scores(artifact, usable)
    pred, updated = prediction(score, artifact["threshold"], artifact["persistence"], state, True)
    return pred, quality, updated
