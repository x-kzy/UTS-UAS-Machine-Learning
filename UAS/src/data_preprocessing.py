"""Akuisisi, baca CSV dan agregasi jendela kausal.
Ekstrak fungsi asli notebook, bukan implementasi baru.
Panggil install(namespace) setelah konfigurasi/dependensi tersedia.
"""

SOURCE = r'''# Source: notebook cell 13, zero-based
def resolve_source():
    if DATA_PATH:
        path=Path(DATA_PATH).expanduser()
        if not path.is_file(): raise FileNotFoundError(path)
        return path
    if "ONLINE_DATASET_ZIP" in globals() and Path(ONLINE_DATASET_ZIP).is_file():
        return Path(ONLINE_DATASET_ZIP)
    for parent in [Path.cwd(),Path.cwd()/"data",Path("/content")]:
        if parent.is_dir():
            paths=sorted(p for p in parent.iterdir() if p.is_file() and
                (p.name.lower().startswith("metropt3(aircompressor)") and p.suffix.lower()==".csv"
                 or p.name.lower().startswith("metropt+3+dataset") and p.suffix.lower()==".zip"))
            if paths: return paths[0]
    dest=Path.cwd()/"metropt+3+dataset.zip"
    try:
        return crawl_dataset_online(UCI_ZIP,dest)
    except Exception as exc:
        raise RuntimeError("Unduh ZIP/CSV resmi UCI, unggah ke Colab, isi METROPT_DATA_PATH atau DATA_PATH, lalu ulangi.") from exc

@contextmanager
def open_csv(path):
    if path.suffix.lower()==".zip":
        with zipfile.ZipFile(path) as z:
            matches=[n for n in z.namelist() if Path(n).name.lower()=="metropt3(aircompressor).csv"]
            if len(matches)!=1: raise ValueError("CSV MetroPT-3 tidak ditemukan secara unik di ZIP.")
            with z.open(matches[0]) as f: yield f
    elif path.suffix.lower()==".csv":
        with path.open("rb") as f: yield f
    else: raise ValueError("Gunakan ZIP atau CSV resmi.")

# Source: notebook cell 15, zero-based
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
    return features, meta'''

def install(namespace):
    exec(compile(SOURCE, __file__, "exec"), namespace)
    return namespace
