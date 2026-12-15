from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import pickle
import random
import re
import time
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:
    class tqdm:
        def __init__(self, iterable=None, total=None, **kwargs):
            self.iterable, self.total, self.n = iterable, total, 0
        def __iter__(self):
            return iter(self.iterable) if self.iterable is not None else iter(())
        def update(self, amount=1):
            self.n += amount
        def set_postfix(self, **kwargs):
            pass
        def close(self):
            pass


DATA_CSV = "/kaggle/input/datasets/tringuyenduchaha/ultra-pro-max-tnavigator-lhs-data-set/data_trainingandvalidation.csv"
DOE_CSV = "/kaggle/input/datasets/tringuyenduchaha/ultra-pro-max-tnavigator-lhs-data-set/DOE.csv"
BLIND_CSV = "/kaggle/input/datasets/tringuyenduchaha/ultra-pro-max-tnavigator-lhs-data-set/blindtest.csv"
HISTORY_CSV = (str(Path(__file__).with_name("history_pre2000.csv"))
               if "__file__" in globals() else "/kaggle/input/datasets/tringuyenduchaha/ultra-pro-max-tnavigator-lhs-data-set/history_pre2000.csv")
OUTPUT_ROOT = "/kaggle/working/surrogate_newdata/tide"
RUN_DIR = ""
MODE = "train"
DEVICE = "cuda"
N_TRIALS = 40
MAX_EPOCHS = 150
PATIENCE = 20
SEED = 42

MODEL = "tide"
TARGETS = ["FOPR (bbl/day)", "FGPR (lbmole/day)"]
FUTURE_COLUMNS = ["gas_rate", "water_rate", "gas_fraction", "water_fraction", "phase_sin", "phase_cos", "month_index"]
BLIND_CONTROLS = {
    101: (26522484.37006475, 150, 7917.642710518879),
    102: (20527008.938608695, 90, 9460.719475581389),
    103: (14381849.543366825, 210, 14962.830694020418),
    104: (19576599.10794057, 240, 19513.236204941863),
    105: (9023663.448611768, 210, 13305.92288755348),
}
BASELINE = dict(hidden_size=128, encoder_layers=2, decoder_layers=2,
                feature_projection_size=4, temporal_decoder_size=8, dropout=0.1,
                learning_rate=0.001, weight_decay=1e-5, gradient_clip=1.0)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def load_monthly(path, blind=False):
    frame = pd.read_csv(path, encoding="utf-8-sig")
    needed = {"Case", "Date", "FWIR (bbl/day)", "FGIR (lbmol/day)", "RF", "CO2_Stored", "HC_CO2", "HC_Water", *TARGETS}
    if not needed.issubset(frame.columns):
        raise ValueError(f"Missing data columns: {sorted(needed - set(frame.columns))}")
    frame["Case"] = pd.to_numeric(frame["Case"], errors="raise").astype(int)
    if blind:
        frame["Date"] = pd.to_datetime(pd.to_numeric(frame["Date"], errors="raise"), unit="D", origin="1899-12-30")
    else:
        frame["Date"] = pd.to_datetime(frame["Date"], format="%d/%m/%Y", errors="raise")
    numeric = list(needed - {"Case", "Date"})
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="raise")
    if frame[numeric].isna().any().any() or not np.isfinite(frame[numeric].to_numpy()).all():
        raise ValueError("Monthly data contain missing or non-finite values")
    if (frame[TARGETS] < 0).any().any():
        raise ValueError("log1p targets must be nonnegative")
    expected_dates = pd.date_range("2000-01-01", "2030-05-01", freq="MS")
    expected_ids = set(range(101, 106)) if blind else set(range(101))
    if set(frame["Case"]) != expected_ids or len(frame) != len(expected_ids) * 365:
        raise ValueError("Expected 101 development or 5 blind cases with 365 months each")
    for case, part in frame.groupby("Case"):
        ordered = part.sort_values("Date")
        if not ordered["Date"].reset_index(drop=True).equals(pd.Series(expected_dates)):
            raise ValueError(f"Invalid monthly dates for case {case}")
        if ordered["Date"].duplicated().any():
            raise ValueError(f"Duplicate monthly dates for case {case}")
    return frame.sort_values(["Case", "Date"]).reset_index(drop=True)


def load_controls(path):
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    names = {"Model", "CO2RATE", "HALFCYCLE_CO2", "WATERRATE"}
    if not names.issubset(frame.columns):
        raise ValueError("DOE lacks required control columns")
    controls = {}
    for row in frame.itertuples(index=False):
        model = str(getattr(row, "Model", ""))
        match = re.fullmatch(r"A001/e5_v(\d{5})", model)
        if match:
            case = int(match.group(1))
            if case in controls:
                raise ValueError(f"Duplicate DOE control for case {case}")
            controls[case] = (float(getattr(row, "CO2RATE")),
                              int(getattr(row, "HALFCYCLE_CO2")),
                              float(getattr(row, "WATERRATE")))
    if set(controls) != set(range(101)):
        raise ValueError("DOE must contain one valid control row for each Case 0–100")
    return controls


def load_history(path):
    frame = pd.read_csv(path)
    if list(frame.columns) != ["Date", *TARGETS]:
        raise ValueError("History columns or CO2 gas unit do not match")
    dates = pd.to_datetime(frame["Date"], errors="raise")
    if len(frame) != 360 or not dates.equals(pd.Series(pd.date_range("1970-01-01", "1999-12-01", freq="MS"))):
        raise ValueError("Expected 360 common pre-2000 months")
    values = frame[TARGETS].to_numpy(np.float32)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid pre-2000 CO2 history")
    return values


def schedule(dates, co2rate, hc_co2, waterrate):
    origin = pd.Timestamp("2000-01-01")
    result = np.empty((len(dates), 7), np.float32)
    injection = np.empty(len(dates), np.float64)
    for j, date in enumerate(dates):
        start = pd.Timestamp(date)
        end = start + pd.offsets.MonthBegin(1)
        days = (end - start).days
        elapsed = (start - origin).days
        gas_days = sum((elapsed + day) % 360 < hc_co2 for day in range(days))
        fraction = gas_days / days
        phase = elapsed % 360
        result[j] = [co2rate * fraction, waterrate * (1 - fraction), fraction,
                     1 - fraction, math.sin(2 * math.pi * phase / 360),
                     math.cos(2 * math.pi * phase / 360), j / 364]
        injection[j] = co2rate * gas_days / 379.37
    return result, injection


def build_raw(frame, controls, history):
    dates = pd.date_range("2000-01-01", "2030-05-01", freq="MS")
    cases = sorted(frame["Case"].unique())
    raw = dict(ids=cases, dates=dates, history=history,
               static=np.empty((len(cases), 3), np.float32),
               future=np.empty((len(cases), 365, 7), np.float32),
               injected=np.empty((len(cases), 365), np.float64),
               target=np.empty((len(cases), 365, 2), np.float32),
               rf=np.empty(len(cases), np.float64),
               storage=np.empty(len(cases), np.float64))
    for i, case in enumerate(cases):
        part = frame.loc[frame["Case"] == case]
        co2rate, hc, waterrate = controls[case]
        if not np.isfinite([co2rate, hc, waterrate]).all() or min(co2rate, waterrate) <= 0 or hc not in range(90, 271, 30):
            raise ValueError(f"Invalid controls for case {case}")
        if part["HC_CO2"].nunique() != 1 or int(part["HC_CO2"].iloc[0]) != hc:
            raise ValueError(f"HC_CO2 differs from DOE for case {case}")
        if part["HC_Water"].nunique() != 1 or int(part["HC_Water"].iloc[0]) != 360 - hc:
            raise ValueError(f"HC_Water differs from DOE for case {case}")
        future, injected = schedule(dates, co2rate, hc, waterrate)
        observed_gas = part["FGIR (lbmol/day)"].to_numpy(np.float64)
        if np.max(np.abs(observed_gas - future[:, 0] / 379.37)) > 6.0:
            raise ValueError(f"CO2 injection schedule differs from simulator for case {case}")
        raw["static"][i] = [co2rate, waterrate, hc]
        raw["future"][i] = future
        raw["injected"][i] = injected
        raw["target"][i] = part[TARGETS].to_numpy(np.float32)
        raw["rf"][i] = float(part["RF"].iloc[-1])
        raw["storage"][i] = float(part["CO2_Stored"].iloc[-1])
    return raw


def split_cases(raw):
    groups = {hc: [] for hc in range(90, 271, 30)}
    for case, control in zip(raw["ids"], raw["static"]):
        groups[int(control[2])].append(case)
    rng = np.random.default_rng(SEED)
    train, validation, folds = [], [], [[], [], []]
    cursor = 0
    for hc, ids in groups.items():
        if len(ids) < 6:
            raise ValueError(f"Too few cases for HC_CO2={hc}")
        shuffled = rng.permutation(sorted(ids)).tolist()
        validation.extend(shuffled[:3])
        remaining = shuffled[3:]
        train.extend(remaining)
        for case in remaining:
            folds[cursor % 3].append(case)
            cursor += 1
    if len(train) != 80 or len(validation) != 21 or sorted(map(len, folds)) != [26, 27, 27]:
        raise ValueError("Incorrect stratified split")
    return dict(train=sorted(train), validation=sorted(validation), cv_folds=[sorted(x) for x in folds])


def fit_scalers(raw, ids):
    index = [raw["ids"].index(case) for case in ids]
    y = np.log1p(raw["target"][index].astype(np.float64))
    static = raw["static"][index].astype(np.float64)
    future = raw["future"][index].reshape(-1, 7).astype(np.float64)
    def stats(x, axes):
        mean = np.mean(x, axis=axes)
        scale = np.std(x, axis=axes)
        return dict(mean=np.asarray(mean).tolist(), scale=np.where(scale < 1e-12, 1.0, scale).tolist())
    return dict(target=stats(y, (0, 1)), static=stats(static, 0), future=stats(future, 0))


def scaled(raw, ids, scalers):
    index = [raw["ids"].index(case) for case in ids]
    s = scalers
    target = (np.log1p(raw["target"][index]) - s["target"]["mean"]) / s["target"]["scale"]
    history = (np.log1p(raw["history"]) - s["target"]["mean"]) / s["target"]["scale"]
    future = (raw["future"][index] - s["future"]["mean"]) / s["future"]["scale"]
    static = (raw["static"][index] - s["static"]["mean"]) / s["static"]["scale"]
    past_known = np.zeros((len(ids), 360, 7), np.float32)
    histories = np.concatenate([np.broadcast_to(history.astype(np.float32), (len(ids), 360, 2)), past_known], axis=2)
    return dict(ids=list(ids), history=histories, future=future.astype(np.float32),
                static=static.astype(np.float32), target=target.astype(np.float32))


def mse(prediction, actual):
    if prediction.shape != actual.shape or not np.isfinite(prediction).all():
        raise ValueError("Prediction shape or values are invalid")
    return float(np.mean((prediction.astype(np.float64) - actual.astype(np.float64)) ** 2))


def inverse_target(values, scalers):
    return np.maximum(np.expm1(values * scalers["target"]["scale"] + scalers["target"]["mean"]), 0.0)


def model_params(trial):
    return dict(hidden_size=trial.suggest_categorical("hidden_size", [64, 128, 256]),
                encoder_layers=trial.suggest_int("encoder_layers", 2, 4),
                decoder_layers=trial.suggest_int("decoder_layers", 2, 4),
                feature_projection_size=trial.suggest_categorical("feature_projection_size", [4, 8, 16]),
                temporal_decoder_size=trial.suggest_categorical("temporal_decoder_size", [4, 8, 16]),
                dropout=trial.suggest_float("dropout", 0.0, 0.3),
                learning_rate=trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
                weight_decay=trial.suggest_float("weight_decay", 1e-7, 1e-3, log=True),
                gradient_clip=trial.suggest_float("gradient_clip", 0.25, 2, log=True))


def make_model(params):
    import torch
    from torch import nn

    hidden = int(params["hidden_size"])
    projection = int(params["feature_projection_size"])
    temporal = int(params["temporal_decoder_size"])
    dropout = float(params["dropout"])
    embedding = min(16, hidden)

    class ResidualBlock(nn.Module):
        def __init__(self, width_in, width_out, normalize=True):
            super().__init__()
            self.a = nn.Linear(width_in, hidden)
            self.b = nn.Linear(hidden, width_out)
            self.skip = nn.Identity() if width_in == width_out else nn.Linear(width_in, width_out)
            self.activation = nn.ReLU()
            self.dropout = nn.Dropout(dropout)
            self.norm = nn.LayerNorm(width_out) if normalize else nn.Identity()

        def forward(self, x):
            return self.norm(self.skip(x) + self.dropout(self.b(self.activation(self.a(x)))))

    class TiDE(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = ResidualBlock(7, projection)
            width = 360 + 725 * projection + 3 + embedding
            self.encoder = nn.Sequential(ResidualBlock(width, hidden),
                *(ResidualBlock(hidden, hidden) for _ in range(max(0, int(params["encoder_layers"]) - 2))))
            self.decoder = nn.Sequential(
                *(ResidualBlock(hidden, hidden) for _ in range(max(0, int(params["decoder_layers"]) - 2))),
                ResidualBlock(hidden, 365 * temporal))
            self.temporal = ResidualBlock(temporal + projection, 1, normalize=False)
            self.target_embedding = nn.Embedding(2, embedding)
            self.linear = nn.ModuleList([nn.Linear(360, 365) for _ in range(2)])

        def forward(self, history, future, static):
            past = self.project(history[:, :, 2:]).flatten(1)
            known = self.project(future)
            outputs = []
            for channel in range(2):
                ids = torch.full((len(history),), channel, dtype=torch.long, device=history.device)
                x = torch.cat([history[:, :, channel], past, known.flatten(1),
                               static, self.target_embedding(ids)], dim=1)
                decoded = self.decoder(self.encoder(x)).reshape(-1, 365, temporal)
                residual = self.linear[channel](history[:, :, channel])
                outputs.append(self.temporal(torch.cat([decoded, known], dim=-1)).squeeze(-1) + residual)
            return torch.stack(outputs, dim=-1)

    return TiDE()


def torch_setup():
    import torch
    torch.set_num_threads(4)
    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was selected but no GPU is available")
    if DEVICE not in {"cuda", "cpu"}:
        raise ValueError("DEVICE must be cuda or cpu")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return torch.device(DEVICE)


def torch_predict(model, samples, device):
    import torch
    model.eval()
    outputs = []
    with torch.inference_mode():
        for first in range(0, len(samples["ids"]), 8):
            last = first + 8
            batch = [torch.from_numpy(samples[name][first:last]).to(device)
                     for name in ("history", "future", "static")]
            outputs.append(model(*batch).float().cpu().numpy())
    prediction = np.concatenate(outputs, axis=0)
    mse(prediction, samples["target"])
    return prediction


def train_epochs(model, train, params, device, epochs, validation=None, early_stopping=True):
    import torch
    model = model.to(device).float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["learning_rate"]),
                                  weight_decay=float(params["weight_decay"]))
    tensors = [torch.from_numpy(train[name]) for name in ("history", "future", "static", "target")]
    best, best_epoch, stale = float("inf"), 0, 0
    best_weights = None
    epoch_bar = tqdm(range(1, epochs + 1), desc="TiDE training", leave=False, unit="epoch")
    for epoch in epoch_bar:
        model.train()
        train_loss_sum, train_count = 0.0, 0
        order = torch.randperm(len(train["ids"]), generator=torch.Generator().manual_seed(SEED + epoch))
        optimizer.zero_grad(set_to_none=True)
        groups = [order[i:i + 8] for i in range(0, len(order), 8)]
        for first in range(0, len(groups), 4):
            group = groups[first:first + 4]
            count = sum(len(indices) for indices in group)
            for indices in group:
                h, f, s, y = [value[indices].to(device) for value in tensors]
                output = model(h, f, s)
                loss = (output - y).square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite TiDE training loss")
                (loss * len(indices) / count).backward()
                train_loss_sum += float(loss.detach()) * len(indices)
                train_count += len(indices)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(params["gradient_clip"]))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if validation is not None:
            score = mse(torch_predict(model, validation, device), validation["target"])
            if score < best:
                best, best_epoch, stale = score, epoch, 0
                if early_stopping:
                    best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                stale += 1
            epoch_bar.set_postfix(train_loss=f"{train_loss_sum / max(train_count, 1):.6f}",
                                  val_loss=f"{score:.6f}")
            if early_stopping and stale >= PATIENCE:
                break
        else:
            epoch_bar.set_postfix(train_loss=f"{train_loss_sum / max(train_count, 1):.6f}")
    if validation is not None and early_stopping:
        model.load_state_dict(best_weights)
    return model, best, best_epoch


def model_fit_cv(train, validation, params):
    import torch
    device = torch_setup()
    model = make_model(params)
    try:
        model, score, step = train_epochs(model, train, params, device, MAX_EPOCHS, validation)
        return score, step
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def model_fit_final(train, validation, params, steps, run):
    import torch
    device = torch_setup()
    model, _, _ = train_epochs(make_model(params), train, params, device, int(steps),
                               validation, early_stopping=False)
    checkpoint = dict(state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()},
                      params=params, epochs=int(steps))
    torch.save(checkpoint, run / "checkpoint.pt")
    return model


def model_load(run, params, steps, train):
    import torch
    device = torch_setup()
    checkpoint = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
    if checkpoint["params"] != params or checkpoint["epochs"] != int(steps):
        raise ValueError("TiDE checkpoint and locked parameters differ")
    model = make_model(params)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).float()


def model_predict(model, samples):
    return torch_predict(model, samples, next(model.parameters()).device)


def metrics(actual, predicted):
    error = predicted - actual
    denominator = float(np.sum((actual - np.mean(actual)) ** 2))
    return dict(mae=float(np.mean(np.abs(error))), rmse=float(np.sqrt(np.mean(error ** 2))),
                bias=float(np.mean(error)), r2=float(1 - np.sum(error ** 2) / denominator) if denominator else None)


def report(run, partition, raw, samples, prediction, scalers):
    physical = inverse_target(prediction, scalers)
    actual = np.stack([raw["target"][raw["ids"].index(case)] for case in samples["ids"]])
    records, group_metrics, terminal = [], [], []
    dates = raw["dates"]
    month_days = np.asarray([int((date + pd.offsets.MonthBegin(1) - date).days) for date in dates])
    for i, case in enumerate(samples["ids"]):
        source = raw["ids"].index(case)
        for j, date in enumerate(dates):
            for channel, name in enumerate(TARGETS):
                records.append((case, date.strftime("%Y-%m-%d"), j + 1, name,
                                float(actual[i, j, channel]), float(physical[i, j, channel])))
        for channel, name in enumerate(TARGETS):
            for first, last in [(0, 365), (0, 60), (60, 120), (120, 180), (180, 240), (240, 300), (300, 365)]:
                group_metrics.append(dict(Case=case, target=name, months=f"{first + 1}-{last}",
                                          **metrics(actual[i, first:last, channel], physical[i, first:last, channel])))
        rf_pred = 14.2230620656 + 100 * np.sum(physical[i, :, 0] * month_days) / 290810022.6
        injected = float(raw["injected"][source].sum())
        storage_proxy = 100 * (injected - np.sum(physical[i, :, 1] * month_days)) / injected
        terminal.append(dict(Case=case, RF_actual=float(raw["rf"][source]), RF_pred=float(rf_pred),
                             RF_error=float(rf_pred - raw["rf"][source]),
                             CO2_Stored_actual=float(raw["storage"][source]),
                             CO2_Stored_rate_proxy=float(storage_proxy),
                             proxy_minus_simulator=float(storage_proxy - raw["storage"][source])))
    pd.DataFrame(records, columns=["Case", "Date", "Lead", "Target", "Actual", "Prediction"]).to_csv(run / f"{partition}_predictions.csv", index=False)
    pd.DataFrame(group_metrics).to_csv(run / f"{partition}_metrics_by_case.csv", index=False)
    pd.DataFrame(terminal).to_csv(run / f"{partition}_terminal.csv", index=False)
    summary = {name: metrics(actual[:, :, j], physical[:, :, j]) for j, name in enumerate(TARGETS)}
    summary["standardized_mse"] = mse(prediction, samples["target"])
    summary["storage_note"] = "Rate-integrated storage is a proxy, not simulator CO2_Stored."
    save_json(run / f"{partition}_summary.json", summary)
    return summary


def load_inputs():
    for path in [DATA_CSV, DOE_CSV, HISTORY_CSV]:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    history = load_history(HISTORY_CSV)
    frame = load_monthly(DATA_CSV)
    controls = load_controls(DOE_CSV)
    raw = build_raw(frame, controls, history)
    split = split_cases(raw)
    source_hashes = {"data": digest(DATA_CSV), "doe": digest(DOE_CSV), "history": digest(HISTORY_CSV)}
    return raw, split, source_hashes


def contract(split, hashes):
    return dict(model=MODEL, hashes=hashes, split=split, targets=TARGETS,
                transform="train_only_log1p_standard", history=360, horizon=365,
                seed=SEED, device=DEVICE, cv=3, sampler="TPE_startup10",
                no_pruner=True, max_steps=MAX_EPOCHS, patience=PATIENCE,
                baseline=BASELINE, search_space="tide_ci_relu_hidden_depth_projection_temporal_dropout_lr_wd_clip_v1")


def run_training():
    import optuna
    raw, split, hashes = load_inputs()
    root = Path(OUTPUT_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    run = Path(RUN_DIR) if RUN_DIR else root / "run"
    run.mkdir(parents=True, exist_ok=True)
    cfg = contract(split, hashes)
    fingerprint = stable_hash(cfg)
    contract_path = run / "contract.json"
    if contract_path.exists():
        saved = json.loads(contract_path.read_text())
        if stable_hash(saved) != fingerprint:
            raise ValueError("Existing run has a different data, split or training contract")
    else:
        save_json(contract_path, cfg)
    save_json(run / "manifest.json", split)
    save_json(run / "source_hashes.json", hashes)
    save_json(run / "run_config.json", dict(data=DATA_CSV, doe=DOE_CSV, history=HISTORY_CSV,
                                            output=str(run), device=DEVICE, requested_trials=N_TRIALS))
    libraries = {"xgboost": ["xgboost"], "tide": ["torch"],
                 "tft": ["torch", "pytorch-forecasting"]}[MODEL]
    save_json(run / "versions.json", dict(python=sys.version.split()[0], numpy=np.__version__,
                                          pandas=pd.__version__, optuna=optuna.__version__,
                                          **{name: importlib.metadata.version(name) for name in libraries}))
    sampler_path = run / "sampler.pkl"
    sampler = (pickle.loads(sampler_path.read_bytes()) if sampler_path.exists()
               else optuna.samplers.TPESampler(seed=SEED, n_startup_trials=10))
    study = optuna.create_study(study_name=MODEL, direction="minimize",
                                sampler=sampler,
                                storage=f"sqlite:///{(run / 'study.db').resolve()}", load_if_exists=True)
    if not study.trials:
        study.enqueue_trial(BASELINE)
    def objective(trial):
        params = model_params(trial)
        scores, steps, started = [], [], time.perf_counter()
        for fold in split["cv_folds"]:
            inner_train = sorted(set(split["train"]) - set(fold))
            scalers = fit_scalers(raw, inner_train)
            train = scaled(raw, inner_train, scalers)
            validation = scaled(raw, fold, scalers)
            score, step = model_fit_cv(train, validation, params)
            scores.append(score)
            steps.append(step)
        trial.set_user_attr("fold_scores", scores)
        trial.set_user_attr("best_steps", steps)
        trial.set_user_attr("seconds", time.perf_counter() - started)
        return float(np.average(scores, weights=list(map(len, split["cv_folds"]))))
    finished = sum(trial.state.name in {"COMPLETE", "PRUNED", "FAIL"} for trial in study.trials)
    remaining = max(0, N_TRIALS - finished)
    if remaining:
        trial_bar = tqdm(total=N_TRIALS, initial=min(finished, N_TRIALS),
                         desc="TiDE hyperparameter tuning", unit="trial")
        def on_trial_complete(active, trial):
            sampler_path.write_bytes(pickle.dumps(active.sampler))
            trial_bar.update(1)
            if trial.value is not None:
                trial_bar.set_postfix(best_loss=f"{active.best_value:.6f}")
        try:
            study.optimize(objective, n_trials=remaining, gc_after_trial=True,
                           callbacks=[on_trial_complete])
        finally:
            trial_bar.close()
    if not any(trial.state.name == "COMPLETE" for trial in study.trials):
        raise RuntimeError("No completed HPO trial")
    study.trials_dataframe().to_csv(run / "trials.csv", index=False)
    best = study.best_trial
    steps = np.maximum(1, np.rint(np.median(np.asarray(best.user_attrs["best_steps"]), axis=0))).astype(int).tolist()
    selection = dict(params=best.params, cv_mse=best.value, cv_best_steps=best.user_attrs["best_steps"],
                     final_steps=steps, trial=best.number, contract_hash=fingerprint)
    save_json(run / "best_params.json", selection)
    scalers = fit_scalers(raw, split["train"])
    save_json(run / "scalers.json", scalers)
    train = scaled(raw, split["train"], scalers)
    validation = scaled(raw, split["validation"], scalers)
    started = time.perf_counter()
    model = model_fit_final(train, validation, best.params, steps, run)
    train_seconds = time.perf_counter() - started
    started = time.perf_counter()
    prediction = model_predict(model, validation)
    inference_seconds = time.perf_counter() - started
    summary = report(run, "validation", raw, validation, prediction, scalers)
    checkpoint_path = run / ("checkpoint.pkl" if MODEL == "xgboost" else "checkpoint.pt")
    save_json(run / "lock.json", dict(contract_hash=fingerprint, checkpoint_hash=digest(checkpoint_path),
                                      validation_mse=summary["standardized_mse"], final_steps=steps))
    save_json(run / "timing.json", dict(final_fit_seconds=train_seconds,
                                         validation_inference_seconds=inference_seconds))
    print(f"{MODEL}: validation standardized MSE={summary['standardized_mse']:.8f}; run={run}")


def run_blind():
    run = Path(RUN_DIR) if RUN_DIR else Path(OUTPUT_ROOT) / "run"
    if not (run / "best_params.json").is_file() or not (run / "scalers.json").is_file():
        raise FileNotFoundError("Locked training run is missing")
    raw_dev, split, hashes = load_inputs()
    cfg = contract(split, hashes)
    saved = json.loads((run / "contract.json").read_text())
    if stable_hash(cfg) != stable_hash(saved):
        raise ValueError("Blind data contract does not match locked training run")
    choice = json.loads((run / "best_params.json").read_text())
    if choice["contract_hash"] != stable_hash(cfg):
        raise ValueError("Best parameters do not match locked contract")
    lock = json.loads((run / "lock.json").read_text())
    checkpoint_path = run / ("checkpoint.pkl" if MODEL == "xgboost" else "checkpoint.pt")
    if lock["contract_hash"] != stable_hash(cfg) or lock["checkpoint_hash"] != digest(checkpoint_path):
        raise ValueError("Checkpoint does not match locked validation run")
    if not Path(BLIND_CSV).is_file():
        raise FileNotFoundError(BLIND_CSV)
    blind_frame = load_monthly(BLIND_CSV, blind=True)
    raw = build_raw(blind_frame, BLIND_CONTROLS, raw_dev["history"])
    scalers = json.loads((run / "scalers.json").read_text())
    samples = scaled(raw, raw["ids"], scalers)
    train = scaled(raw_dev, split["train"], scalers)
    model = model_load(run, choice["params"], choice["final_steps"], train)
    started = time.perf_counter()
    prediction = model_predict(model, samples)
    summary = report(run, "blind", raw, samples, prediction, scalers)
    save_json(run / "blind_provenance.json", dict(blind_hash=digest(BLIND_CSV),
                 checkpoint_hash=digest(run / "checkpoint.pt"), inference_seconds=time.perf_counter() - started))
    print(f"{MODEL}: blind standardized MSE={summary['standardized_mse']:.8f}; run={run}")


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    if MODE == "train":
        run_training()
    elif MODE == "blind":
        run_blind()
    else:
        raise ValueError("MODE must be 'train' or 'blind'")


if __name__ == "__main__":
    main()
