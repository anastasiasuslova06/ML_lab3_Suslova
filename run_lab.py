"""Лабораторная работа 3 — воспроизводимый прогноз для варианта 12."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy.optimize import curve_fit
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor, plot_tree
from torch import nn


ROOT = Path(__file__).resolve().parent
SEED = 42
FEATURES = ("a", "b", "c", "d", "e")
SPLITS = ("Train", "Val", "Test")
MODES = {"raw": "Без масштабирования", "scaled": "StandardScaler"}
COLORS = ("#225ea8", "#248055", "#b54323")
BASELINE = "Инерционный ориентир y(t)"
CURVE_FORMS = ("quadratic", "cubic", "trend_2", "trend_3", "trend_4")


@dataclass
class Sample:
    x: np.ndarray
    y: np.ndarray
    t: np.ndarray


@dataclass
class Experiment:
    code: str
    name: str
    mode: str
    horizon: int
    params: dict
    predictions: dict
    candidates: list
    estimator: object = None
    count: int | None = None
    trend_count: int = 0
    history: list | None = None
    epoch: int | None = None


def load_data(path):
    with path.open("rb") as stream:
        workbook = load_workbook(stream, read_only=True, data_only=True)
        try:
            rows = workbook["Sheet1"].iter_rows(min_col=67, max_col=72, values_only=True)
            label, headers = next(rows), next(rows)
            if label[0] != "Вариант 12" or headers != (*FEATURES, "y"):
                raise ValueError(f"В BO:BT ожидался вариант 12 с заголовками a–e, y: {label}, {headers}")
            data = np.asarray(list(rows), dtype=float)
        finally:
            workbook.close()
    if data.shape[0] < 100 or not np.isfinite(data).all():
        raise ValueError("В выбранном блоке мало строк или есть пропуск/нечисловое значение.")
    return data


def make_samples(data, edges, horizon):
    samples = {}
    for split, start, end in zip(SPLITS, edges[:-1], edges[1:]):
        # И момент наблюдения X, и весь целевой вектор лежат внутри своего блока.
        t = np.arange(start, end - horizon)
        y = data[t[:, None] + np.arange(1, horizon + 1), -1]
        samples[split] = Sample(data[t, :-1], y, t)
    return samples


def prepare_inputs(samples, scaled):
    if not scaled:
        return {split: sample.x for split, sample in samples.items()}
    scaler = StandardScaler().fit(samples["Train"].x)
    return {split: scaler.transform(sample.x) for split, sample in samples.items()}


def scores(actual, predicted):
    """По каждой колонке отдельно. Pearson и R² не определены для нулевой дисперсии."""
    residual = actual - predicted
    actual_centered = actual - actual.mean(axis=0)
    predicted_centered = predicted - predicted.mean(axis=0)
    actual_ss = np.sum(actual_centered**2, axis=0)
    predicted_ss = np.sum(predicted_centered**2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = np.clip(
            np.sum(actual_centered * predicted_centered, axis=0) / np.sqrt(actual_ss * predicted_ss),
            -1, 1,
        )
        r2 = 1 - np.sum(residual**2, axis=0) / actual_ss
    correlation[(np.ptp(actual, axis=0) == 0) | (np.ptp(predicted, axis=0) == 0)] = np.nan
    return {
        "MAE": np.mean(np.abs(residual), axis=0),
        "MSE": np.mean(residual**2, axis=0),
        "Pearson r": correlation,
        "R²": r2,
    }


def finite_mean(values):
    valid = np.asarray(values)[np.isfinite(values)]
    return float(valid.mean()) if valid.size else float("nan")


class CurveRegression(RegressorMixin, BaseEstimator):
    """Гладкие формы для ряда с меняющимся наклоном, каждая включает a–e."""

    def __init__(self, form="quadratic", trend_index=1):
        self.form = form
        self.trend_index = trend_index

    def design(self, x):
        terms = [np.ones(len(x)), *x.T]
        if self.form == "quadratic":
            terms.extend((x**2).T)
        elif self.form == "cubic":
            terms.extend((x**2).T)
            terms.extend((x**3).T)
        else:
            trend = x[:, self.trend_index]
            degree = {"trend_2": 2, "trend_3": 3, "trend_4": 4}[self.form]
            terms.extend(trend**power for power in range(2, degree + 1))
        return np.column_stack(terms)

    def fit(self, x, y):
        design = self.design(x)

        def function(matrix, *coefficients):
            return matrix @ np.asarray(coefficients)

        initial = np.zeros(design.shape[1])
        initial[0] = y.mean()
        self.coefficients_, _ = curve_fit(
            function, design, y, p0=initial, jac=lambda matrix, *coefficients: matrix,
            maxfev=10000,
        )
        return self

    def predict(self, x):
        return self.design(x) @ self.coefficients_


def classical_methods(trend_index):
    return [
        ("1_4", "Парная линейная регрессия", LinearRegression(), {}),
        ("1_5", "Множественная линейная регрессия", LinearRegression(), {}),
        ("1_6", "Нелинейная регрессия", CurveRegression(trend_index=trend_index),
         {"form": CURVE_FORMS}),
        ("2_1", "KNN", KNeighborsRegressor(),
         {"n_neighbors": [1, 3, 5, 9, 15, 25], "weights": ["uniform", "distance"], "p": [1, 2]}),
        ("2_2", "SVM (SVR)", SVR(max_iter=100000),
         [{"kernel": ["linear"], "C": [0.01, 0.1, 1], "epsilon": [0.1, 0.5]},
          {"kernel": ["rbf"], "C": [1, 10, 100], "gamma": ["scale", 0.01, 0.1],
           "epsilon": [0.1, 0.5]}]),
        ("2_3", "Дерево решений", DecisionTreeRegressor(random_state=SEED),
         {"max_depth": [2, 3, 4, 6, 8], "min_samples_leaf": [2, 6, 15]}),
        ("3_1", "Random Forest", RandomForestRegressor(random_state=SEED, n_jobs=1),
         {"n_estimators": [60, 120], "max_depth": [3, 5, 8], "max_features": [0.6, 1.0]}),
        ("3_2", "Bagging", BaggingRegressor(random_state=SEED, n_jobs=1),
         {"n_estimators": [30, 80], "max_samples": [0.65, 1.0],
          "estimator": [DecisionTreeRegressor(max_depth=d, min_samples_leaf=4) for d in (3, 6, 9)]}),
        ("3_3", "Gradient Boosting", GradientBoostingRegressor(random_state=SEED),
         {"n_estimators": [60, 140, 240], "max_depth": [1, 2, 3], "learning_rate": [0.04, 0.12]}),
    ]


def fit_classical(code, name, model, grid, mode, inputs, samples):
    candidate_rows = []
    best = None
    y_train = samples["Train"].y[:, 0]
    y_val = samples["Val"].y
    for params in ParameterGrid(grid):
        candidate = clone(model).set_params(**params)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning, module="sklearn.svm")
            candidate.fit(inputs["Train"], y_train)
        if getattr(candidate, "fit_status_", 0):
            candidate_rows.append((params, None, None))
            continue
        prediction = candidate.predict(inputs["Val"]).reshape(-1, 1)
        mae = float(scores(y_val, prediction)["MAE"][0])
        candidate_rows.append((params, mae, None))
        if best is None or mae < best[0]:
            best = (mae, candidate, params)
    if best is None:
        raise RuntimeError(f"На Val отсутствует допустимая конфигурация для {name}.")
    _, model, params = best
    predicted = {split: model.predict(inputs[split]).reshape(-1, 1) for split in SPLITS}
    return Experiment(code, name, mode, 1, params, predicted, candidate_rows, estimator=model)


def network_candidates(code):
    if code == "4_1":
        shapes = [()]
        activations = ["Identity", "Softplus", "Tanh"]
    elif code == "4_2":
        shapes = [(16,), (32, 16)]
        activations = ["Tanh", "SiLU"]
    else:
        shapes = [(32, 32, 16), (48, 32, 16, 8)]
        activations = ["SiLU", "Tanh"]
    recipes = [
        ("Adam", "MSE", 0.006, 64),
        ("AdamW", "Huber", 0.012, 128),
        ("RMSprop", "MSE", 0.003, 128),
    ]
    for widths, activation, (optimizer, loss, lr, batch) in product(shapes, activations, recipes):
        yield dict(widths=widths, activation=activation, optimizer=optimizer, loss=loss,
                   learning_rate=lr, batch=batch)


class DenseForecast(nn.Module):
    def __init__(self, code, params, input_size, y_mean):
        super().__init__()
        activation = getattr(nn, params["activation"])
        horizon = len(y_mean)
        widths = (input_size, *params["widths"])
        layers = []
        for in_size, out_size in zip(widths, widths[1:]):
            layers.extend((nn.Linear(in_size, out_size), activation()))
        output = nn.Linear(widths[-1], horizon)
        nn.init.normal_(output.weight, std=0.005)
        nn.init.zeros_(output.bias)
        layers.append(output)
        if code == "4_1":
            layers.append(activation())
        self.layers = nn.Sequential(*layers)
        self.skip = nn.Linear(input_size, horizon, bias=False) if code == "4_3" else None
        if self.skip is not None:
            nn.init.zeros_(self.skip.weight)
        self.register_buffer("initial_level", y_mean)

    def forward(self, x):
        result = self.layers(x) + self.initial_level
        return result if self.skip is None else result + self.skip(x)


def fit_network_candidate(code, params, x, y, actual, trend):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    initial_level = (y["Train"] - trend["Train"]).mean(dim=0)
    model = DenseForecast(code, params, x["Train"].shape[1], initial_level)
    loss_fn = nn.MSELoss() if params["loss"] == "MSE" else nn.HuberLoss(delta=2.0)
    optimizer_class = getattr(torch.optim, params["optimizer"])
    optimizer = optimizer_class(model.parameters(), lr=params["learning_rate"])
    history = []
    best_state = None
    best_mae = float("inf")
    best_epoch = 0
    for epoch in range(1, 161):
        model.train()
        indices = torch.randperm(len(x["Train"]), generator=rng)
        for batch in indices.split(params["batch"]):
            optimizer.zero_grad()
            loss = loss_fn(model(x["Train"][batch]) + trend["Train"][batch], y["Train"][batch])
            loss.backward()
            optimizer.step()

        row = {}
        model.eval()
        with torch.no_grad():
            for split in ("Train", "Val"):
                predicted = model(x[split]) + trend[split]
                row[split] = {
                    "Loss": float(loss_fn(predicted, y[split])),
                    **{metric: finite_mean(values) for metric, values in
                       scores(actual[split], predicted.numpy().astype(float)).items()},
                }
        history.append(row)
        mae = row["Val"]["MAE"]
        if mae < best_mae:
            best_state = deepcopy(model.state_dict())
            best_mae, best_epoch = mae, epoch
        if epoch - best_epoch >= 24:
            break
    if best_state is None:
        raise RuntimeError(f"Сеть {code} не выдала конечную MAE на валидации: {params}")
    model.load_state_dict(best_state)
    return best_mae, best_epoch, model, history


def trend_candidates(inputs, samples, feature_index):
    results = []
    for form in CURVE_FORMS:
        regressions = [CurveRegression(form, feature_index).fit(inputs["Train"], target)
                       for target in samples["Train"].y.T]
        predictions = {
            split: np.column_stack([model.predict(inputs[split]) for model in regressions])
            for split in ("Train", "Val")
        }
        val_mae = finite_mean(scores(samples["Val"].y, predictions["Val"])["MAE"])
        results.append((val_mae, form, regressions, predictions))
    return sorted(results, key=lambda row: row[0])[:2]


def fit_network(code, name, mode, horizon, inputs, samples, feature_index):
    # Test впервые преобразуется в тензор после выбора архитектуры и эпохи.
    x = {split: torch.tensor(inputs[split], dtype=torch.float32) for split in ("Train", "Val")}
    actual = {split: samples[split].y for split in ("Train", "Val")}
    y = {split: torch.tensor(target, dtype=torch.float32) for split, target in actual.items()}
    zero = {split: torch.zeros_like(target) for split, target in y.items()}
    configurations = [(params, zero, None) for params in network_candidates(code)]
    if code == "4_3":
        # Проверяем глубокую сеть и глубокую поправку к тренду, обученному только на Train.
        for _, form, regressions, predicted_trend in trend_candidates(inputs, samples, feature_index):
            trend = {split: torch.tensor(values, dtype=torch.float32)
                     for split, values in predicted_trend.items()}
            for widths, activation, loss in [
                ((32, 32, 16), "SiLU", "Huber"),
                ((48, 32, 16, 8), "Tanh", "MSE"),
            ]:
                params = dict(widths=widths, activation=activation, optimizer="AdamW",
                              loss=loss, learning_rate=0.002, batch=128, trend=form,
                              trend_feature=FEATURES[feature_index])
                configurations.append((params, trend, regressions))
    candidates = []
    best = None
    for params, trend, regressions in configurations:
        mae, epoch, model, history = fit_network_candidate(code, params, x, y, actual, trend)
        candidates.append((params, mae, epoch))
        if best is None or mae < best[0]:
            best = (mae, epoch, model, history, params, trend, regressions)
    _, epoch, model, history, params, trend, regressions = best
    x["Test"] = torch.tensor(inputs["Test"], dtype=torch.float32)
    trend_count = 0
    if regressions is None:
        trend["Test"] = torch.zeros((len(x["Test"]), horizon))
    else:
        predicted = np.column_stack([reg.predict(inputs["Test"]) for reg in regressions])
        trend["Test"] = torch.tensor(predicted, dtype=torch.float32)
        trend_count = sum(len(reg.coefficients_) for reg in regressions)
    with torch.no_grad():
        predictions = {split: (model(x[split]) + trend[split]).numpy().astype(float)
                       for split in SPLITS}
    count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return Experiment(code, name, mode, horizon, params, predictions, candidates,
                      count=count, trend_count=trend_count, history=history, epoch=epoch)


def save_chart(fig, path):
    fig.savefig(path, dpi=135, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def decorate_time_axis(ax, edges):
    for i, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        ax.axvspan(start + 0.5, end + 0.5, color=COLORS[i], alpha=0.045, linewidth=0)
        if i:
            ax.axvline(start + 0.5, color="#52606d", ls=":", lw=0.9)
        ax.text((start + end + 1) / 2, 0.97, SPLITS[i], color=COLORS[i], ha="center",
                va="top", fontsize=9, transform=ax.get_xaxis_transform())
    ax.set_xlim(0.5, edges[-1] + 0.5)
    ax.margins(y=0.18)
    ax.grid(axis="y", alpha=0.2)


def plot_inputs(data, edges, correlation, graph_dir):
    fig, ax = plt.subplots(figsize=(11.5, 5), layout="constrained")
    steps = np.arange(1, len(data) + 1)
    for label, series in zip((*FEATURES, "y"), data.T):
        ax.plot(steps, series, label=label, lw=2 if label == "y" else 1.15)
    decorate_time_axis(ax, edges)
    ax.set(xlabel="Номер наблюдения", ylabel="Исходные значения",
           title="1.1–1.2. Исходные ряды и хронологическое разбиение")
    ax.legend(ncols=6, loc="upper left", bbox_to_anchor=(0, 0.91))
    save_chart(fig, graph_dir / "01_data_split.png")

    fig, ax = plt.subplots(figsize=(6.8, 5.7), layout="constrained")
    heatmap = ax.imshow(correlation, cmap="RdBu", vmin=-1, vmax=1)
    labels = (*FEATURES, "y(t+1)")
    ax.set(xticks=range(6), yticks=range(6), xticklabels=labels, yticklabels=labels,
           title="1.3. Корреляции Пирсона на Train")
    for i, j in product(range(6), repeat=2):
        value = correlation[i, j]
        ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                color="white" if abs(value) >= 0.7 else "#17212b")
    fig.colorbar(heatmap, ax=ax, label="Pearson r")
    save_chart(fig, graph_dir / "02_correlations_train.png")


def plot_forecasts(experiment, samples, edges, graph_dir, residual=False):
    horizon = experiment.horizon
    rows, cols = (1, 1) if horizon == 1 else (4, 2)
    fig, grid = plt.subplots(rows, cols, figsize=(12, 4.7 if horizon == 1 else 12.5),
                             sharex=True, squeeze=False, layout="constrained")
    for k, ax in enumerate(grid.flat):
        if k >= horizon:
            ax.set_visible(False)
            continue
        decorate_time_axis(ax, edges)
        if residual:
            ax.axhline(0, color="#384554", lw=0.8, ls="--")
        for split, color in zip(SPLITS, COLORS):
            sample = samples[split]
            actual = sample.y[:, k]
            predicted = experiment.predictions[split][:, k]
            target_step = sample.t + k + 2
            if residual:
                ax.plot(target_step, actual - predicted, color=color, lw=1.05, label=split)
            else:
                ax.plot(target_step, actual, color=color, lw=1.25, label=f"{split} факт")
                ax.plot(target_step, predicted, color=color, lw=1.25, ls="--",
                        alpha=0.86, label=f"{split} прогноз")
        if horizon > 1:
            ax.set_title(f"t + {k + 1}", loc="left")
        ax.set_ylabel("Факт − прогноз" if residual else "y")
    grid.flat[0].legend(loc="upper left", bbox_to_anchor=(0.005, 0.91), fontsize=8,
                        ncols=3 if horizon == 1 else 2, framealpha=0.92)
    fig.supxlabel("Номер наблюдения целевого значения")
    title = "Остатки" if residual else "Факт и прогноз"
    mode = MODES.get(experiment.mode, "Инерционный ориентир")
    fig.suptitle(f"{title} · {experiment.name} · {horizon} шаг(ов) · {mode}")
    folder = "residuals" if residual else "forecasts"
    save_chart(fig, graph_dir / folder / f"{experiment.code}_{experiment.mode}_h{horizon}.png")


def plot_approximation(experiment, samples, inputs, feature_index, graph_dir):
    fig, ax = plt.subplots(figsize=(10.5, 5), layout="constrained")
    train, test = samples["Train"], samples["Test"]
    if experiment.code == "1_4":
        train_axis = train.x[:, feature_index]
        test_axis = test.x[:, feature_index]
        all_inputs = np.concatenate([inputs[split] for split in SPLITS])
        evaluation = np.linspace(all_inputs.min(), all_inputs.max(), 350)
        domain = np.linspace(min(train_axis.min(), test_axis.min()),
                             max(train_axis.max(), test_axis.max()), 350)
        fitted = experiment.estimator.predict(evaluation[:, None])
        ax.plot(domain, fitted, color="#ca6927", lw=1.75, label="Аппроксимирующая функция")
        ax.set_xlabel(f"{FEATURES[feature_index]}(t), исходные единицы")
    else:
        train_axis = train.t + 2
        test_axis = test.t + 2
        for split in SPLITS:
            ax.plot(samples[split].t + 2, experiment.predictions[split][:, 0],
                    color="#ca6927", lw=1.35,
                    label="f(a(t), b(t), c(t), d(t), e(t)) по ряду" if split == "Train" else None)
        ax.set_xlabel("Номер наблюдения целевого значения")
    ax.scatter(train_axis, train.y[:, 0], label="Исходные данные Train", s=9,
               color="#225ea8", alpha=0.55)
    ax.scatter(test_axis, test.y[:, 0], label="Исходные данные Test", s=10,
               color="#b54323", alpha=0.62)
    ax.scatter(test_axis, experiment.predictions["Test"][:, 0], label="Прогноз Test",
               color="#248055", s=16, alpha=0.7, marker="x")
    ax.set(ylabel="y(t+1)", title=f"5.2. {experiment.name} · {MODES[experiment.mode]}")
    ax.grid(alpha=0.16)
    ax.legend(loc="best")
    save_chart(fig, graph_dir / "approximation" / f"{experiment.code}_{experiment.mode}.png")


def plot_decision_diagram(experiment, graph_dir):
    estimator = experiment.estimator
    tree = {
        "2_3": lambda: estimator,
        "3_1": lambda: estimator.estimators_[0],
        "3_2": lambda: estimator.estimators_[0],
        "3_3": lambda: estimator.estimators_[0, 0],
    }[experiment.code]()
    features = FEATURES
    if experiment.code == "3_2":
        features = [FEATURES[i] for i in estimator.estimators_features_[0]]
    depth = min(3, tree.get_depth())
    fig, ax = plt.subplots(figsize=(19, 7.5), layout="constrained")
    plot_tree(tree, max_depth=depth, feature_names=features, filled=True, rounded=True,
              precision=3, impurity=False, fontsize=8, ax=ax)
    description = {"2_3": "Обученное дерево", "3_1": "Дерево №1 леса",
                   "3_2": "Дерево №1 бэггинга", "3_3": "Дерево первой итерации (поправка)"}[experiment.code]
    limits = f" · уровни 0–{depth} из 0–{tree.get_depth()}" if depth < tree.get_depth() else ""
    units = " · пороги в единицах StandardScaler" if experiment.mode == "scaled" else ""
    ax.set_title(f"5.3. {experiment.name} · {description}{limits}{units}")
    save_chart(fig, graph_dir / "trees" / f"{experiment.code}_{experiment.mode}.png")


def plot_learning(experiment, graph_dir):
    fig, grid = plt.subplots(2, 3, figsize=(13, 6.7), layout="constrained")
    for metric, ax in zip(("Loss", "MAE", "MSE", "Pearson r", "R²"), grid.flat):
        epochs = np.arange(1, len(experiment.history) + 1)
        for split, color in zip(SPLITS[:2], COLORS):
            ax.plot(epochs, [row[split][metric] for row in experiment.history],
                    color=color, linewidth=1.25, label=split)
        ax.axvline(experiment.epoch, color="#465464", ls="--", lw=0.9, label="Выбранная эпоха")
        ax.set(xlabel="Эпоха", title=metric if metric != "Loss" else f"Loss ({experiment.params['loss']})")
        if metric in {"Loss", "MAE", "MSE"}:
            ax.set_yscale("symlog", linthresh=0.1)
        ax.grid(alpha=0.18)
    grid.flat[-1].axis("off")
    handles, labels = grid.flat[0].get_legend_handles_labels()
    grid.flat[-1].legend(handles, labels, loc="center")
    fig.suptitle(f"{experiment.name} · {experiment.horizon} шаг(ов) · "
                 f"{MODES[experiment.mode]} · {experiment.count} параметров сети")
    save_chart(fig, graph_dir / "learning" /
               f"{experiment.code}_{experiment.mode}_h{experiment.horizon}.png")


def metric_values(metrics):
    return [finite_mean(values) for values in metrics.values()]


def metric_rows(experiments, all_samples):
    overview = []
    details = []
    for exp in experiments:
        width = exp.horizon
        for split, sample in all_samples[width].items():
            predicted = exp.predictions[split]
            if predicted.shape != sample.y.shape or not np.isfinite(predicted).all():
                raise RuntimeError(f"Некорректный прогноз: {exp.name} {exp.mode} h={width} {split}")
            metrics = scores(sample.y, predicted)
            key = [exp.code.replace("_", "."), exp.name, MODES.get(exp.mode, "Ориентир"), width]
            overview.append([*key, split, len(sample.t), *metric_values(metrics)])
            for step in range(1, width + 1):
                details.append([*key, split, step, len(sample.t),
                                *[float(values[step - 1]) for values in metrics.values()]])
    return overview, details


def parameters_text(params):
    return ", ".join(f"{key}={value}" for key, value in params.items()) or "Без гиперпараметров"


def add_sheet(book, title, headers, rows, widths, decimals=()):
    sheet = book.create_sheet(title)
    sheet.append(headers)
    for row in rows:
        sheet.append([None if isinstance(value, float) and not np.isfinite(value) else value
                      for value in row])
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.sheet_view.showGridLines = False
    sheet.row_dimensions[1].height = 23
    for cell in sheet[1]:
        cell.font = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
        cell.fill = PatternFill("solid", fgColor="274661")
        cell.alignment = Alignment(vertical="center")
    for i, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(i)].width = width
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name="Calibri", size=11, color="17212B")
            cell.alignment = Alignment(vertical="center")
            if cell.row % 2 == 0:
                cell.fill = PatternFill("solid", fgColor="EFF4F8")
            if cell.column in decimals:
                cell.number_format = "0.0000"
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 0
    sheet.print_title_rows = "1:1"
    return sheet


def save_workbook(path, experiments, overview, details, all_samples, paired_feature):
    book = Workbook()
    book.remove(book.active)
    headers = ["Пункт", "Модель", "Режим", "Горизонт", "Выборка"]
    metrics = ["MAE", "MSE", "Pearson r", "R²"]
    widths = [9, 37, 26, 12, 12]
    test = sorted((row for row in overview if row[4] == "Test"),
                  key=lambda row: (row[3], row[6]))
    add_sheet(book, "Сравнение Test", [*headers, "Примеров", *metrics], test,
              [*widths, 12, 13, 15, 13, 13], range(7, 11))
    lookup = {(row[0], row[2], row[3]): row for row in test if row[0] != "—"}
    scale_effect = []
    for exp in experiments:
        if exp.mode != "raw":
            continue
        code = exp.code.replace("_", ".")
        raw = lookup[code, MODES["raw"], exp.horizon]
        scaled = lookup[code, MODES["scaled"], exp.horizon]
        scale_effect.append([code, exp.name, exp.horizon, raw[6], scaled[6], scaled[6] - raw[6],
                             raw[7], scaled[7], raw[8], scaled[8]])
    add_sheet(book, "Эффект масштабирования",
              ["Пункт", "Модель", "Горизонт", "MAE без", "MAE со", "Δ MAE (со − без)",
               "MSE без", "MSE со", "r без", "r со"], scale_effect,
              [9, 37, 12, 15, 15, 20, 15, 15, 13, 13], range(4, 11))
    add_sheet(book, "По шагам и выборкам", [*headers, "Шаг t+k", "Примеров", *metrics], details,
              [*widths, 12, 12, 13, 15, 13, 13], range(8, 12))

    tuning = []
    neural = []
    for exp in experiments:
        mode = MODES.get(exp.mode)
        code = exp.code.replace("_", ".")
        for params, mae, epoch in exp.candidates:
            selection = "Не сошлась" if mae is None else ("Да" if params == exp.params else "")
            tuning.append([code, exp.name, mode, exp.horizon, mae, epoch,
                           selection, parameters_text(params)])
        if exp.count is not None:
            neural.append([code, exp.name, mode, exp.horizon, exp.count, exp.trend_count, exp.epoch,
                           parameters_text(exp.params)])
    add_sheet(book, "Подбор на Val",
              [*headers[:4], "MAE Val", "Эпоха", "Выбор", "Гиперпараметры"], tuning,
              [*widths[:4], 13, 12, 16, 135], [5])
    add_sheet(book, "Параметры сетей",
              [*headers[:4], "Весов сети", "Коэф. тренда", "Эпоха", "Выбранная конфигурация"], neural,
              [*widths[:4], 14, 17, 12, 135])
    split_rows = []
    for horizon, samples in all_samples.items():
        for split, sample in samples.items():
            split_rows.append([horizon, split, len(sample.t), int(sample.t[0] + 3),
                               int(sample.t[-1] + 3), int(sample.t[0] + 4),
                               int(sample.t[-1] + horizon + 3)])
    add_sheet(book, "Разбиение",
              ["Горизонт", "Выборка", "Примеров", "X первая строка Excel", "X последняя строка Excel",
               "Y первая строка Excel", "Y последняя строка Excel"], split_rows,
              [12, 13, 14, 25, 28, 25, 28])
    add_sheet(book, "Методика", ["Параметр", "Значение"], [
        ["Источник", "Lab3_Dataset.xlsx, Sheet1, BO:BT, вариант 12"],
        ["Признаки и цель", f"a, b, c, d, e → y. Парный признак — {paired_feature}."],
        ["Момент прогноза", "По X(t) предсказывается вектор y(t+1)…y(t+H), без входов из будущего."],
        ["Границы", "Сначала 60/20/20 по исходным строкам, затем сдвиги внутри каждого блока."],
        ["Критерий Val", "Минимум MAE, усреднённой по шагам горизонта. Оценка Test после выбора."],
        ["Масштабирование", "StandardScaler для X, fit на Train. y в исходных единицах в обоих режимах."],
        ["Глубокая сеть с трендом", "Коэффициенты тренда оценены на Train и фиксированы при обучении сети остатка."],
        ["Среднее по горизонту", "Среднее отдельных метрик шагов. Pearson r и R² усредняются по определённым значениям."],
        ["Пустая ячейка метрики", "Pearson r не определён для константы. R² не определён при нулевой дисперсии факта."],
        ["Инерционный ориентир", "Использует измеренное y(t) и повторяет его для каждого будущего шага."],
    ], [28, 112])
    book.save(path)


def save_conclusions(path, data, edges, correlation, paired_feature, experiments, overview, details):
    test = [row for row in overview if row[4] == "Test"]
    lines = [
        "Лабораторная работа 3. Регрессия и прогнозирование",
        "",
        "1.1–1.6. Данные и базовые модели",
        f"Вариант 12, лист Sheet1, столбцы BO:BT, {len(data)} наблюдений со строки Excel 3. "
        "Признаки a–e, цель y. Порядок строк принят за порядок времени.",
        "Границы выбраны до формирования прогноза. Train — наблюдения "
        f"1–{edges[1]}, Val — {edges[1] + 1}–{edges[2]}, Test — {edges[2] + 1}–{edges[3]}. "
        "Вход и весь целевой вектор лежат внутри своего блока. В каждом блоке отброшены "
        "последние H моментов запуска прогноза, у которых горизонт выходит за границу.",
        f"Парный признак {paired_feature} выбран по максимальному |r| с y(t+1) на Train "
        f"(r = {correlation[FEATURES.index(paired_feature), -1]:.4f}). Множественная регрессия "
        "использует все пять входов. Сильные взаимные корреляции ряда признаков означают, "
        "что коэффициенты регрессии нельзя напрямую трактовать как независимую важность признаков.",
        "На Train у y плавный тренд с меняющимся наклоном, поэтому для curve_fit проверены "
        "аддитивные полиномы второй и третьей степени по всем входам и полиномы до четвёртой "
        "степени по парному признаку с линейным вкладом всех a–e. Форму выбрала MAE на Val.",
        "",
        "2.1–4.3. Обучение и подбор",
        "KNN, SVR, дерево, лес, бэггинг и бустинг обучены для y(t+1). Три сети PyTorch обучены "
        "отдельно для y(t+1) и прямого вектора y(t+1)…y(t+7). Глубокая сеть имеет линейную "
        "ветвь и три или четыре скрытых слоя. Также проверена гибридная архитектура, где "
        "глубокая сеть учит остаток к полиномиальному тренду. Для каждого шага тренд оценён "
        "на Train и фиксирован при обучении сети. Две формы тренда допущены к обучению "
        "гибридных сетей по MAE на Val. Веса всех "
        "моделей обучены на Train. Архитектуры, параметры и эпохи выбраны по минимуму MAE на Val "
        "из проверенных вариантов. Для H=7 критерий — среднее MAE семи шагов.",
        "В режиме StandardScaler только X стандартизируется параметрами Train для каждого H. "
        "Цель и метрики остаются в исходных единицах. Сети в обоих режимах стартуют от среднего "
        "целевого уровня Train. Параметры для двух режимов подбирались независимо.",
        "",
        "5.1–5.5. Графики и таблица",
        "graphs содержит исходные ряды, корреляции, факт/прогноз, остатки (факт − прогноз), "
        "аппроксимации, диаграммы деревьев и кривые обучения. Для ансамбля показано первое "
        "дерево, для бустинга — дерево первой поправки. В высоких деревьях показаны верхние "
        "уровни с указанием глубины. results_Comparison.xlsx содержит метрики Test, "
        "сравнение масштабирования, метрики по шагам и выборкам и все варианты подбора.",
        "",
        "5.6. Сравнение на Test",
    ]
    for horizon in (1, 7):
        baseline = next(row for row in test if row[1] == BASELINE and row[3] == horizon)
        lines.append(f"H={horizon}. Инерционный ориентир с доступным y(t) имеет MAE {baseline[6]:.3f}.")
        for mode in MODES.values():
            ranked = sorted((row for row in test if row[3] == horizon and row[2] == mode),
                            key=lambda row: row[6])
            best, worst = ranked[0], ranked[-1]
            weakest = f"Pearson r {worst[8]:.3f}" if np.isfinite(worst[8]) else "Pearson r не определён"
            lines.append(
                f"  {mode}. Минимум MAE у «{best[1]}» ({best[6]:.3f}, MSE {best[7]:.3f}). "
                f"Максимум у «{worst[1]}» ({worst[6]:.3f}, MSE {worst[7]:.3f}, {weakest})."
            )
            deep = next(row for row in ranked if row[0] == "4.3")
            mlp = next(row for row in ranked if row[0] == "4.2")
            comparison = f"Глубокая сеть — MAE {deep[6]:.3f}, MLP — {mlp[6]:.3f}."
            if horizon == 1:
                ensemble = min((row for row in ranked if row[0].startswith("3.")),
                               key=lambda row: row[6])
                comparison += f" Лучший ансамбль ({ensemble[1]}) — {ensemble[6]:.3f}."
            lines.append(f"    {comparison}")
        for code in ("4.1", "4.2", "4.3"):
            runs = [row for row in test if row[0] == code and row[3] == horizon]
            raw, scaled = (next(row for row in runs if row[2] == mode) for mode in MODES.values())
            raw_net, scaled_net = (
                next(exp for exp in experiments if exp.code.replace("_", ".") == code
                     and exp.horizon == horizon and exp.mode == mode) for mode in MODES
            )
            extra = ""
            if horizon == 7:
                seventh = [row for row in details if row[0] == code and row[3] == 7
                           and row[4] == "Test" and row[5] == 7]
                seventh_raw, seventh_scaled = (
                    next(row[7] for row in seventh if row[2] == mode) for mode in MODES.values()
                )
                extra = f" MAE только на t+7 — {seventh_raw:.3f} и {seventh_scaled:.3f}."
            trend = ""
            if raw_net.trend_count or scaled_net.trend_count:
                trend = f" Фиксированных коэффициентов тренда — {raw_net.trend_count}/{scaled_net.trend_count}."
            lines.append(f"  {raw[1]}. Параметров сети без/со шкалированием — "
                         f"{raw_net.count}/{scaled_net.count}.{trend} "
                         f"MAE — {raw[6]:.3f}/{scaled[6]:.3f}.{extra}")

    paired = []
    for row in test:
        if row[2] == MODES["raw"]:
            scaled = next(other for other in test if other[0] == row[0] and other[3] == row[3]
                          and other[2] == MODES["scaled"])
            paired.append((scaled[6] - row[6], row[1], row[3]))
    better = sum(diff < -0.0001 for diff, _, _ in paired)
    worse = sum(diff > 0.0001 for diff, _, _ in paired)
    min_diff, min_name, min_horizon = min(paired)
    max_diff, max_name, max_horizon = max(paired)
    lines.extend([
        "",
        f"Стандартизация снизила тестовую MAE в {better} из {len(paired)} сравнений, "
        f"повысила в {worse}, ещё в {len(paired) - better - worse} разница в пределах 0.0001. "
        f"Наибольшее снижение у «{min_name}» (H={min_horizon}, Δ {min_diff:+.3f}), "
        f"наибольший рост у «{max_name}» (H={max_horizon}, Δ {max_diff:+.3f}). "
        "Эти различия включают влияние повторного подбора конфигураций на Val.",
    ])
    train_span = data[:edges[1], -1]
    test_span = data[edges[2]:, -1]
    spans = {}
    for code in ("2_1", "2_3", "3_1", "3_2", "3_3", "4_3"):
        spans[code] = max(np.ptp(exp.predictions["Test"][:, 0]) for exp in experiments
                          if exp.code == code and exp.horizon == 1)
    lines.extend([
        f"Ряд меняет режим. На Train y лежит в диапазоне {train_span.min():.2f}…{train_span.max():.2f}, "
        f"на Test — {test_span.min():.2f}…{test_span.max():.2f}. "
        "Крайние будущие значения требуют экстраполяции. Из-за усреднения ближайших обучающих "
        "значений или попадания в крайние листья локальные методы склонны к плато.",
        f"Максимальный размах одношагового прогноза на Test между режимами у KNN "
        f"{spans['2_1']:.2f}, у дерева {spans['2_3']:.2f}, у леса {spans['3_1']:.2f}, "
        f"у бэггинга {spans['3_2']:.2f}, у бустинга {spans['3_3']:.2f}. "
        f"Размах фактического ряда Test составляет {np.ptp(test_span):.2f}. "
        "При постоянном прогнозе коэффициент Пирсона не определён и в Excel оставлен пустым.",
        "MAE оценивает типичный абсолютный промах, MSE сильнее реагирует на крупные ошибки, "
        "а высокий Pearson r сам по себе допускает неверный масштаб и смещение прогноза. "
        "Ранжирование выше выполнено по MAE. Выводы относятся к одному хронологическому "
        "разбиению и фиксированному seed 42, без оценки устойчивости на других рядах.",
        "",
        "Повторный запуск",
        "Из папки лабораторной выполнить python run_lab.py в Python 3.11+ с numpy, scipy, "
        "scikit-learn, matplotlib, openpyxl и torch. Скрипт находит датасет рядом с собой. "
        "Таблица, выводы и графики обновляются после нового расчёта.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def run(dataset, output_dir):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = load_data(dataset)
    edges = [0, int(len(data) * 0.6), int(len(data) * 0.8), len(data)]
    all_samples = {horizon: make_samples(data, edges, horizon) for horizon in (1, 7)}
    train = all_samples[1]["Train"]
    correlation = np.corrcoef(np.column_stack((train.x, train.y)), rowvar=False)
    paired_index = int(np.nanargmax(abs(correlation[:-1, -1])))
    paired_feature = FEATURES[paired_index]
    print(f"Вариант 12, наблюдений: {len(data)}. Парный признак: {paired_feature}.", flush=True)

    experiments = []
    for mode in MODES:
        samples = all_samples[1]
        inputs = prepare_inputs(samples, scaled=mode == "scaled")
        print(f"1–3. {MODES[mode]}", flush=True)
        for code, name, model, grid in classical_methods(paired_index):
            print(f"  {code.replace('_', '.')} {name}", flush=True)
            selected = {split: x[:, [paired_index]] for split, x in inputs.items()} if code == "1_4" else inputs
            experiments.append(fit_classical(code, name, model, grid, mode, selected, samples))
        for horizon, samples in all_samples.items():
            inputs = prepare_inputs(samples, scaled=mode == "scaled")
            for code, name in (("4_1", "Однослойный персептрон"),
                               ("4_2", "Многослойный персептрон"),
                               ("4_3", "Глубокая сеть")):
                print(f"{code.replace('_', '.')} {name}, H={horizon}, {MODES[mode]}", flush=True)
                experiments.append(fit_network(code, name, mode, horizon, inputs, samples, paired_index))
    for horizon, samples in all_samples.items():
        predictions = {split: np.repeat(data[sample.t, -1, None], horizon, axis=1)
                       for split, sample in samples.items()}
        experiments.append(Experiment("—", BASELINE, "baseline", horizon, {}, predictions, []))

    overview, details = metric_rows(experiments, all_samples)
    print("5. Построение графиков и экспорт Excel", flush=True)
    graph_dir = output_dir / "graphs"
    for folder in ("forecasts", "residuals", "approximation", "trees", "learning"):
        (graph_dir / folder).mkdir(parents=True, exist_ok=True)
    plot_inputs(data, edges, correlation, graph_dir)
    for exp in experiments:
        samples = all_samples[exp.horizon]
        plot_forecasts(exp, samples, edges, graph_dir)
        plot_forecasts(exp, samples, edges, graph_dir, residual=True)
        if exp.code in {"1_4", "1_5", "1_6"}:
            inputs = prepare_inputs(samples, scaled=exp.mode == "scaled")
            if exp.code == "1_4":
                inputs = {split: x[:, [paired_index]] for split, x in inputs.items()}
            plot_approximation(exp, samples, inputs, paired_index, graph_dir)
        if exp.code in {"2_3", "3_1", "3_2", "3_3"}:
            plot_decision_diagram(exp, graph_dir)
        if exp.history is not None:
            plot_learning(exp, graph_dir)
    save_workbook(output_dir / "results_Comparison.xlsx", experiments, overview, details,
                  all_samples, paired_feature)
    save_conclusions(output_dir / "conclusions.txt", data, edges, correlation,
                     paired_feature, experiments, overview, details)
    print(f"Готово. Результаты: {output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "Lab3_Dataset.xlsx",
                        help="путь к исходной книге Excel")
    parser.add_argument("--output-dir", type=Path, default=ROOT, help="папка результатов")
    args = parser.parse_args()
    run(args.dataset.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
