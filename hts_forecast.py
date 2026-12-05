"""Иерархический прогноз продаж сумок, Online Retail (UCI).

Загрузка данных, иерархия, модели, согласование, бэктест, метрики и графики.
Прогноз из точки T строится только по неделям 0..T-1.
"""

from __future__ import annotations

import urllib.request
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

DATA_URLS = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx",
    "https://archive.ics.uci.edu/static/public/352/online+retail.zip",
)
XLSX_NAME = "Online Retail.xlsx"

TARGET = "85099B"  # JUMBO BAG RED RETROSPOT, товар из ДЗ 1 и ДЗ 2
TOTAL = "Все сумки"

# Группы товаров: тип сумки определяется по описанию товара.
GROUP_PATTERNS = {
    "JUMBO BAG": r"JUMBO\s+BAG",
    "LUNCH BAG": r"LUNCH\s+BAG",
    "CHARLOTTE BAG": r"CHARLOTTE\s+BAG",
}

# Недельный ряд (неделя Вс-Сб) как в ДЗ 2: первая полная неделя после рождественских
# каникул и последняя полная неделя перед обрывом данных 09.12.2011.
WEEKLY_RANGE = ("2011-01-08", "2011-12-03")
N_INIT = 24       # начальная обучающая часть: 24 недели, до 18.06.2011
H = 8             # горизонт: 1..8 недель
# Конечные товары отбираем только по январю-маю 2011, тестовые недели при этом не видны.
SELECTION_PERIOD = ("2011-01-08", "2011-05-31")
MIN_ACTIVE = 0.8  # товар продавался хотя бы в 80% недель этого периода

UNIT = "Продажи, шт."


# ---------------------------------------------------------------------------
# 1. Загрузка и очистка (из ДЗ 1)
# ---------------------------------------------------------------------------

def download_dataset(data_dir: str | Path) -> Path:
    """Скачивает Online Retail.xlsx в data_dir, если его там ещё нет."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    xlsx = data_dir / XLSX_NAME
    if xlsx.exists():
        return xlsx
    for url in DATA_URLS:
        target = data_dir / Path(url).name.replace("%20", " ")
        try:
            urllib.request.urlretrieve(url, target)
        except OSError:
            continue
        if target.suffix == ".zip":
            with zipfile.ZipFile(target) as zf:
                zf.extract(XLSX_NAME, data_dir)
        if xlsx.exists():
            return xlsx
    raise RuntimeError(f"Не удалось скачать датасет; положите {XLSX_NAME} в {data_dir} вручную")


def load_transactions(xlsx_path: str | Path) -> pd.DataFrame:
    """Читает Excel (около 10 с) и кэширует его в pickle рядом."""
    xlsx_path = Path(xlsx_path)
    cache = xlsx_path.with_suffix(".pkl")
    if cache.exists() and cache.stat().st_mtime >= xlsx_path.stat().st_mtime:
        return pd.read_pickle(cache)
    df = pd.read_excel(xlsx_path, dtype={"InvoiceNo": str, "StockCode": str})
    df["StockCode"] = df["StockCode"].str.strip().str.upper()
    df["Description"] = df["Description"].astype("string").str.strip()
    df.to_pickle(cache)
    return df


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Убирает отменённые счета (номер на C), возвраты (Quantity <= 0) и нулевые цены."""
    drop = df["InvoiceNo"].str.startswith("C") | (df["Quantity"] <= 0) | (df["UnitPrice"] <= 0)
    clean = df.loc[~drop].copy()
    clean["Date"] = clean["InvoiceDate"].dt.normalize()
    return clean


# ---------------------------------------------------------------------------
# 2. Иерархия
# ---------------------------------------------------------------------------

def product_groups(clean: pd.DataFrame, patterns: dict[str, str] = GROUP_PATTERNS) -> pd.DataFrame:
    """Товары трёх типов сумок. Тип берётся по самому частому описанию товара."""
    desc = clean.groupby("StockCode")["Description"].agg(lambda s: s.value_counts().index[0])
    group = pd.Series(pd.NA, index=desc.index, dtype=object)
    for name, pat in patterns.items():
        hit = desc.str.contains(pat, regex=True, na=False)
        if (hit & group.notna()).any():
            raise ValueError(f"товар попал в две группы: {desc[hit & group.notna()].tolist()}")
        group[hit] = name
    out = pd.DataFrame({"группа": group, "описание": desc}).dropna(subset=["группа"])
    return out.sort_values(["группа", "описание"])


def weekly_sales(clean: pd.DataFrame, codes, lo: str = WEEKLY_RANGE[0],
                 hi: str = WEEKLY_RANGE[1]) -> pd.DataFrame:
    """Продажи товаров по неделям (Вс-Сб). Неделя без продаж = 0."""
    part = clean[clean["StockCode"].isin(list(codes))]
    w = (part.groupby([pd.Grouper(key="Date", freq="W-SAT"), "StockCode"])["Quantity"]
         .sum().unstack())
    idx = pd.date_range(lo, hi, freq="W-SAT", name="Неделя")
    return w.reindex(index=idx, columns=list(codes)).fillna(0.0).astype(float)


def select_leaves(weekly: pd.DataFrame, groups: pd.DataFrame, period=SELECTION_PERIOD,
                  min_active: float = MIN_ACTIVE) -> pd.DataFrame:
    """Товары, которые продавались в >= 80% недель января-мая, идут отдельными листьями,
    остальные товары группы складываются в лист «прочие».
    """
    part = weekly.loc[period[0]:period[1]]
    active = (part > 0).mean()
    out = groups.copy()
    out["доля недель с продажами (янв-май)"] = active.reindex(out.index).fillna(0.0).round(3)
    out["продажи за год"] = weekly.sum().reindex(out.index).fillna(0).astype(int)
    keep = out["доля недель с продажами (янв-май)"] >= min_active
    out["лист"] = np.where(keep, out.index, "прочие " + out["группа"])
    return out.sort_values(["группа", "продажи за год"], ascending=[True, False])


@dataclass
class Hierarchy:
    """Иерархия итог -> группы -> листья.

    Порядок узлов: итог, группы, листья. S - суммирующая матрица, все ряды = S @ листья.
    """
    leaf_group: pd.Series  # лист -> группа
    total: str = TOTAL
    labels: dict[str, str] = field(default_factory=dict)  # лист -> подпись для графиков

    def __post_init__(self):
        self.groups = list(dict.fromkeys(self.leaf_group.values))
        self.leaves = list(self.leaf_group.index)
        self.nodes = [self.total] + self.groups + self.leaves
        self.level = np.array([0] + [1] * len(self.groups) + [2] * len(self.leaves))
        self.parent = {g: self.total for g in self.groups} | dict(self.leaf_group.items())
        nb = len(self.leaves)
        rows = [np.ones(nb)]
        for g in self.groups:
            rows.append((self.leaf_group.to_numpy() == g).astype(float))
        self.S = np.vstack(rows + [np.eye(nb)])

    @classmethod
    def from_leaf_table(cls, table: pd.DataFrame) -> "Hierarchy":
        lg = table.drop_duplicates("лист").set_index("лист")["группа"]
        # порядок листьев: по группам, внутри группы как в таблице, лист «прочие» последним
        order = sorted(lg.index, key=lambda k: (list(GROUP_PATTERNS).index(lg[k]), k.startswith("прочие")))
        labels = {}
        for code, row in table.iterrows():
            if row["лист"] == code:
                labels[code] = f"{code} {row['описание']}"
        for leaf in order:
            labels.setdefault(leaf, leaf)
        return cls(lg[order], labels=labels)

    @property
    def n(self) -> int:
        return len(self.nodes)

    @property
    def n_bottom(self) -> int:
        return len(self.leaves)

    def label(self, node: str) -> str:
        return self.labels.get(node, node)

    def children(self, node: str) -> list[str]:
        return [k for k, p in self.parent.items() if p == node]

    def bottom(self, weekly: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
        """Ряды листьев: продажи товаров, сложенные по столбцу «лист»."""
        leaf_of = table["лист"]
        return weekly[leaf_of.index].T.groupby(leaf_of).sum().T[self.leaves]

    def aggregate(self, bottom: pd.DataFrame) -> pd.DataFrame:
        """Все узлы иерархии: S @ листья."""
        vals = bottom[self.leaves].to_numpy() @ self.S.T
        return pd.DataFrame(vals, index=bottom.index, columns=self.nodes)

    def structure(self) -> pd.DataFrame:
        """Таблица узлов: уровень, родитель, число листьев под узлом."""
        rows = []
        for i, node in enumerate(self.nodes):
            rows.append({"узел": node, "уровень": int(self.level[i]),
                         "родитель": self.parent.get(node, "-"),
                         "листьев под узлом": int(self.S[i].sum()),
                         "описание": self.label(node) if self.level[i] == 2 else ""})
        return pd.DataFrame(rows).set_index("узел")

    def coherence_errors(self, values: np.ndarray) -> np.ndarray:
        """|родитель - сумма детей| для каждого родителя. values: (..., n узлов)."""
        values = np.asarray(values, dtype=float)
        out = []
        for parent in [self.total] + self.groups:
            i = self.nodes.index(parent)
            kids = [self.nodes.index(c) for c in self.children(parent)]
            out.append(np.abs(values[..., i] - values[..., kids].sum(axis=-1)))
        return np.stack(out, axis=-1)


def direct_aggregates(clean: pd.DataFrame, table: pd.DataFrame, h: Hierarchy) -> pd.DataFrame:
    """Ряды групп и итога, посчитанные прямо из транзакций (без матрицы S), для проверки."""
    part = clean[clean["StockCode"].isin(table.index)].copy()
    part["группа"] = part["StockCode"].map(table["группа"])
    idx = pd.date_range(*WEEKLY_RANGE, freq="W-SAT", name="Неделя")
    g = (part.groupby([pd.Grouper(key="Date", freq="W-SAT"), "группа"])["Quantity"].sum()
         .unstack().reindex(index=idx, columns=h.groups).fillna(0.0))
    t = part.groupby(pd.Grouper(key="Date", freq="W-SAT"))["Quantity"].sum().reindex(idx).fillna(0.0)
    return pd.concat([t.rename(h.total), g], axis=1)


def coherence_report(all_nodes: pd.DataFrame, direct: pd.DataFrame, h: Hierarchy) -> pd.DataFrame:
    """Сверка исходных рядов: родитель = сумма детей, и S @ листья = прямой подсчёт."""
    err = h.coherence_errors(all_nodes.to_numpy())
    rows = []
    for k, parent in enumerate([h.total] + h.groups):
        rows.append({"родитель": parent, "детей": len(h.children(parent)),
                     "макс |родитель - сумма детей|": float(err[:, k].max()),
                     "макс |S @ листья - прямой подсчёт|":
                         float((all_nodes[parent] - direct[parent]).abs().max()),
                     "продажи за период": int(all_nodes[parent].sum())})
    return pd.DataFrame(rows).set_index("родитель")


def index_report(all_nodes: pd.DataFrame) -> pd.DataFrame:
    """Проверка временного индекса: у всех рядов один индекс, шаг 7 дней, без пропусков."""
    idx = all_nodes.index
    steps = pd.Series(idx[1:] - idx[:-1]).dt.days
    return pd.DataFrame([{
        "рядов": all_nodes.shape[1], "недель": len(idx), "начало": idx[0].date(),
        "конец": idx[-1].date(), "частота": idx.freqstr,
        "индекс возрастает": bool(idx.is_monotonic_increasing),
        "дублей": int(idx.duplicated().sum()), "шаг в днях (мин/макс)": f"{steps.min()}/{steps.max()}",
        "NaN": int(all_nodes.isna().sum().sum()),
        "нулевых значений": int((all_nodes == 0).sum().sum()),
        "конец начального обучения": idx[N_INIT - 1].date(),
    }])


# ---------------------------------------------------------------------------
# 3. Базовые модели (из ДЗ 2)
# ---------------------------------------------------------------------------

class Forecaster:
    """Базовая модель. Каждый узел прогнозируется отдельно.

    forecast(Y, T) обучается на строках 0..T-1 и возвращает прогноз (H, n узлов)
    и остатки на шаг вперёд на обучении (m, n узлов), они нужны WLS-var и MinT.
    """
    name = "?"

    def select(self, Y: np.ndarray) -> None:
        pass

    def forecast(self, Y: np.ndarray, T: int, H: int = H) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class Naive(Forecaster):
    """Последнее значение на все шаги вперёд."""
    name = "Наивная"

    def forecast(self, Y, T, H=H):
        fc = np.repeat(Y[T - 1][None, :], H, axis=0)
        resid = Y[1:T] - Y[:T - 1]
        return fc, resid


class ETS(Forecaster):
    """ETS(A,N,N) или ETS(A,Ad,N) для каждого узла, выбор по AICc на первых 24 неделях.

    На исходной шкале, а не на log(1 + x), чтобы прогноз был средним и его можно было
    складывать по иерархии.
    """
    name = "ETS"

    def __init__(self):
        self.configs: list[dict] = []
        self.table: pd.DataFrame | None = None

    CANDIDATES = ({"trend": None}, {"trend": "add", "damped_trend": True})

    @staticmethod
    def _fit(y, cfg):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ETSModel(pd.Series(y), error="add", **cfg).fit(disp=False, maxiter=1000)

    @staticmethod
    def label(cfg):
        return "ETS(A,Ad,N)" if cfg.get("trend") else "ETS(A,N,N)"

    def select(self, Y):
        self.configs, rows = [], []
        for j in range(Y.shape[1]):
            aicc = []
            for cfg in self.CANDIDATES:
                try:
                    aicc.append(self._fit(Y[:N_INIT, j], cfg).aicc)
                except Exception:
                    aicc.append(np.inf)
            best = int(np.argmin(aicc))
            self.configs.append(self.CANDIDATES[best])
            rows.append({"AICc ETS(A,N,N)": aicc[0], "AICc ETS(A,Ad,N)": aicc[1],
                         "выбрана": self.label(self.CANDIDATES[best])})
        self.table = pd.DataFrame(rows)

    def forecast(self, Y, T, H=H):
        fc = np.empty((H, Y.shape[1]))
        resid = np.empty((T - 1, Y.shape[1]))
        for j, cfg in enumerate(self.configs):
            res = self._fit(Y[:T, j], cfg)
            fc[:, j] = res.forecast(H)
            resid[:, j] = Y[1:T, j] - np.asarray(res.fittedvalues)[1:]
        return np.clip(fc, 0, None), resid


class GlobalLightGBM(Forecaster):
    """Одна модель LightGBM на все узлы, отдельная модель на каждый горизонт h.

    Признаки делятся на уровень ряда s_t (среднее за 4 недели + 1), цель
    log(1 + y[t+h]) - log(s_t), как в ДЗ 2. Обучение на строках с t + h <= T - 1.
    """
    name = "LightGBM"

    PARAMS = {"objective": "l2", "learning_rate": 0.05, "num_leaves": 7, "min_data_in_leaf": 20,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
              "lambda_l2": 1.0, "verbose": -1, "seed": 0, "deterministic": True,
              "force_row_wise": True, "num_threads": 1}
    LAGS = 8
    ROLLS = (2, 8)
    W = 4

    def __init__(self, levels: np.ndarray, rounds: int = 200):
        self.levels = np.asarray(levels)
        self.rounds = rounds
        self.boosters: dict[int, lgb.Booster] = {}
        self.names: list[str] = []

    def features(self, Y: np.ndarray):
        """Признаки (время, узел, признак) и уровень s. В момент t используются данные до t."""
        df = pd.DataFrame(Y)
        s = df.rolling(self.W, min_periods=1).mean() + 1.0
        feats, names = [], []
        for j in range(self.LAGS):
            feats.append(df.shift(j) / s)
            names.append(f"lag_{j}")
        for k in self.ROLLS:
            feats.append(df.rolling(k, min_periods=k).mean() / s)
            names.append(f"mean_{k}")
        feats.append(np.log(s))
        names.append("log_level")
        feats.append(pd.DataFrame(np.broadcast_to(self.levels, Y.shape).astype(float)))
        names.append("node_level")
        self.names = names
        X = np.stack([np.asarray(f, dtype=float) for f in feats], axis=-1)
        return X, s.to_numpy()

    def forecast(self, Y, T, H=H):
        Y = np.asarray(Y, dtype=float)[:T]  # будущее модель не получает вообще
        X, s = self.features(Y)
        ls = np.log(s)
        fc = np.empty((H, Y.shape[1]))
        resid = None
        for h in range(1, H + 1):
            Xtr = X[:T - h].reshape(-1, X.shape[-1])  # t = 0..T-1-h
            ytr = (np.log1p(Y[h:T]) - ls[:T - h]).reshape(-1)
            ds = lgb.Dataset(Xtr, ytr, feature_name=self.names, categorical_feature=["node_level"],
                             free_raw_data=True)
            booster = lgb.train(self.PARAMS, ds, num_boost_round=self.rounds)
            self.boosters[h] = booster
            fc[h - 1] = np.expm1(ls[T - 1] + booster.predict(X[T - 1]))
            if h == 1:  # остатки на шаг вперёд на обучающих строках
                fit = np.expm1(ls[:T - 1] + booster.predict(Xtr).reshape(T - 1, -1))
                resid = Y[1:T] - fit
        return np.clip(fc, 0, None), resid


# ---------------------------------------------------------------------------
# 4. Согласование прогнозов
# ---------------------------------------------------------------------------

def shrink_covariance(E: np.ndarray) -> tuple[np.ndarray, float]:
    """Ковариация остатков со сжатием к диагонали (Schafer, Strimmer), как в MinT.
    Возвращает матрицу и lambda (0 - выборочная ковариация, 1 - диагональ).
    """
    E = np.asarray(E, dtype=float)
    m = E.shape[0]
    cov = E.T @ E / m  # остатки не центрируем: смещение прогноза тоже ошибка
    sd = np.sqrt(np.diag(cov))
    sd[sd == 0] = 1.0
    corr = cov / np.outer(sd, sd)
    xs = E / sd
    v = ((xs ** 2).T @ (xs ** 2) / m - corr ** 2) / (m - 1)  # дисперсии выборочных корреляций
    np.fill_diagonal(v, 0.0)
    off = corr.copy()
    np.fill_diagonal(off, 0.0)
    lam = float(np.clip(v.sum() / max((off ** 2).sum(), 1e-12), 0.0, 1.0))
    W = lam * np.diag(np.diag(cov)) + (1 - lam) * cov
    return W, lam


class Reconciler:
    """Согласование прогнозов: y_rec = S @ G @ y_base.

    BU - прогнозы листьев, TD - итог по историческим долям листьев,
    OLS / WLS-struct / WLS-var / MinT-shrink - G = (S' W^-1 S)^-1 S' W^-1.
    При nonneg=True отрицательные листья обнуляются, верх пересчитывается суммой.
    """
    METHODS = ("BU", "TD", "OLS", "WLS-struct", "WLS-var", "MinT-shrink")

    def __init__(self, hierarchy: Hierarchy, method: str, nonneg: bool = True):
        if method not in self.METHODS:
            raise ValueError(f"неизвестный метод {method}")
        self.h = hierarchy
        self.method = method
        self.G: np.ndarray | None = None
        self.shrinkage: float | None = None
        self.nonneg = nonneg
        self.n_negative = 0  # сколько прогнозов листьев оказалось < 0 до обнуления

    def fit(self, history: np.ndarray | None = None, residuals: np.ndarray | None = None) -> "Reconciler":
        """history (T, n) нужна TD, residuals (m, n) нужны WLS-var и MinT."""
        S, n, nb = self.h.S, self.h.n, self.h.n_bottom
        if self.method == "BU":
            self.G = np.hstack([np.zeros((nb, n - nb)), np.eye(nb)])
            return self
        if self.method == "TD":
            Yb = history[:, n - nb:]
            tot = Yb.sum(axis=1)
            ok = tot > 0
            p = (Yb[ok] / tot[ok, None]).mean(axis=0)
            self.G = np.zeros((nb, n))
            self.G[:, 0] = p
            return self
        if self.method == "OLS":
            w = np.ones(n)
        elif self.method == "WLS-struct":
            w = S.sum(axis=1)
        elif self.method == "WLS-var":
            w = (residuals ** 2).mean(axis=0)
        else:
            W, self.shrinkage = shrink_covariance(residuals)
            Winv = np.linalg.pinv(W)
            self.G = np.linalg.solve(S.T @ Winv @ S, S.T @ Winv)
            return self
        Winv = np.diag(1.0 / np.maximum(w, 1e-9))
        self.G = np.linalg.solve(S.T @ Winv @ S, S.T @ Winv)
        return self

    def transform(self, base: np.ndarray) -> np.ndarray:
        """base: (..., n) базовые прогнозы, возвращает согласованные (..., n)."""
        bottom = np.asarray(base) @ self.G.T
        self.n_negative = int((bottom < -1e-9).sum())
        if self.nonneg:
            bottom = np.clip(bottom, 0, None)
        return bottom @ self.h.S.T


# ---------------------------------------------------------------------------
# 5. Бэктест
# ---------------------------------------------------------------------------

@dataclass
class Backtest:
    """Прогнозы бэктеста: base[model] и rec[model][method], массивы (точки, H, узлы)."""
    hierarchy: Hierarchy
    Y: pd.DataFrame
    origins: list[int]
    base: dict[str, np.ndarray] = field(default_factory=dict)
    rec: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    shrinkage: dict[str, list[float]] = field(default_factory=dict)
    negatives: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def eval_targets(self) -> range:
        """Тестовые недели, общие для всех горизонтов."""
        return range(N_INIT + H - 1, len(self.Y))


def run_backtest(models: list[Forecaster], h: Hierarchy, Y: pd.DataFrame,
                 methods=Reconciler.METHODS, origins=None) -> Backtest:
    """Расширяющееся окно: в каждой точке T модели обучаются на неделях до T,
    прогнозируют все узлы на 1..H и прогнозы согласуются всеми методами.
    """
    vals = Y[h.nodes].to_numpy()
    origins = list(origins or range(N_INIT, len(Y)))
    bt = Backtest(h, Y[h.nodes], origins)
    for m in models:
        m.select(vals)
        base, rec = [], {k: [] for k in methods}
        lams, neg = [], {k: 0 for k in methods}
        for T in origins:
            fc, resid = m.forecast(vals, T)
            base.append(fc)
            for k in methods:
                r = Reconciler(h, k).fit(history=vals[:T], residuals=resid)
                rec[k].append(r.transform(fc))
                neg[k] += r.n_negative
                if k == "MinT-shrink":
                    lams.append(r.shrinkage)
        bt.base[m.name] = np.array(base)
        bt.rec[m.name] = {k: np.array(v) for k, v in rec.items()}
        bt.shrinkage[m.name] = lams
        bt.negatives[m.name] = neg
    return bt


def forecast_frame(bt: Backtest, model: str, method: str | None = None, h_step: int | None = None,
                   evaluated_only: bool = True) -> pd.DataFrame:
    """Прогнозы в длинном формате: точка T, горизонт, неделя, узел, прогноз, факт."""
    arr = bt.base[model] if method in (None, "base") else bt.rec[model][method]
    vals = bt.Y.to_numpy()
    rows = []
    targets = set(bt.eval_targets)
    for i, T in enumerate(bt.origins):
        for hh in range(1, H + 1):
            j = T - 1 + hh
            if j >= len(bt.Y) or (evaluated_only and j not in targets):
                continue
            if h_step is not None and hh != h_step:
                continue
            for k, node in enumerate(bt.hierarchy.nodes):
                rows.append((T, hh, bt.Y.index[j], node, int(bt.hierarchy.level[k]),
                             arr[i, hh - 1, k], vals[j, k]))
    return pd.DataFrame(rows, columns=["T", "h", "неделя", "узел", "уровень", "прогноз", "факт"])


def all_forecasts(bt: Backtest) -> pd.DataFrame:
    """Все прогнозы бэктеста на оцениваемые недели: модель x метод x узел x h."""
    parts = []
    for model in bt.base:
        for method in ("base",) + tuple(bt.rec[model]):
            f = forecast_frame(bt, model, method)
            f.insert(0, "метод", "Без согласования" if method == "base" else method)
            f.insert(0, "модель", model)
            parts.append(f)
    return pd.concat(parts, ignore_index=True)


def leakage_check(make_model, h: Hierarchy, Y: pd.DataFrame, origins=(N_INIT, 33, 40),
                  seed: int = 0) -> pd.DataFrame:
    """Заменяет недели начиная с T случайными числами и сравнивает прогнозы из T."""
    rng = np.random.default_rng(seed)
    clean_bt = run_backtest([make_model()], h, Y, origins=list(origins))
    rows = []
    name = next(iter(clean_bt.base))
    for i, T in enumerate(origins):
        noisy = Y.copy()
        bottom = rng.uniform(0, 1e5, size=(len(Y) - T, h.n_bottom))
        noisy.iloc[T:] = bottom @ h.S.T  # иерархия при этом остаётся согласованной
        bad = run_backtest([make_model()], h, noisy, origins=[T])
        d_base = np.abs(bad.base[name][0] - clean_bt.base[name][i]).max()
        d_rec = max(np.abs(bad.rec[name][k][0] - clean_bt.rec[name][k][i]).max() for k in bad.rec[name])
        rows.append({"модель": name, "T": T, "последняя видимая неделя": Y.index[T - 1].date(),
                     "макс. разница базовых прогнозов": d_base,
                     "макс. разница согласованных прогнозов": d_rec})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. Метрики
# ---------------------------------------------------------------------------

def node_scales(Y: pd.DataFrame, n_init: int = N_INIT) -> pd.DataFrame:
    """Знаменатели MASE и RMSSE: ошибка наивного прогноза на шаг вперёд на первых 24 неделях."""
    d = Y.iloc[:n_init].diff().iloc[1:]
    return pd.DataFrame({"mae": d.abs().mean(), "rmse": np.sqrt((d ** 2).mean())})


def node_metrics(f: pd.DataFrame, scales: pd.DataFrame) -> pd.DataFrame:
    """Метрики каждого узла (и, если есть, модели, метода, горизонта)."""
    keys = [c for c in ("модель", "метод", "h") if c in f.columns] + ["узел", "уровень"]
    e = f["прогноз"] - f["факт"]
    g = f.assign(ae=e.abs(), se=e ** 2, e=e).groupby(keys, sort=False)
    out = g.agg(MAE=("ae", "mean"), MSE=("se", "mean"), bias=("e", "mean"),
                sum_ae=("ae", "sum"), sum_y=("факт", "sum")).reset_index()
    out["MASE"] = out["MAE"] / out["узел"].map(scales["mae"])
    out["RMSSE"] = np.sqrt(out["MSE"]) / out["узел"].map(scales["rmse"])
    return out


LEVEL_NAMES = {0: "Итог", 1: "Группы", 2: "Листья"}


def level_metrics(nm: pd.DataFrame, by_h: bool = False) -> pd.DataFrame:
    """Средние MASE и RMSSE по узлам уровня и WAPE уровня. Плюс строка «Все узлы»."""
    keys = [c for c in ("модель", "метод") if c in nm.columns] + (["h"] if by_h else [])

    def agg(g):
        return pd.Series({"RMSSE": g["RMSSE"].mean(), "MASE": g["MASE"].mean(),
                          "WAPE, %": 100 * g["sum_ae"].sum() / g["sum_y"].sum()})

    if by_h:
        lv = nm.groupby(keys + ["уровень"], sort=False)[nm.columns].apply(agg).reset_index()
        al = nm.groupby(keys, sort=False)[nm.columns].apply(agg).reset_index()
    else:  # сначала усредняем по горизонтам внутри узла, потом по узлам
        per_node = nm.groupby(keys + ["узел", "уровень"], sort=False).agg(
            RMSSE=("RMSSE", "mean"), MASE=("MASE", "mean"),
            sum_ae=("sum_ae", "sum"), sum_y=("sum_y", "sum")).reset_index()
        lv = per_node.groupby(keys + ["уровень"], sort=False)[per_node.columns].apply(agg).reset_index()
        al = per_node.groupby(keys, sort=False)[per_node.columns].apply(agg).reset_index()
    lv["уровень"] = lv["уровень"].map(LEVEL_NAMES)
    al["уровень"] = "Все узлы"
    return pd.concat([lv, al], ignore_index=True)


def relative_table(lm: pd.DataFrame, metric: str = "RMSSE") -> pd.DataFrame:
    """Изменение метрики после согласования относительно базового прогноза, %."""
    t = lm.pivot_table(index=["модель", "метод"], columns="уровень", values=metric, sort=False)
    t = t[["Итог", "Группы", "Листья", "Все узлы"]]
    base = t.xs("Без согласования", level="метод")
    rel = 100 * (t / base.reindex(t.index.get_level_values(0)).to_numpy() - 1)
    return rel.drop(index="Без согласования", level="метод").round(1)


def win_share(nm: pd.DataFrame, metric: str = "RMSSE") -> pd.DataFrame:
    """Доля пар (узел, горизонт), где согласование уменьшило ошибку, в процентах."""
    base = nm[nm["метод"] == "Без согласования"].set_index(["модель", "узел", "h"])[metric]
    rows = []
    for (model, method), g in nm[nm["метод"] != "Без согласования"].groupby(["модель", "метод"], sort=False):
        b = base.loc[model].reindex(pd.MultiIndex.from_frame(g[["узел", "h"]])).to_numpy()
        better = g[metric].to_numpy() < b
        lv = g["уровень"].to_numpy()
        row = {"модель": model, "метод": method}
        for k, name in LEVEL_NAMES.items():
            row[name] = 100 * better[lv == k].mean()
        row["Все узлы"] = 100 * better.mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index(["модель", "метод"]).round(0)


def wilcoxon_table(nm: pd.DataFrame, metric: str = "RMSSE") -> pd.DataFrame:
    """Тест Уилкоксона по узлам: метрика после согласования против базовой."""
    per = nm.groupby(["модель", "метод", "узел"], sort=False)[metric].mean()
    rows = []
    for model in dict.fromkeys(nm["модель"]):
        b = per.loc[(model, "Без согласования")]
        for method in [m for m in dict.fromkeys(nm["метод"]) if m != "Без согласования"]:
            r = per.loc[(model, method)].reindex(b.index)
            d = (r - b).to_numpy()
            p = stats.wilcoxon(d).pvalue if np.any(np.abs(d) > 1e-12) else np.nan
            rows.append({"модель": model, "метод": method, "узлов": len(d),
                         "узлов с улучшением": int((d < -1e-12).sum()),
                         f"медиана изменения {metric}": np.median(d), "p-value": p})
    return pd.DataFrame(rows).set_index(["модель", "метод"]).round(4)


def incoherence_table(bt: Backtest) -> pd.DataFrame:
    """|прогноз родителя - сумма прогнозов детей| в % от прогноза родителя."""
    h = bt.hierarchy
    rows = []
    for model, arr in bt.base.items():
        err = h.coherence_errors(arr)  # (точки, H, родители)
        for k, parent in enumerate([h.total] + h.groups):
            p = arr[..., h.nodes.index(parent)]
            rel = 100 * err[..., k] / np.maximum(p, 1e-9)
            rows.append({"модель": model, "родитель": parent,
                         "среднее, %": rel.mean(), "максимум, %": rel.max(),
                         "среднее, шт.": err[..., k].mean()})
    return pd.DataFrame(rows).set_index(["модель", "родитель"]).round(1)


def coherence_after(bt: Backtest) -> pd.DataFrame:
    """Нарушение условия иерархии и число отрицательных прогнозов для каждого метода."""
    h = bt.hierarchy
    rows = []
    for model in bt.base:
        rows.append({"модель": model, "метод": "Без согласования",
                     "макс |родитель - сумма детей|, шт.": h.coherence_errors(bt.base[model]).max(),
                     "отрицательных листьев до обнуления": 0,
                     "отрицательных прогнозов в итоге": int((bt.base[model] < 0).sum())})
        for method, arr in bt.rec[model].items():
            rows.append({"модель": model, "метод": method,
                         "макс |родитель - сумма детей|, шт.": h.coherence_errors(arr).max(),
                         "отрицательных листьев до обнуления": bt.negatives[model][method],
                         "отрицательных прогнозов в итоге": int((arr < -1e-9).sum())})
    return pd.DataFrame(rows).set_index(["модель", "метод"])


def adjustment_table(bt: Backtest, scales: pd.DataFrame) -> pd.DataFrame:
    """Средний сдвиг прогноза от согласования в долях масштаба узла, по уровням."""
    h = bt.hierarchy
    sc = scales["mae"].reindex(h.nodes).to_numpy()
    rows = []
    for model in bt.base:
        for method, arr in bt.rec[model].items():
            d = np.abs(arr - bt.base[model]) / sc
            row = {"модель": model, "метод": method}
            for k, name in LEVEL_NAMES.items():
                row[name] = d[..., h.level == k].mean()
            rows.append(row)
    return pd.DataFrame(rows).set_index(["модель", "метод"]).round(3)


# ---------------------------------------------------------------------------
# 7. Графики
# ---------------------------------------------------------------------------

METHOD_COLORS = {"Без согласования": "#444444", "BU": "#1f77b4", "TD": "#ff7f0e",
                 "OLS": "#2ca02c", "WLS-struct": "#9467bd", "WLS-var": "#8c564b",
                 "MinT-shrink": "#d62728"}


def _finish(ax, title, ylabel=UNIT, xlabel="Неделя", legend=True):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    if legend:
        ax.legend(fontsize=8)


def plot_tree(h: Hierarchy, table: pd.DataFrame):
    """Схема иерархии: итог, группы и листья под каждой группой."""
    fig, ax = plt.subplots(figsize=(14, 4.4))
    ax.axis("off")
    xs = np.linspace(0.17, 0.83, len(h.groups))
    box = dict(boxstyle="round,pad=0.4", fc="#e8eef7", ec="#4a6fa5")
    ax.text(0.5, 0.94, f"{h.total}\n(уровень 0)", ha="center", va="center", fontsize=11, bbox=box)
    for x, g in zip(xs, h.groups):
        kids = h.children(g)
        ax.annotate("", xy=(x, 0.78), xytext=(0.5, 0.88), arrowprops=dict(arrowstyle="->", color="#4a6fa5"))
        ax.text(x, 0.73, f"{g}\n(уровень 1, листьев: {len(kids)})", ha="center", va="center",
                fontsize=10, bbox=dict(boxstyle="round,pad=0.4", fc="#fdf1e3", ec="#c77c2e"))
        lines = []
        for leaf in kids:
            if leaf.startswith("прочие"):
                n_other = int(((table["группа"] == g) & (table["лист"] == leaf)).sum())
                lines.append(f"прочие ({n_other} тов.)")
            else:
                lines.append(h.label(leaf)[:34])
        ax.text(x, 0.6, "\n".join(lines), ha="center", va="top", fontsize=8.2, family="monospace",
                bbox=dict(boxstyle="round,pad=0.4", fc="#f4f4f4", ec="#999999"))
    ax.text(0.02, 0.6, "уровень 2:\nлистья", ha="left", va="top", fontsize=10, color="#555555")
    ax.set_title(f"Иерархия: {h.n} узла, {len(h.groups)} группы, {h.n_bottom} листьев")
    fig.tight_layout()
    return fig


def plot_levels(Y: pd.DataFrame, h: Hierarchy, highlight=TARGET):
    """Ряды на трёх уровнях иерархии."""
    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    ax = axes[0]
    ax.plot(Y.index, Y[h.total], color="black", label=h.total)
    ax.axvline(Y.index[N_INIT - 1], color="grey", ls="--", label="конец начального обучения")
    _finish(ax, "Уровень 0: все сумки", xlabel="")
    ax = axes[1]
    ax.stackplot(Y.index, *[Y[g] for g in h.groups], labels=h.groups, alpha=0.8)
    ax.axvline(Y.index[N_INIT - 1], color="grey", ls="--")
    _finish(ax, "Уровень 1: группы (площади складываются в итог)", xlabel="")
    ax = axes[2]
    for leaf in h.leaves:
        if leaf == highlight:
            continue
        ax.plot(Y.index, Y[leaf], color="lightgrey", lw=0.8)
    for leaf in [x for x in h.leaves if x.startswith("прочие")]:
        ax.plot(Y.index, Y[leaf], lw=1.5, label=leaf)
    ax.plot(Y.index, Y[highlight], color="crimson", lw=1.8, label=h.label(highlight))
    ax.plot([], [], color="lightgrey", label="остальные листья")
    ax.axvline(Y.index[N_INIT - 1], color="grey", ls="--")
    _finish(ax, "Уровень 2: листья")
    fig.tight_layout()
    return fig


def plot_incoherence(bt: Backtest, model: str, h_step: int = 4):
    """Базовые прогнозы итога и суммы базовых прогнозов групп и листьев."""
    h = bt.hierarchy
    targets = list(bt.eval_targets)
    arr = bt.base[model]
    i0 = [bt.origins.index(j - h_step + 1) for j in targets]
    dates = bt.Y.index[targets]
    lv = h.level
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(dates, bt.Y[h.total].iloc[targets], color="black", marker="o", label="факт")
    ax.plot(dates, arr[i0, h_step - 1, 0], marker="s", label="прогноз итога")
    ax.plot(dates, arr[i0, h_step - 1][:, lv == 1].sum(axis=1), marker="^", label="сумма прогнозов групп")
    ax.plot(dates, arr[i0, h_step - 1][:, lv == 2].sum(axis=1), marker="v", label="сумма прогнозов листьев")
    _finish(ax, f"{model}, h = {h_step}: базовые прогнозы итога на разных уровнях не совпадают")
    fig.tight_layout()
    return fig


def plot_before_after(bt: Backtest, model: str, nodes, methods=("BU", "TD", "MinT-shrink"),
                      h_step: int = 4):
    """Прогнозы на h шагов на оцениваемые недели до и после согласования."""
    h = bt.hierarchy
    targets = list(bt.eval_targets)
    i0 = [bt.origins.index(j - h_step + 1) for j in targets]
    dates = bt.Y.index[targets]
    fig, axes = plt.subplots(len(nodes), 1, figsize=(12, 3.4 * len(nodes)), sharex=True)
    for ax, node in zip(np.atleast_1d(axes), nodes):
        k = h.nodes.index(node)
        hist = bt.Y[node]
        ax.plot(hist.index, hist, color="lightgrey", lw=1, label="история")
        ax.plot(dates, hist.iloc[targets], color="black", marker="o", ms=3, label="факт")
        ax.plot(dates, bt.base[model][i0, h_step - 1, k], color=METHOD_COLORS["Без согласования"],
                ls="--", label="без согласования")
        for m in methods:
            ax.plot(dates, bt.rec[model][m][i0, h_step - 1, k], color=METHOD_COLORS[m], label=m)
        _finish(ax, f"{h.label(node)}: прогноз {model} на {h_step} нед. вперёд", xlabel="")
    np.atleast_1d(axes)[-1].set_xlabel("Неделя")
    fig.tight_layout()
    return fig


def plot_paths(bt: Backtest, model: str, nodes, T: int, methods=("BU", "TD", "MinT-shrink"),
               history: int = 20):
    """Прогноз из одной точки T на 1..H недель для нескольких узлов."""
    h = bt.hierarchy
    i = bt.origins.index(T)
    fut = bt.Y.index[T:T + H]
    fig, axes = plt.subplots(1, len(nodes), figsize=(5 * len(nodes), 4))
    for ax, node in zip(np.atleast_1d(axes), nodes):
        k = h.nodes.index(node)
        y = bt.Y[node]
        ax.plot(y.index[T - history:T + H], y.iloc[T - history:T + H], color="black", marker=".", label="факт")
        ax.plot(fut, bt.base[model][i, :len(fut), k], ls="--", color=METHOD_COLORS["Без согласования"],
                label="без согласования")
        for m in methods:
            ax.plot(fut, bt.rec[model][m][i, :len(fut), k], color=METHOD_COLORS[m], label=m)
        ax.axvline(y.index[T - 1], color="grey", ls=":")
        _finish(ax, f"{h.label(node)[:30]}", legend=(ax is np.atleast_1d(axes)[0]))
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle(f"{model}: прогноз из точки T (последняя известная неделя {bt.Y.index[T - 1].date()})")
    fig.tight_layout()
    return fig


def plot_relative_heatmap(rel: pd.DataFrame, title: str):
    """Изменение ошибки после согласования, % (синий = лучше)."""
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(rel) + 1.5))
    v = np.nanmax(np.abs(rel.to_numpy()))
    im = ax.imshow(rel.to_numpy(), cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(rel.shape[1]), rel.columns)
    ax.set_yticks(range(rel.shape[0]), [" / ".join(map(str, i)) for i in rel.index])
    for (r, c), val in np.ndenumerate(rel.to_numpy()):
        ax.text(c, r, f"{val:+.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="изменение RMSSE, %")
    ax.set_title(title)
    ax.set_xlabel("Уровень иерархии")
    ax.set_ylabel("Модель / метод")
    fig.tight_layout()
    return fig


def plot_by_horizon(lmh: pd.DataFrame, model: str, metric: str = "RMSSE",
                    methods=("Без согласования", "BU", "TD", "OLS", "WLS-struct", "MinT-shrink")):
    """Метрика по горизонтам на каждом уровне для одной базовой модели."""
    levels = ["Итог", "Группы", "Листья"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    d = lmh[lmh["модель"] == model]
    for ax, lv in zip(axes, levels):
        for m in methods:
            g = d[(d["метод"] == m) & (d["уровень"] == lv)]
            ax.plot(g["h"], g[metric], marker="o", color=METHOD_COLORS[m], label=m,
                    ls="--" if m == "Без согласования" else "-")
        _finish(ax, f"{model}: {lv}", ylabel=f"{metric} (среднее по узлам)", xlabel="Горизонт h, недель",
                legend=(lv == "Итог"))
    fig.tight_layout()
    return fig


def plot_level_bars(lm: pd.DataFrame, metric: str = "RMSSE"):
    """Метрика по уровням для всех моделей и методов."""
    levels = ["Итог", "Группы", "Листья"]
    models = list(dict.fromkeys(lm["модель"]))
    methods = list(dict.fromkeys(lm["метод"]))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=False)
    width = 0.8 / len(methods)
    for ax, lv in zip(axes, levels):
        allv = []
        for k, m in enumerate(methods):
            vals = [lm[(lm["модель"] == mo) & (lm["метод"] == m) & (lm["уровень"] == lv)][metric].iloc[0]
                    for mo in models]
            allv += vals
            ax.bar(np.arange(len(models)) + k * width, vals, width, color=METHOD_COLORS[m], label=m)
        ax.set_xticks(np.arange(len(models)) + width * (len(methods) - 1) / 2, models)
        ax.set_ylim(0.95 * min(allv), 1.02 * max(allv))  # ось не с нуля, чтобы видеть разницу
        _finish(ax, f"{lv}", ylabel=f"{metric} (среднее по узлам и h)", xlabel="Базовая модель",
                legend=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(methods), fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig
