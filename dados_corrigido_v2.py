import sys, glob, logging, json, os, numpy as np, pandas as pd
from pathlib import Path
from time import perf_counter
from datetime import datetime
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

# opcional (melhor I/O e métricas)
try:
    import pyarrow  # noqa: F401
    _HAS_ARROW = True
except Exception:
    _HAS_ARROW = False
try:
    import psutil
except Exception:
    psutil = None
import tracemalloc

# turbo: LightGBM (muito mais rápido). Cai pra sklearn se ausente.
try:
    from lightgbm import LGBMRegressor
    _HAS_LGBM = True
except Exception:
    _HAS_LGBM = False

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
try:
    from sklearn.metrics import root_mean_squared_error
    RMSE = lambda y, p: root_mean_squared_error(y, p)
except Exception:
    RMSE = lambda y, p: float(np.sqrt(np.mean(np.square(np.asarray(y) - np.asarray(p)))))

# ====== PARÂMETROS ======
ANOS_FUTURO = 10
HORAS = [12]                  # ex.: [0,6,12,18]
N_ESTIMATORS = 1200
N_JOBS = -1
MIN_FREQ_CAT = 200
RANDOM_STATE = 42
READ_WORKERS = max(1, os.cpu_count() or 1)
# ========================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("queimadas")

def sizeof_fmt(num):
    for unit in ["B","KB","MB","GB","TB"]:
        if abs(num) < 1024.0: return f"{num:3.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} PB"

def listar_csvs_2015_2025() -> List[str]:
    arquivos = []
    for ano in range(2015, 2025):
        arquivos += glob.glob(f"{ano}.csv")
    return list(dict.fromkeys(arquivos))

def info_arquivos(arquivos: List[str]) -> Dict[str, Any]:
    total_tamanho, itens = 0, []
    for p in arquivos:
        try: s = os.path.getsize(p)
        except OSError: s = 0
        itens.append({"arquivo": p, "tamanho_bytes": s, "tamanho_humano": sizeof_fmt(s)})
        total_tamanho += s
    return {
        "quantidade": len(arquivos),
        "tamanho_total_bytes": total_tamanho,
        "tamanho_total_humano": sizeof_fmt(total_tamanho),
        "detalhes": itens
    }

def limpar_valores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.replace(r"^\s*$", np.nan, regex=True)

    num_cols = ["DiaSemChuva","Precipitacao","RiscoFogo","FRP","Latitude","Longitude"]
    for c in num_cols:
        if c in df.columns:
            if df[c].dtype == object:
                df[c] = (df[c].astype(str)
                            .str.replace(".", "", regex=False)
                            .str.replace(",", ".", regex=False))
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df.loc[df[c] == -999, c] = np.nan

    # sanidade
    if "Latitude" in df:  df.loc[~df["Latitude"].between(-90, 90), "Latitude"] = np.nan
    if "Longitude" in df: df.loc[~df["Longitude"].between(-180,180), "Longitude"] = np.nan
    for c in ["DiaSemChuva","Precipitacao","RiscoFogo","FRP"]:
        if c in df.columns:
            df.loc[df[c] < 0, c] = np.nan
    if "RiscoFogo" in df.columns:
        df.loc[df["RiscoFogo"] > 100, "RiscoFogo"] = np.nan

    criticos = [c for c in ["DataHora","Pais","Estado","Municipio","Bioma","Latitude","Longitude"] if c in df.columns]
    if criticos:
        df = df.dropna(subset=criticos)

    # outliers fortes por IQR (por local)
    grp_cols = [c for c in ["Estado","Municipio","Bioma"] if c in df.columns]
    def _iqr_mask(s, k=3.0):
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            return s
        lo, hi = q1 - k*iqr, q3 + k*iqr
        return s.mask((s < lo) | (s > hi))
    for c in ["FRP","Precipitacao","RiscoFogo"]:
        if c in df.columns and grp_cols:
            df[c] = df.groupby(grp_cols)[c].transform(_iqr_mask)

    df = df.drop_duplicates()
    return df

class Medidor:
    def __init__(self):
        self.checks, self.start = [], perf_counter()
        self.peak_rss = 0
        self.ps = psutil.Process(os.getpid()) if psutil else None
        tracemalloc.start()
    def marca(self, etapa):
        rss = self.ps.memory_info().rss if self.ps else None
        if rss and rss > self.peak_rss: self.peak_rss = rss
        cur, peak = tracemalloc.get_traced_memory()
        self.checks.append({
            "etapa": etapa, "tempo_s": perf_counter() - self.start,
            "rss_bytes": rss, "rss_humano": sizeof_fmt(rss) if rss else "n/d",
            "py_current_bytes": cur, "py_current_humano": sizeof_fmt(cur),
            "py_peak_bytes": peak, "py_peak_humano": sizeof_fmt(peak),
        })
    def resumo(self):
        total = perf_counter() - self.start
        _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        return {
            "tempo_total_s": total,
            "rss_peak_bytes": self.peak_rss if self.ps else None,
            "rss_peak_humano": sizeof_fmt(self.peak_rss) if (self.ps and self.peak_rss) else "n/d",
            "py_peak_bytes": peak, "py_peak_humano": sizeof_fmt(peak),
            "checkpoints": self.checks
        }

def _read_csv_fast(path: str) -> pd.DataFrame:
    if _HAS_ARROW:
        return pd.read_csv(path, engine="pyarrow")
    return pd.read_csv(path, sep=None, engine="python", low_memory=False)

def ler_csvs_em_paralelo(arquivos: List[str]) -> List[pd.DataFrame]:
    dfs = []
    with ThreadPoolExecutor(max_workers=READ_WORKERS) as ex:
        futs = {ex.submit(_read_csv_fast, p): p for p in arquivos}
        for f in as_completed(futs):
            p = futs[f]
            try:
                df = f.result()
                dfs.append(df)
            except Exception as e:
                log.warning(f"Falha lendo {p}: {e}")
    return dfs

class PrevisorQueimadas:
    def __init__(self):
        self.cat_cols = ["Pais","Estado","Municipio","Bioma","Satelite"]
        self.time_cols = ["Mes","DiaDoAno","Hora"]  # sem 'Ano'
        self.num_base = ["DiaSemChuva","Precipitacao","RiscoFogo"]
        self.num_cols = self.num_base + self.time_cols
        self.backend = "lgbm" if _HAS_LGBM else "sklearn"
        if self.backend == "sklearn":
            cat_pipe = Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                      min_frequency=MIN_FREQ_CAT,
                                      sparse_output=True, dtype=np.float32)),
            ])
            num_pipe = Pipeline([("imp", SimpleImputer(strategy="median"))])
            self.prep = ColumnTransformer([
                ("cat", cat_pipe, self.cat_cols),
                ("num", num_pipe, self.num_cols),
            ], remainder="drop", sparse_threshold=1.0)
            self.model = RandomForestRegressor(
                n_estimators=N_ESTIMATORS, min_samples_leaf=2,
                n_jobs=N_JOBS, random_state=RANDOM_STATE
            )
            self.pipe = Pipeline([("prep", self.prep), ("rf", self.model)])
        else:
            self.model = LGBMRegressor(
                n_estimators=N_ESTIMATORS, learning_rate=0.05,
                num_leaves=255, subsample=1.0, colsample_bytree=1.0,
                n_jobs=N_JOBS, random_state=RANDOM_STATE
            )
            self.pipe = None

    @staticmethod
    def _parse_datetime(s):
        dt = pd.to_datetime(s, format="%Y/%m/%d %H:%M:%S", errors="coerce")
        if dt.isna().all(): dt = pd.to_datetime(s, errors="coerce")
        return dt

    @staticmethod
    def _to_float32(df, cols):
        for c in cols:
            if df[c].dtype == object:
                df[c] = (df[c].astype(str)
                             .str.replace(".", "", regex=False)
                             .str.replace(",", ".", regex=False))
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
        return df

    def preparar_basico(self, df):
        df = df.copy()
        df["DataHora"] = self._parse_datetime(df["DataHora"])
        df = df[df["DataHora"].notna()]
        df["Ano"] = df["DataHora"].dt.year.astype("int16")
        df["Mes"] = df["DataHora"].dt.month.astype("int8")
        df["DiaDoAno"] = df["DataHora"].dt.dayofyear.astype("int16")
        df["Hora"] = df["DataHora"].dt.hour.astype("int8")
        df = self._to_float32(df, ["DiaSemChuva","Precipitacao","RiscoFogo","FRP","Latitude","Longitude"])

        # >>>>>>>>>>>>>>>>>>
        # Garantir que a coluna DiaSemChuva seja binária 0/1
        df["DiaSemChuva"] = (df["DiaSemChuva"] > 0).astype(int)
        # <<<<<<<<<<<<<<<<<<

        return df

    def _agregar_treino(self, df):
        df = df.copy()
        df["Dia"] = df["DataHora"].dt.normalize()
        def _mode(x):
            m = x.mode()
            return m.iloc[0] if len(m) else None
        grp = df.groupby(["Pais","Estado","Municipio","Bioma","Dia"], as_index=False).agg({
            "Precipitacao":"median","RiscoFogo":"median","DiaSemChuva":"median",
            "FRP":"median","Satelite":_mode
        })
        grp["Ano"] = pd.to_datetime(grp["Dia"]).dt.year.astype("int16")
        grp["Mes"] = pd.to_datetime(grp["Dia"]).dt.month.astype("int8")
        grp["DiaDoAno"] = pd.to_datetime(grp["Dia"]).dt.dayofyear.astype("int16")
        grp["Hora"] = 12
        return grp.drop(columns=["Dia"])

    def treinar(self, df_hist, medidor):
        log.info(f"Backend: {self.backend.upper()}  | CPUs: {N_JOBS}  | Trees: {N_ESTIMATORS}")
        hist = self.preparar_basico(df_hist).sort_values(["DataHora"])
        df_train = hist.dropna(subset=["FRP"])
        log.info(f"Histórico: {len(hist):,} linhas | com FRP: {len(df_train):,}")
        medidor.marca("prep-historico")

        train_agg = self._agregar_treino(df_train)
        X = train_agg[self.cat_cols + self.num_cols]
        y = train_agg["FRP"].astype("float32")

        if self.backend == "sklearn":
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
            self.pipe.fit(X_tr, y_tr)
            y_pr = self.pipe.predict(X_te)
        else:
            for c in self.cat_cols:
                X[c] = X[c].astype("category")
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
            self.model.fit(X_tr, y_tr, categorical_feature=self.cat_cols)
            y_pr = self.model.predict(X_te)

        log.info(f"MAE={mean_absolute_error(y_te, y_pr):.3f} | RMSE={RMSE(y_te, y_pr):.3f} | R2={r2_score(y_te, y_pr):.3f}")
        medidor.marca("treino")
        self._hist = hist
        return self

    def _sazonais(self):
        base = self._hist
        key_cols = ["Estado","Municipio","Bioma","DiaDoAno"]
        saz = base.groupby(key_cols, dropna=False)[self.num_base].median().reset_index()
        saz_g = base.groupby(["DiaDoAno"], dropna=False)[self.num_base].median().reset_index()
        mode_sat = base.groupby(["Estado","Municipio","Bioma"])["Satelite"].agg(lambda x: x.mode().iloc[0] if not x.mode().empty else None).reset_index(name="SateliteModa")
        mode_pais = base.groupby(["Estado","Municipio","Bioma"])["Pais"].agg(lambda x: x.mode().iloc[0] if not x.mode().empty else None).reset_index(name="PaisModa")
        locs = base.groupby(["Estado","Municipio","Bioma"], dropna=False)[["Latitude","Longitude"]].median().reset_index()
        return saz, saz_g, mode_sat, mode_pais, locs

    def prever_10_anos(self, medidor):
        last_dt = self._hist["DataHora"].max().normalize()
        fut_dates = pd.date_range(last_dt + pd.Timedelta(days=1),
                                  last_dt + pd.DateOffset(years=ANOS_FUTURO),
                                  freq="D")
        df_dates = pd.DataFrame({"Data": fut_dates})
        df_hours = pd.DataFrame({"Hora": HORAS})
        df_dates = df_dates.assign(_k=1).merge(df_hours.assign(_k=1), on="_k").drop(columns="_k")
        df_dates["DataHora"] = pd.to_datetime(df_dates["Data"]) + pd.to_timedelta(df_dates["Hora"], unit="h")
        df_dates["Ano"] = df_dates["DataHora"].dt.year.astype("int16")
        df_dates["Mes"] = df_dates["DataHora"].dt.month.astype("int8")
        df_dates["DiaDoAno"] = df_dates["DataHora"].dt.dayofyear.astype("int16")
        medidor.marca("datas-futuras")

        chaves = self._hist[["Pais","Estado","Municipio","Bioma"]].drop_duplicates().reset_index(drop=True)
        fut = chaves.assign(_k=1).merge(df_dates.assign(_k=1), on="_k").drop(columns="_k")
        fut = fut.sort_values(["Estado","Municipio","Bioma","DataHora"])
        medidor.marca("malha-futura")

        saz, saz_g, mode_sat, mode_pais, locs = self._sazonais()

        fut = fut.merge(mode_sat, on=["Estado","Municipio","Bioma"], how="left") \
                 .merge(mode_pais, on=["Estado","Municipio","Bioma"], how="left") \
                 .merge(locs,      on=["Estado","Municipio","Bioma"], how="left")

        # sazonalidade
        fut = fut.merge(saz, on=["Estado","Municipio","Bioma","DiaDoAno"], how="left")
        fut = fut.merge(saz_g.rename(columns={c: f"{c}_g" for c in self.num_base}), on="DiaDoAno", how="left")

        # coordenadas
        fut["Latitude"]  = fut["Latitude"].fillna(self._hist["Latitude"].median())
        fut["Longitude"] = fut["Longitude"].fillna(self._hist["Longitude"].median())

        # numéricas futuras
        for col in self.num_base:
            fut[col] = fut[col].fillna(fut[f"{col}_g"]).fillna(self._hist[col].median())
        fut = fut.drop(columns=[c for c in fut.columns if c.endswith("_g")])

        # categóricas
        fut["Satelite"] = fut["SateliteModa"].fillna(self._hist["Satelite"].mode().iloc[0] if not self._hist["Satelite"].mode().empty else "S1")
        fut["Pais"] = fut["PaisModa"].fillna(self._hist["Pais"].mode().iloc[0] if not self._hist["Pais"].mode().empty else "Brasil")

        for c in ["Latitude","Longitude","DiaSemChuva","Precipitacao","RiscoFogo"]:
            if c in fut.columns:
                fut.loc[fut[c] == -999, c] = np.nan
        fut = fut.dropna(subset=["Latitude","Longitude"])

        # >>>>>>>>>>>>>>>>>>
        # Garantir que a coluna DiaSemChuva no futuro também seja binária
        fut["DiaSemChuva"] = (fut["DiaSemChuva"] > 0).astype(int)
        # <<<<<<<<<<<<<<<<<<

        X_fut = fut[["Pais","Estado","Municipio","Bioma","Satelite"] + self.num_cols]
        if self.backend == "lgbm":
            for c in ["Pais","Estado","Municipio","Bioma","Satelite"]:
                X_fut[c] = X_fut[c].astype("category")
            preds = self.model.predict(X_fut).astype("float32")
        else:
            preds = self.pipe.predict(X_fut).astype("float32")

        fut["FRP_Previsto"] = preds
        fut["DataHora"] = fut["DataHora"].dt.strftime("%Y/%m/%d %H:%M:%S")
        cols_out = ["DataHora","Pais","Estado","Municipio","Bioma","Satelite",
            "Latitude","Longitude",
            "DiaSemChuva","Precipitacao","RiscoFogo","FRP_Previsto"]
        fut = fut[cols_out].sort_values(["Estado","Municipio","Bioma","DataHora"])
        out_path = "previsoes_futuro_10_anos3.csv"
        fut.to_csv(out_path, index=False, sep=";", float_format="%.6f")
        medidor.marca("previsao+salvar")
        return out_path, len(fut)

def juntar_csvs_2015_2025(medidor: Medidor):
    log.info(f"Lendo CSVs em paralelo (workers={READ_WORKERS})…")
    arquivos = listar_csvs_2015_2025()
    if not arquivos: raise FileNotFoundError("Nenhum CSV de 2015–2025 encontrado.")
    arq_info = info_arquivos(arquivos); medidor.marca("listar-arquivos")
    dfs = ler_csvs_em_paralelo(arquivos)
    total_linhas = sum(len(d) for d in dfs)
    df = pd.concat(dfs, ignore_index=True)
    df = limpar_valores(df)
    df = df.sort_values(["DataHora"])
    # preencher vazios com zero
    num_cols = df.select_dtypes(include=[np.number]).columns
    obj_cols = df.select_dtypes(exclude=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(0)
    df[obj_cols] = df[obj_cols].fillna("0")
    Path("csv_unificado.csv").unlink(missing_ok=True)
    df.to_csv("csv_unificado.csv", index=False)
    medidor.marca("unificar")
    return "csv_unificado.csv", arq_info, total_linhas, len(df)

def salvar_relatorio(arq_info, resumo_exec, treino_metrics, linhas_unificadas, linhas_lidas, linhas_previstas, backend):
    txt = []
    txt += [
        "========== RELATÓRIO DE EXECUÇÃO ==========",
        f"Data/Hora: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"Backend de modelo: {backend.upper()}",
        f"N_ESTIMATORS: {N_ESTIMATORS} | N_JOBS: {N_JOBS} | MIN_FREQ_CAT: {MIN_FREQ_CAT}",
        "",
        "Arquivos processados:",
        f"- Quantidade: {arq_info['quantidade']}",
        f"- Tamanho total: {arq_info['tamanho_total_humano']}",
    ]
    for it in arq_info["detalhes"]:
        txt.append(f"  • {it['arquivo']} — {it['tamanho_humano']}")
    txt += [
        "",
        "Linhas:",
        f"- Lidas (soma dos CSVs): {linhas_lidas:,}",
        f"- Após unificação: {linhas_unificadas:,}",
        f"- Linhas previstas (futuro 10 anos): {linhas_previstas:,}",
        "",
        "Métricas do modelo (hold-out):",
        f"- MAE: {treino_metrics['mae']:.3f}",
        f"- RMSE: {treino_metrics['rmse']:.3f}",
        f"- R2: {treino_metrics['r2']:.3f}",
        "",
        "Tempo e Memória:",
        f"- Tempo total: {resumo_exec['tempo_total_s']:.1f}s",
        f"- Pico de RSS (processo): {resumo_exec['rss_peak_humano']}",
        f"- Pico de memória Python (tracemalloc): {resumo_exec['py_peak_humano']}",
    ]
    for c in resumo_exec["checkpoints"]:
        txt.append(f"  > {c['etapa']}: {c['tempo_s']:.1f}s | RSS {c['rss_humano']} | PyCur {c['py_current_humano']} | PyPeak {c['py_peak_humano']}")
    Path("relatorio_execucao.txt").write_text("\n".join(txt), encoding="utf-8")
    log.info("relatorio_execucao.txt gerado.")


# def main():
#     # === CONFIG ===
#     ARQUIVO_UNICO = "csv_unificado.csv"  # ajuste o nome se necessário
#     print(f"Lendo arquivo único: {ARQUIVO_UNICO}...")

#     # 1) Carregar CSV
#     df = _read_csv_fast(ARQUIVO_UNICO)

#     # 2) Limpeza básica das colunas
#     df = limpar_valores(df)
#     df = df.sort_values(["DataHora"])

#     # Preencher vazios com zero, igual no original
#     num_cols = df.select_dtypes(include=[np.number]).columns
#     obj_cols = df.select_dtypes(exclude=[np.number]).columns
#     df[num_cols] = df[num_cols].fillna(0)
#     df[obj_cols] = df[obj_cols].fillna("0")

#     medidor = Medidor()
#     print("Preparando histórico e binarizando DiaSemChuva...")
#     modelo = PrevisorQueimadas()
#     hist = modelo.preparar_basico(df)  # inclui binarização de DiaSemChuva

#     # 3) Treino do modelo
#     print("Iniciando treino do modelo...")
#     df_train = hist.dropna(subset=["FRP"])
#     train_agg = modelo._agregar_treino(df_train)
#     X = train_agg[modelo.cat_cols + modelo.num_cols]
#     y = train_agg["FRP"].astype("float32")
#     X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

#     if modelo.backend == "lgbm":
#         for c in modelo.cat_cols:
#             X_tr[c] = X_tr[c].astype("category")
#             X_te[c] = X_te[c].astype("category")
#         modelo.model.fit(X_tr, y_tr, categorical_feature=modelo.cat_cols)
#         y_pr = modelo.model.predict(X_te)
#     else:
#         modelo.pipe.fit(X_tr, y_tr)
#         y_pr = modelo.pipe.predict(X_te)

#     print(f"Métricas:")
#     print(f" - MAE={mean_absolute_error(y_te, y_pr):.3f}")
#     print(f" - RMSE={RMSE(y_te, y_pr):.3f}")
#     print(f" - R²={r2_score(y_te, y_pr):.3f}")

#     modelo._hist = hist  # salvar histórico para as previsões futuras

#     # 4) Gerar previsões para 10 anos futuros
#     print("Gerando previsões futuras (10 anos)...")
#     out_path, linhas_previstas = modelo.prever_10_anos(medidor)
#     print(f"Previsão concluída. Arquivo salvo em: {out_path}")
#     print(f"Total de linhas previstas: {linhas_previstas:,}")

#     # 5) Resumo de execução (opcional)
#     resumo = medidor.resumo()
#     print(f"Tempo total: {resumo['tempo_total_s']:.2f}s")

def main():
    medidor = Medidor()
    in_path = sys.argv[1] if len(sys.argv) > 1 else None

    if in_path and Path(in_path).exists():
        log.info(f"Lendo {in_path}…")
        df = _read_csv_fast(in_path)
        df = limpar_valores(df)
        df = df.sort_values(["DataHora"])
        # preencher vazios com zero
        num_cols = df.select_dtypes(include=[np.number]).columns
        obj_cols = df.select_dtypes(exclude=[np.number]).columns
        df[num_cols] = df[num_cols].fillna(0)
        df[obj_cols] = df[obj_cols].fillna("0")
        Path("csv_unificado.csv").unlink(missing_ok=True)
        df.to_csv("csv_unificado.csv", index=False)
        arq_info = info_arquivos([in_path]); linhas_lidas = len(df)
        linhas_unificadas = len(df); medidor.marca("entrada-unica")
    else:
        unificado, arq_info, linhas_lidas, linhas_unificadas = juntar_csvs_2015_2025(medidor)
        df = _read_csv_fast(unificado)

    modelo = PrevisorQueimadas()
    hist = modelo.preparar_basico(df)
    df_train = hist.dropna(subset=["FRP"])
    train_agg = modelo._agregar_treino(df_train)
    X = train_agg[modelo.cat_cols + modelo.num_cols]; y = train_agg["FRP"].astype("float32")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    log.info(f"Treinando ({modelo.backend.upper()})…")
    if modelo.backend == "lgbm":
        for c in modelo.cat_cols: X_tr[c] = X_tr[c].astype("category"); X_te[c] = X_te[c].astype("category")
        modelo.model.fit(X_tr, y_tr, categorical_feature=modelo.cat_cols)
        y_pr = modelo.model.predict(X_te)
    else:
        modelo.pipe.fit(X_tr, y_tr); y_pr = modelo.pipe.predict(X_te)

    mae = float(mean_absolute_error(y_te, y_pr))
    rmse = float(RMSE(y_te, y_pr))
    r2 = float(r2_score(y_te, y_pr))
    log.info(f"MAE={mae:.3f} | RMSE={rmse:.3f} | R2={r2:.3f}")
    medidor.marca("treino-final")

    modelo._hist = hist
    out_path, linhas_previstas = modelo.prever_10_anos(medidor)

    resumo_exec = medidor.resumo()
    treino_metrics = {"mae": mae, "rmse": rmse, "r2": r2}
    salvar_relatorio(arq_info, resumo_exec, treino_metrics, linhas_unificadas, linhas_lidas, linhas_previstas, modelo.backend)

    log.info(f"Concluído. Arquivos: {out_path}, csv_unificado.csv, relatorio_execucao.txt")

if __name__ == "__main__":
    main()
