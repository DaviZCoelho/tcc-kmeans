from itertools import combinations
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


DIMENSOES = [
    "Frequência de uso",
    "Utilidade e hábito",
    "Facilidade de uso",
    "Finalidades de uso",
    "Confiança nas respostas",
    "Postura crítica",
    "Terceirização",
    "Preocupação ética",
    "Receio de dependência",
    "Incentivo social",
    "Preferência por estudar sem IA",
]
VALORES_K = range(2, 7)


def criar_modelo(k, semente=42):
    """Mantém os mesmos parâmetros em todas as execuções."""
    return KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=50,
        max_iter=300,
        random_state=semente,
        algorithm="lloyd",
    )


def carregar_dados(caminho):
    """Seleciona apenas as 11 dimensões temáticas, pelo nome."""
    df = pd.read_excel(caminho)
    faltantes = [nome for nome in DIMENSOES if nome not in df.columns]
    if faltantes:
        raise ValueError(f"Colunas não encontradas: {', '.join(faltantes)}")

    X = df[DIMENSOES].copy()
    X = X.apply(pd.to_numeric, errors="raise")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Existem valores ausentes ou não finitos nas dimensões.")
    if len(X) <= max(VALORES_K):
        raise ValueError("Número de participantes insuficiente para testar todos os valores de k.")
    for nome in DIMENSOES:
        limite = 6 if nome == "Frequência de uso" else 5
        if not X[nome].between(1, limite).all():
            raise ValueError(f"Valores fora da escala esperada: {nome}")
    if (X.std(ddof=0) == 0).any():
        raise ValueError("Existe uma dimensão com variância zero.")
    return X


def main():
    parser = argparse.ArgumentParser(description="Análise de agrupamento por K-Means.")
    parser.add_argument("planilha", nargs="?", help="Caminho da planilha .xlsx")
    args = parser.parse_args()

    # Aceita qualquer nome de arquivo; dados.xlsx é apenas o padrão.
    caminho = Path(args.planilha or "dados.xlsx").expanduser()
    if args.planilha is None and not caminho.is_file():
        entrada = input("Informe o caminho da planilha Excel: ").strip().strip('"').strip("'")
        caminho = Path(entrada).expanduser()
    if not caminho.is_file():
        parser.error(f"Planilha não encontrada: {caminho}")

    # 1. Importação e validação dos dados
    try:
        X = carregar_dados(caminho)
    except (ValueError, OSError, TypeError) as erro:
        parser.error(str(erro))

    print("Dimensões da matriz:", X.shape)
    print("\nAtributos selecionados:")
    print(X.columns.tolist())
    print("\nTipos dos dados:")
    print(X.dtypes)
    print("\nValores ausentes:")
    print(X.isnull().sum())
    print("\nEstatísticas descritivas:")
    print(X.describe().round(3).to_string())

    # 2. Padronização por Z-score (sem arredondar a matriz)
    scaler = StandardScaler()
    X_padronizado = pd.DataFrame(
        scaler.fit_transform(X), columns=X.columns, index=X.index
    )
    print("\nPrimeiras cinco linhas após a padronização:")
    print(X_padronizado.head().round(4).to_string())
    print("\nMédia dos atributos padronizados:")
    print(X_padronizado.mean().round(6))
    print("\nDesvio-padrão dos atributos padronizados:")
    print(X_padronizado.std(ddof=0).round(6))
    print("\nDimensões da matriz padronizada:")
    print(X_padronizado.shape)

    # 3. K-Means e métricas de avaliação
    resultados = []
    modelos = {}
    for k in VALORES_K:
        modelo = criar_modelo(k)
        grupos = modelo.fit_predict(X_padronizado)
        tamanhos = pd.Series(grupos).value_counts().sort_index()
        resultados.append({
            "K": k,
            "Inércia": modelo.inertia_,
            "Silhueta": silhouette_score(X_padronizado, grupos),
            "Davies-Bouldin": davies_bouldin_score(X_padronizado, grupos),
            "Tamanho dos grupos": tamanhos.tolist(),
        })
        modelos[k] = modelo

    tabela_resultados = pd.DataFrame(resultados)
    print("\nVersão do Scikit-learn:", sklearn.__version__)
    print("\nRESULTADOS DO K-MEANS:")
    print(tabela_resultados.round(4).to_string(index=False))

    # 4. Caracterização dos centroides (soluções examinadas inicialmente)
    for k in [2, 3, 5]:
        modelo = modelos[k]
        indice = [f"Grupo {i}" for i in range(k)]
        centroides = pd.DataFrame(
            modelo.cluster_centers_, columns=X.columns, index=indice
        )
        centroides_originais = pd.DataFrame(
            scaler.inverse_transform(modelo.cluster_centers_),
            columns=X.columns, index=indice,
        )
        print(f"\n{'=' * 70}")
        print(f"CARACTERIZAÇÃO DOS GRUPOS — K = {k}")
        print("=" * 70)
        print("\nCentroides padronizados (Z-score):")
        print(centroides.T.round(3).to_string())
        print("\nCentroides na escala original:")
        print(centroides_originais.T.round(3).to_string())

    # 5. Estabilidade: ARI entre partições de 20 sementes diferentes
    print("\nANÁLISE DE ESTABILIDADE")
    for k in VALORES_K:
        particoes = [
            criar_modelo(k, semente).fit_predict(X_padronizado)
            for semente in range(20)
        ]
        valores_ari = [
            adjusted_rand_score(a, b)
            for a, b in combinations(particoes, 2)
        ]
        print(f"\nK = {k}")
        print(f"ARI médio: {np.mean(valores_ari):.4f}")
        print(f"ARI mínimo: {np.min(valores_ari):.4f}")
        print(f"Desvio-padrão: {np.std(valores_ari):.4f}")

    # 6. Exportação local das dimensões não padronizadas para o Orange
    destino = Path("dados_orange.xlsx")
    # Não sobrescreve a planilha de entrada se ela tiver esse nome.
    if destino.resolve() != caminho.resolve():
        X.to_excel(destino, index=False)
        print(f"\nPlanilha para o Orange: {destino.resolve()}")
    else:
        print("\nExportação dispensada: a entrada já é dados_orange.xlsx.")


if __name__ == "__main__":
    main()
