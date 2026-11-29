#Nome: Camila de Oliveira Gomes

import os
from math import erfc
import numpy as np
import matplotlib.pyplot as plt

from dados_ascii import gerar_mensagem_padrao, texto_para_bits, bits_para_texto
from codificacao import codificar_canal, decodificar_canal
from modulacao import modular, demodular
from canal import adicionar_ruido_awgn


def ber_teorica_psk(eb_n0_db: np.ndarray) -> np.ndarray:
    eb_n0_linear = 10.0 ** (eb_n0_db / 10.0)
    return np.array([0.5 * erfc(np.sqrt(x)) for x in eb_n0_linear], dtype=np.float64)


def calcular_eficiencia_espectral(esquema_codigo: str, esquema_mod: str) -> float:
    k = 2 if esquema_mod.upper() == "QPSK" else 1
    rc = 0.5 if esquema_codigo.upper() == "MANCHESTER" else 1.0
    return k * rc


def simular_enlace(
    bits_tx: np.ndarray,
    esquema_codigo: str,
    esquema_mod: str,
    faixa_snr_db: np.ndarray,
    semente_base: int = 42,
) -> dict:
    k = 2 if esquema_mod.upper() == "QPSK" else 1
    rc = 0.5 if esquema_codigo.upper() == "MANCHESTER" else 1.0

    # --- TRANSMISSOR ---
    sinais_tx = codificar_canal(bits_tx, esquema_codigo)
    simbolos_tx = modular(sinais_tx, esquema_mod)

    bers = []
    erros_totais = []
    textos_amostra = {}

    for idx, snr_db in enumerate(faixa_snr_db):
        # --- CANAL AWGN ---
        simbolos_rx = adicionar_ruido_awgn(
            simbolos_tx=simbolos_tx,
            eb_n0_db=float(snr_db),
            bits_por_simbolo=k,
            taxa_codigo=rc,
            semente=semente_base + idx,
        )

        # --- RECEPTOR ---
        sinais_rx = demodular(simbolos_rx, esquema_mod)
        bits_rx = decodificar_canal(sinais_rx, esquema_codigo)

        # Contagem de erros e cálculo da BER
        n_erros = int(np.sum(bits_tx != bits_rx))
        ber = n_erros / len(bits_tx)

        erros_totais.append(n_erros)
        bers.append(ber)

        textos_amostra[float(snr_db)] = bits_para_texto(bits_rx[: 96 * 8])

    return {
        "codigo": esquema_codigo,
        "modulacao": esquema_mod,
        "eficiencia": calcular_eficiencia_espectral(esquema_codigo, esquema_mod),
        "snr_db": faixa_snr_db,
        "ber": np.array(bers, dtype=np.float64),
        "erros": erros_totais,
        "textos_amostra": textos_amostra,
    }


def gerar_graficos(resultados: list[dict], pasta_saida: str = "resultados") -> None:
    os.makedirs(pasta_saida, exist_ok=True)
    faixa_snr = resultados[0]["snr_db"]
    ber_teorica = ber_teorica_psk(faixa_snr)

    # Gráfico de BER vs Eb/N0
    plt.figure(figsize=(9, 5.5))
    plt.semilogy(faixa_snr, ber_teorica, "k--", linewidth=2, label="Teórico BPSK/QPSK (AWGN)")

    estilos = [
        ("o-", "#1f77b4"),
        ("s-", "#ff7f0e"),
        ("^-", "#2ca02c"),
        ("d-", "#d62728"),
    ]

    for res, (marcador, cor) in zip(resultados, estilos):
        ber_plot = np.clip(res["ber"], 1e-6, 1.0)
        rotulo = f"{res['codigo']} + {res['modulacao']} ({res['eficiencia']:.1f} bit/s/Hz)"
        plt.semilogy(res["snr_db"], ber_plot, marcador, color=cor, linewidth=1.8, label=rotulo)

    plt.title("Desempenho de Taxa de Erro de Bits (BER) em Canal AWGN")
    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("BER (Escala Logarítmica)")
    plt.ylim(1e-5, 1.0)
    plt.grid(True, which="both", linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(pasta_saida, "grafico_ber_vs_snr.png"), dpi=150)
    plt.close()

    # Gráfico de Eficiência Espectral
    plt.figure(figsize=(8, 4.8))
    nomes = [f"{r['codigo']}\n+\n{r['modulacao']}" for r in resultados]
    valores = [r["eficiencia"] for r in resultados]
    cores = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    barras = plt.bar(nomes, valores, color=cores, width=0.5)
    for barra, val in zip(barras, valores):
        plt.text(
            barra.get_x() + barra.get_width() / 2,
            val + 0.05,
            f"{val:.1f} bit/s/Hz",
            ha="center",
            fontweight="bold",
        )

    plt.title("Comparação de Eficiência Espectral Nominal")
    plt.ylabel("Eficiência Espectral (bits/s/Hz)")
    plt.ylim(0, 2.4)
    plt.grid(axis="y", linestyle=":", alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(pasta_saida, "grafico_eficiencia_espectral.png"), dpi=150)
    plt.close()


def main() -> None:
    mensagem = gerar_mensagem_padrao(repeticoes=60)
    bits_tx = texto_para_bits(mensagem)
    faixa_snr = np.arange(0.0, 13.0, 1.0)

    combinacoes = [
        ("NRZ", "BPSK"),
        ("NRZ", "QPSK"),
        ("MANCHESTER", "BPSK"),
        ("MANCHESTER", "QPSK"),
    ]

    resultados = []
    for codigo, mod in combinacoes:
        res = simular_enlace(bits_tx, codigo, mod, faixa_snr)
        resultados.append(res)
        
    gerar_graficos(resultados)
    print("\nGráficos salvos com sucesso na pasta 'resultados/'.")
    print(" ")


if __name__ == "__main__":
    main()