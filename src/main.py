#Nome: Camila de Oliveira Gomes

import os
import numpy as np
import matplotlib.pyplot as plt
import math

from dados_ascii import gerar_mensagem_padrao, texto_para_bits, bits_para_texto
from codificacao import codificar_canal, decodificar_canal
from modulacao import modular, demodular
from canal import adicionar_ruido_awgn


def ber_teorica_bpsk_qpsk(eb_n0_db: np.ndarray) -> np.ndarray:
    eb_n0_lin = 10.0 ** (eb_n0_db / 10.0)
    return np.array([0.5 * math.erfc(math.sqrt(val)) for val in eb_n0_lin])


def simular_enlace(
    bits_tx: np.ndarray,
    esquema_codigo: str,
    esquema_mod: str,
    eb_n0_db: float,
    semente: int = 42,
) -> tuple[float, int, np.ndarray]:
    
    # --- TRANSMISSOR ---
    sinais_tx = codificar_canal(bits_tx, esquema_codigo)
    simbolos_tx = modular(sinais_tx, esquema_mod)

    k = 1 if esquema_mod.upper() == "BPSK" else 2
    rc = 1.0 if esquema_codigo.upper() == "NRZ" else 0.5

     # --- CANAL AWGN ---
    simbolos_rx = adicionar_ruido_awgn(
        simbolos_tx,
        eb_n0_db=eb_n0_db,
        bits_por_simbolo=k,
        taxa_codigo=rc,
        semente=semente,
    )

    # --- RECEPTOR ---
    sinais_rx = demodular(simbolos_rx, esquema_mod)
    bits_rx = decodificar_canal(sinais_rx, esquema_codigo)

    # Contagem de erros e cálculo da BER
    erros = int(np.sum(bits_tx != bits_rx))
    ber = erros / len(bits_tx)
    return ber, erros, bits_rx


#Gerar logs e gráficos
def main():
    # Gerar o arquivo de logs
    os.makedirs("resultados", exist_ok=True)
    log_linhas = []

    def registrar(texto: str = ""):
        log_linhas.append(texto)

    mensagem_original = gerar_mensagem_padrao(repeticoes=60)
    bits_tx = texto_para_bits(mensagem_original)
    registrar(f"Caracteres ASCII          : {len(mensagem_original)} bytes")
    registrar(f"Bits simulados            : {len(bits_tx)} bits")
    registrar(f"Mensagem                  : '{mensagem_original[:62]}...'")
    registrar("-" * 100)

    faixa_snr_db = np.arange(0, 13, 1, dtype=float)
    combinacoes = [
        ("NRZ", "BPSK", "NRZ + BPSK (1.0 bit/s/Hz)", "#1f77b4", "o", "-"),
        ("NRZ", "QPSK", "NRZ + QPSK (2.0 bit/s/Hz)", "#ff7f0e", "s", "-"),
        ("MANCHESTER", "BPSK", "MANCHESTER + BPSK (0.5 bit/s/Hz)", "#2ca02c", "^", "-"),
        ("MANCHESTER", "QPSK", "MANCHESTER + QPSK (1.0 bit/s/Hz)", "#d62728", "d", "-"),
    ]

    resultados_ber = {}

    #Adicionar dados no arquivo de logs
    for cod, mod, rotulo, _, _, _ in combinacoes:
        bers = []
        registrar("\n" + " " * 30 + f"CENÁRIO: {rotulo}")
        registrar(f"{'SNR (dB)':<10} | {'Erros':<8} | {'BER':<12} | {'Mensagem Recebida'}")
        registrar("-" * 101)

        for idx, snr in enumerate(faixa_snr_db):
            ber, erros, bits_rx = simular_enlace(
                bits_tx, cod, mod, eb_n0_db=snr, semente=100 + idx
            )
            bers.append(ber)
            msg_rx = bits_para_texto(bits_rx[: 62 * 8])
            registrar(f"{snr:6.1f} dB  | {erros:<8d} | {ber:<12.6e} | {msg_rx}")

        resultados_ber[rotulo] = np.array(bers)

    # Gráfico de BER VS. SNR (dB)
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    ber_teorica = ber_teorica_bpsk_qpsk(faixa_snr_db)
    ax1.semilogy(
        faixa_snr_db, ber_teorica, "k--", linewidth=2.0, label="Teórico BPSK/QPSK (AWGN)"
    )

    for _, _, rotulo, cor, marcador, estilo in combinacoes:
        y_plot = np.where(resultados_ber[rotulo] > 0, resultados_ber[rotulo], np.nan)
        ax1.semilogy(
            faixa_snr_db,
            y_plot,
            color=cor,
            marker=marcador,
            linestyle=estilo,
            linewidth=1.8,
            markersize=6,
            label=rotulo,
        )

    ax1.set_title(
        "Desempenho de Sistemas Digitais: BER vs. SNR (Eb/N0) em Canal AWGN",
        fontsize=12.5,
        fontweight="bold",
    )
    ax1.set_xlabel("Relação Sinal-Ruído por Bit — Eb/N0 (dB)", fontsize=11)
    ax1.set_ylabel("Taxa de Erro de Bits (BER)", fontsize=11)
    ax1.set_xlim(0, 12)
    ax1.set_ylim(1e-5, 1)
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=9.5)
    plt.tight_layout()
    caminho_graf1 = os.path.join("resultados", "grafico_ber_vs_snr.png")
    plt.savefig(caminho_graf1, dpi=300)

    # Gráfico de Constelação QPSK sobre o ruído
    sinais_amostra = codificar_canal(bits_tx[:2000], "NRZ")
    simbolos_qpsk = modular(sinais_amostra, "QPSK")

    fig2, axs = plt.subplots(1, 2, figsize=(11, 5))
    for ax, snr_exemplo, titulo in [
        (axs[0], 3.0, "Constelação QPSK — Alto Ruído (Eb/N0 = 3 dB)"),
        (axs[1], 12.0, "Constelação QPSK — Baixo Ruído (Eb/N0 = 12 dB)"),
    ]:
        rx_qpsk = adicionar_ruido_awgn(simbolos_qpsk, eb_n0_db=snr_exemplo, bits_por_simbolo=2, semente=7)
        ax.scatter(np.real(rx_qpsk), np.imag(rx_qpsk), s=10, alpha=0.45, color="#1f77b4", label="Recebidos")
        ideais = np.array([1+1j, 1-1j, -1+1j, -1-1j]) / np.sqrt(2.0)
        ax.scatter(np.real(ideais), np.imag(ideais), s=90, color="#d62728", marker="X", label="Ideais")
        ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)
        ax.axvline(0, color="black", linewidth=0.8, alpha=0.5)
        ax.set_title(titulo, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Componente em Fase (I)")
        ax.set_ylabel("Componente em Quadratura (Q)")
        ax.set_xlim(-1.8, 1.8)
        ax.set_ylim(-1.8, 1.8)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    caminho_graf2 = os.path.join("resultados", "grafico_constelacoes.png")
    plt.savefig(caminho_graf2, dpi=300)

    caminho_log = os.path.join("resultados", "log_simulacao.txt")
    with open(caminho_log, "w", encoding="utf-8") as f:
        f.write("\n".join(log_linhas))

    print("Arquivos salvos com sucesso na pasta 'resultados/'")
    print(" ")
    plt.show()


if __name__ == "__main__":
    main()
