#Nome: Camila de Oliveira Gomes

import numpy as np


def adicionar_ruido_awgn(
    simbolos_tx: np.ndarray,
    eb_n0_db: float,
    bits_por_simbolo: int = 1,
    taxa_codigo: float = 1.0,
    semente: int | None = None,
) -> np.ndarray:
  
    rng = np.random.default_rng(semente)

    energia_simbolo = np.mean(np.abs(simbolos_tx) ** 2)

    eb_n0_linear = 10.0 ** (eb_n0_db / 10.0)
    es_n0_linear = eb_n0_linear * bits_por_simbolo * taxa_codigo

    n0 = energia_simbolo / es_n0_linear
    desvio_padrao = np.sqrt(n0 / 2.0)

    ruido_i = rng.normal(0.0, desvio_padrao, size=simbolos_tx.shape)
    ruido_q = rng.normal(0.0, desvio_padrao, size=simbolos_tx.shape)

    return simbolos_tx + (ruido_i + 1j * ruido_q)