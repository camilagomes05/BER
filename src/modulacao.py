#Nome: Camila de Oliveira Gomes

import numpy as np


def modular(sinais: np.ndarray, esquema: str = "BPSK") -> np.ndarray:
    esquema = esquema.upper()
    if esquema == "BPSK":
        return sinais.astype(complex)
    elif esquema == "QPSK":
        if len(sinais) % 2 != 0:
            raise ValueError("Número de sinais deve ser par para modulação QPSK.")
        in_phase = sinais[0::2]
        quadrature = sinais[1::2]
        return (in_phase + 1j * quadrature) / np.sqrt(2.0)
    else:
        raise ValueError(f"Modulação não suportada: {esquema}")


def demodular(simbolos_rx: np.ndarray, esquema: str = "BPSK") -> np.ndarray:
    esquema = esquema.upper()
    if esquema == "BPSK":
        return np.real(simbolos_rx)
    elif esquema == "QPSK":
        sinais_rx = np.empty(len(simbolos_rx) * 2, dtype=float)
        sinais_rx[0::2] = np.real(simbolos_rx) * np.sqrt(2.0)
        sinais_rx[1::2] = np.imag(simbolos_rx) * np.sqrt(2.0)
        return sinais_rx
    else:
        raise ValueError(f"Modulação não suportada: {esquema}")