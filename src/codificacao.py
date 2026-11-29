#Nome: Camila de Oliveira Gomes

import numpy as np


def codificar_canal(bits: np.ndarray, esquema: str = "MANCHESTER") -> np.ndarray:

    esquema = esquema.upper()
    if esquema == "NRZ":
        return np.where(bits == 1, 1.0, -1.0)
    elif esquema == "MANCHESTER":
        sinais = np.empty(len(bits) * 2, dtype=float)
        sinais[0::2] = np.where(bits == 1, 1.0, -1.0)
        sinais[1::2] = np.where(bits == 1, -1.0, 1.0)
        return sinais
    else:
        raise ValueError(f"Esquema de codificacao desconhecido: {esquema}")


def decodificar_canal(simbolos_rx: np.ndarray, esquema: str = "MANCHESTER") -> np.ndarray:

    esquema = esquema.upper()
    if esquema == "NRZ":
        return (simbolos_rx >= 0.0).astype(int)
    elif esquema == "MANCHESTER":
        if len(simbolos_rx) % 2 != 0:
            raise ValueError("Sinal Manchester recebido deve ter comprimento par.")
        primeira_metade = simbolos_rx[0::2]
        segunda_metade = simbolos_rx[1::2]
        metrica = primeira_metade - segunda_metade
        return (metrica >= 0.0).astype(int)
    else:
        raise ValueError(f"Esquema de codificacao desconhecido: {esquema}")