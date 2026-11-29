#Nome: Camila de Oliveira Gomes

import numpy as np


def gerar_mensagem_padrao(repeticoes: int = 60) -> str:
  
    frase_base = (
        "UNISINOS - Redes de Computadores 2026/02: "
        "Analise de BER e Eficiencia Espectral (BPSK vs QPSK). "
    )
    return frase_base * repeticoes


def texto_para_bits(mensagem: str) -> np.ndarray:
    
    try:
        dados_bytes = mensagem.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError(
            "A mensagem deve conter apenas caracteres ASCII padrão (sem acentos)."
        ) from exc

    bits = [int(bit) for byte in dados_bytes for bit in format(byte, "08b")]
    return np.array(bits, dtype=int)


def bits_para_texto(bits: np.ndarray) -> str:
   
    tamanho_valido = (len(bits) // 8) * 8
    caracteres = []

    for i in range(0, tamanho_valido, 8):
        byte_bits = bits[i : i + 8]
        valor = int("".join(str(int(b)) for b in byte_bits), 2)
        caracteres.append(chr(valor) if 32 <= valor <= 126 else "?")

    return "".join(caracteres)