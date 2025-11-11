# utils.py
# Caixa de ferramentas central para funções auxiliares do projeto.

import cv2
import numpy as np
from pathlib import Path

# --- Função de Leitura Robusta ---
# (Baseada no Reconhecedor de imagem.py e calibrador.py)


def safe_imread(path: str, grayscale=False):
    """Lê imagem de caminhos complexos (acentos, etc.), com opção para escala de cinza."""
    p = Path(path)
    if not p.exists():
        print(f"[AVISO] Caminho não existe ao carregar imagem: {p}")
        return None
    try:
        read_mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_UNCHANGED
        data = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(data, read_mode)
        if img is None:
            raise ValueError("imdecode falhou")
    except Exception:
        # Tenta o imread padrão como fallback
        img = cv2.imread(str(p), read_mode)

    if img is None:
        print(f"[AVISO] Falha completa ao ler: {p}")
        return None

    # BGRA -> BGR (se não for grayscale)
    if not grayscale and img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    # Garante que máscaras (se lidas) tenham dimensão extra
    if grayscale and img.ndim == 2:
        img = np.expand_dims(img, axis=-1)

    return img

# --- Função de Métrica ---
# (Baseada no detect_desmatamento.py e processador_automatico.py)


def compute_metrics(mask: np.ndarray) -> dict:
    """Calcula métricas a partir de uma máscara binária."""
    mask_bin = (mask > 128).astype(np.uint8)  # Converte para 0 ou 1
    total = mask_bin.size
    positive = int(mask_bin.sum())
    coverage = positive / total if total else 0.0
    return {"pixels_total": total, "pixels_desmatado": positive, "percentual": coverage * 100.0}

# --- Função de Overlay ---
# (Baseada no detect_desmatamento.py e processador_automatico.py)


def overlay_mask(bgr: np.ndarray, mask: np.ndarray, color=(0, 0, 255), alpha=0.5) -> np.ndarray:
    """Sobrepõe a máscara colorida semi-transparente."""
    overlay = bgr.copy()
    mask_u8 = (mask > 128).astype(np.uint8) * 255
    overlay[mask_u8 > 0] = color
    out = cv2.addWeighted(overlay, alpha, bgr, 1 - alpha, 0)
    return out

# --- Função de Criar Pasta ---
# (Baseada no detect_desmatamento.py e processador_automatico.py)


def ensure_dir(p: Path):
    """Garante que um diretório exista."""
    p.mkdir(parents=True, exist_ok=True)
    return p
