# adicionar_imagem_gui.py
#
# Este arquivo agora serve como um módulo de utilidade.
# Ele fornece a lógica de renomeação de arquivos para a interface gráfica.

import tkinter as tk
from tkinter import filedialog
from pathlib import Path
import shutil
import sys
import os
import json
import numpy as np

try:
    from database_manager import add_image, update_image_analysis_result
except ImportError:
    pass

# --- Constantes ---
CONFIG_FILE = "config.json"

# --- CAMINHO ATUALIZADO ---
# Pasta de imagens dentro do projeto
IMAGE_DIR = Path("images")
# --- FIM DA ATUALIZAÇÃO ---


# --- FUNÇÃO DE RENOMEAÇÃO (Usada pela interface_gui.py) ---
def get_next_available_path(img_dir: Path, extension: str) -> tuple[str, Path]:
    """
    Encontra o próximo nome de arquivo sequencial disponível.
    """
    base_name = "imagem_"
    count = 1
    new_filename = f"{base_name}{count:05d}{extension}"
    destination_path = img_dir / new_filename

    while destination_path.exists():
        count += 1
        new_filename = f"{base_name}{count:05d}{extension}"
        destination_path = img_dir / new_filename

    return new_filename, destination_path
