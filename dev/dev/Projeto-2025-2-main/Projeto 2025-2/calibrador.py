from utils import safe_imread
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog
import sys
from pathlib import Path
import json
import os

CONFIG_FILE = "config.json"

# --- CAMINHO ATUALIZADO ---
# Pasta de imagens dentro do projeto
MASTER_IMAGE_PATH = Path("images")
DATASET_ORIG_DIR = MASTER_IMAGE_PATH
DATASET_GABARITO_DIR = MASTER_IMAGE_PATH
# --- FIM DA ATUALIZAÇÃO ---


# --- 1. IMPORTANDO FUNÇÕES DO BANCO DE DADOS ---
try:
    from database_manager import get_images_by_ids, get_calibration_params, save_calibration_params
except ImportError:
    print("[ERRO FATAL] Não foi possível encontrar 'database_manager.py'.")
    print("Verifique se este script está na mesma pasta que ele.")
    sys.exit(1)


def nada(x):
    pass

# --- (Função 'carregar_config' (usada como FALLBACK) sem alterações) ---


def carregar_config():
    try:
        with open(CONFIG_FILE, "r") as f:
            print(f"Carregando configurações GLOBAIS de {CONFIG_FILE}...")
            return json.load(f)
    except Exception as e:
        print(f"Erro ao carregar {CONFIG_FILE}: {e}. Usando valores padrão.")
        return {
            "lower_hsv": [0, 20, 20], "upper_hsv": [40, 255, 255],
            "kernel_open": 3, "kernel_close": 5, "min_area": 500,
            "use_exg": True, "exg_thresh": 0.6, "combine_mode": "and"
        }

# --- (FunÇÃO PRINCIPAL MODIFICADA - PARA USAR ID) ---


def calibrar_por_id():

    # --- 1. PERGUNTAR O ID ---
    image_id_para_calibrar = None
    try:
        id_input = input(
            "Digite o ID da imagem que você quer calibrar (do banco de dados): ")
        image_id_para_calibrar = int(id_input)
    except ValueError:
        print("ID inválido. Deve ser um número. Encerrando.")
        return

    # --- 2. BUSCAR IMAGEM E CALIBRAÇÃO NO BANCO ---
    trabalho_lista = get_images_by_ids([image_id_para_calibrar])
    if not trabalho_lista:
        print(
            f"Erro: Imagem com ID {image_id_para_calibrar} não encontrada no banco.")
        print("Verifique se você 'Adicionou a Imagem' pela interface gráfica primeiro.")
        return

    # Guarda o caminho do banco (pode estar desatualizado)
    img_path_db = trabalho_lista[0]['file_path']

    # --- CORREÇÃO DE CAMINHO ---
    # Constroi o caminho NOVO e CORRETO baseado no nome do arquivo
    img_name = Path(img_path_db).name
    img_path_local = MASTER_IMAGE_PATH / img_name
    # --- FIM DA CORREÇÃO ---

    img_original = safe_imread(str(img_path_local))
    if img_original is None:
        print(
            f"Erro: Não foi possível carregar a imagem em: {img_path_local.resolve()}")
        print(f"(Caminho original do DB era: {img_path_db})")
        print("Verifique se o arquivo realmente existe na pasta 'Imagens'.")
        return

    # Busca a calibração específica para este ID
    print(f"Buscando calibração salva para o ID {image_id_para_calibrar}...")
    config_inicial = get_calibration_params(image_id_para_calibrar)

    if config_inicial:
        print("Calibração específica encontrada! Carregando.")
    else:
        print("Nenhuma calibração específica. Carregando do 'config.json' global como ponto de partida.")
        config_inicial = carregar_config()

    # --- (Restante do setup da imagem e janelas - sem alterações) ---
    h, w = img_original.shape[:2]
    max_dim = 800
    if h > max_dim or w > max_dim:
        escala = max_dim / max(h, w)
        img = cv2.resize(img_original, None, fx=escala,
                         fy=escala, interpolation=cv2.INTER_AREA)
    else:
        img = img_original.copy()

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    cv2.namedWindow("Mascara")
    cv2.namedWindow("Resultado (Overlay)")
    cv2.namedWindow("Controles HSV")
    cv2.namedWindow("Controles Morfologia")

    cv2.moveWindow("Controles HSV", 0, 0)
    cv2.moveWindow("Controles Morfologia", 0, 300)
    cv2.moveWindow("Mascara", 650, 0)
    cv2.moveWindow("Resultado (Overlay)", 650, 450)

    # --- (Carrega os sliders com a config_inicial (do DB ou JSON)) ---
    config = config_inicial
    cv2.createTrackbar("H Min", "Controles HSV",
                       config["lower_hsv"][0], 179, nada)
    cv2.createTrackbar("S Min", "Controles HSV",
                       config["lower_hsv"][1], 255, nada)
    cv2.createTrackbar("V Min", "Controles HSV",
                       config["lower_hsv"][2], 255, nada)
    cv2.createTrackbar("H Max", "Controles HSV",
                       config["upper_hsv"][0], 179, nada)
    cv2.createTrackbar("S Max", "Controles HSV",
                       config["upper_hsv"][1], 255, nada)
    cv2.createTrackbar("V Max", "Controles HSV",
                       config["upper_hsv"][2], 255, nada)

    cv2.createTrackbar("Kernel Open (impar)",
                       "Controles Morfologia", config["kernel_open"], 31, nada)
    cv2.createTrackbar("Kernel Close (impar)",
                       "Controles Morfologia", config["kernel_close"], 31, nada)

    min_area_inicial = config.get(
        "min_component_area", config.get("min_area", 500))
    cv2.createTrackbar("Min Area (x100)", "Controles Morfologia",
                       int(min_area_inicial / 100), 100, nada)

    print("\nINICIANDO CALIBRAÇÃO INTERATIVA...")
    print(
        f"Ajustando parâmetros para a IMAGEM ID: {image_id_para_calibrar} ({Path(img_path_local).name})")
    print("Pressione 'q' para SALVAR CALIBRAÇÃO (sliders) NO BANCO e SAIR.")
    print("Pressione 's' para SALVAR GABARITO (máscara) para o TREINO DA IA.")

    last_config = {}
    last_mask = None

    # --- (Loop de calibração - sem alterações na lógica de filtro) ---
    while True:
        # (O loop de leitura dos sliders e processamento de imagem permanece o mesmo)
        h_min = cv2.getTrackbarPos("H Min", "Controles HSV")
        s_min = cv2.getTrackbarPos("S Min", "Controles HSV")
        v_min = cv2.getTrackbarPos("V Min", "Controles HSV")
        h_max = cv2.getTrackbarPos("H Max", "Controles HSV")
        s_max = cv2.getTrackbarPos("S Max", "Controles HSV")
        v_max = cv2.getTrackbarPos("V Max", "Controles HSV")

        k_open = cv2.getTrackbarPos(
            "Kernel Open (impar)", "Controles Morfologia")
        k_close = cv2.getTrackbarPos(
            "Kernel Close (impar)", "Controles Morfologia")
        min_area = cv2.getTrackbarPos(
            "Min Area (x100)", "Controles Morfologia") * 100

        k_open = k_open if k_open % 2 == 1 else (
            k_open + 1 if k_open > 0 else 0)
        k_close = k_close if k_close % 2 == 1 else (
            k_close + 1 if k_close > 0 else 0)

        lower = np.array([h_min, s_min, v_min])
        upper = np.array([h_max, s_max, v_max])
        mask = cv2.inRange(hsv, lower, upper)

        if k_open > 0:
            k_open_el = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (k_open, k_open))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open_el)
        if k_close > 0:
            k_close_el = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (k_close, k_close))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close_el)

        if min_area > 0:
            num, labels, stats, _ = cv2.connectedComponentsWithStats(
                mask, connectivity=8)
            out_mask = np.zeros_like(mask)
            for i in range(1, num):
                area = stats[i, cv2.CC_STAT_AREA]
                if area >= min_area:
                    out_mask[labels == i] = 255
            mask = out_mask

        last_mask = mask
        overlay_img = img.copy()
        overlay_img[mask > 0] = [0, 0, 255]
        resultado = cv2.addWeighted(overlay_img, 0.7, img, 0.3, 0)

        cv2.imshow("Mascara", mask)
        cv2.imshow("Resultado (Overlay)", resultado)

        current_config = {
            "lower_hsv": [h_min, s_min, v_min],
            "upper_hsv": [h_max, s_max, v_max],
            "kernel_open": k_open,
            "kernel_close": k_close,
            "min_component_area": min_area,
            "use_exg": config.get("use_exg", True),
            "exg_thresh": config.get("exg_thresh", 0.6),
            "combine_mode": config.get("combine_mode", "and")
        }

        last_config = current_config
        # --- FIM DO LOOP DE PROCESSAMENTO ---

        key = cv2.waitKey(1) & 0xFF

        # --- LÓGICA DAS TECLAS (COM MODIFICAÇÃO NO 'q') ---

        if key == ord('q'):
            # 'q' = Salvar Configuração Específica no Banco e Sair
            print(
                f"\nSaindo e salvando configuração para o ID {image_id_para_calibrar} no banco de dados...")
            save_calibration_params(image_id_para_calibrar, last_config)
            break

        # --- LÓGICA DA TECLA 's' CORRIGIDA ---
        if key == ord('s'):
            # 's' = Salvar Gabarito
            # USA O NOME DA IMAGEM ORIGINAL PARA CRIAR A MÁSCARA
            print("\nSalvando máscara com nome original...")
            try:
                # Pega o nome base (stem) da imagem original que está sendo calibrada
                original_stem = Path(img_path_local).stem

                # Define o nome da máscara baseado no original
                mask_name = f"{original_stem}_mask.png"

                # Salva na pasta MESTRE de gabaritos
                dest_mask = DATASET_GABARITO_DIR / mask_name

                # Salva APENAS a máscara
                cv2.imwrite(str(dest_mask), last_mask)

                print(f"SUCESSO! Máscara salva em:")
                # .resolve() mostra o caminho completo
                print(f"  {dest_mask.resolve()}")
            except Exception as e:
                print(f"[ERRO] Falha ao salvar gabarito: {e}")
                # Este print de erro agora deve mostrar o OSError de acentuação
        # --- FIM DA CORREÇÃO ---

    # --- Fim do Loop ---
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # Chama a função original que pega por ID
    calibrar_por_id()
