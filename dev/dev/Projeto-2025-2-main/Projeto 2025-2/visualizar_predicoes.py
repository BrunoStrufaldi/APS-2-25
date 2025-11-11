import sys
import argparse
from pathlib import Path
import numpy as np
import cv2
import tensorflow as tf
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os

# --- Bloco 1: Adiciona a pasta raiz ao sys.path ---
try:
    script_path = os.path.abspath(__file__)
    project_root = os.path.dirname(script_path)
    if project_root not in sys.path:
        sys.path.append(project_root)
except NameError:
    project_root = "."

# --- Bloco 2: Importações dos Módulos do Projeto ---
try:
    # A importação de treinar_ia agora é apenas para métricas
    from treinar_ia import dice_coef, dice_coef_loss, IMG_HEIGHT, IMG_WIDTH, VAL_SPLIT, find_original_image
    from utils import safe_imread  # Importa o safe_imread do utils
except ImportError as e:
    print(f"[ERRO FATAL] Falha ao importar módulos necessários: {e}")
    sys.exit(1)

# Importa o DB Manager separadamente
try:
    from database_manager import get_images_by_ids
except ImportError as e:
    print("[AVISO] database_manager.py não encontrado. Modo --id não funcionará.")
    def get_images_by_ids(id_list): return []


# --- Bloco 3: Configurações ---
MODEL_FILENAME = "modelo_unet_desmatamento.h5"
NUM_SAMPLES_TO_SHOW = 5
PREDICTION_THRESHOLD = 0.5

# --- CAMINHO ATUALIZADO ---
# Pasta de imagens dentro do projeto
MASTER_IMAGE_PATH = Path("images")
DATASET_ORIG_DIR = MASTER_IMAGE_PATH
DATASET_GABARITO_DIR = MASTER_IMAGE_PATH
# --- FIM DA ATUALIZAÇÃO ---


# --- Bloco 4: Função para Carregar Modelo ---
def carregar_modelo_ia(model_path_str):
    model_path = Path(model_path_str)
    if not model_path.exists():
        print(
            f"[ERRO FATAL] Arquivo do modelo não encontrado: {model_path_str}")
        sys.exit(1)
    print(f"Carregando modelo IA de: {model_path_str}...")
    try:
        model = tf.keras.models.load_model(
            model_path,
            custom_objects={'dice_coef': dice_coef,
                            'dice_coef_loss': dice_coef_loss}
        )
        print("Modelo IA carregado com sucesso.")
        return model
    except Exception as e:
        print(f"[ERRO FATAL] Falha ao carregar o modelo: {e}")
        sys.exit(1)

# --- Bloco 5: Função para Exibir Comparação (4 PAINÉIS) ---


def show_comparison(img_original, mask_true, mask_pred_prob, mask_pred_bin, title_prefix=""):
    """Mostra Original | Gabarito | Confiança (Prob) | Predição (Bin) lado a lado."""

    fig, axes = plt.subplots(1, 4, figsize=(24, 7))

    # --- 1. Imagem Original ---
    axes[0].imshow(cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"{title_prefix}Original")
    axes[0].axis('off')

    # --- 2. Máscara Verdadeira (Gabarito) ---
    if mask_true is not None:
        if mask_true.ndim == 3:
            mask_true = mask_true[:, :, 0]
        axes[1].imshow(mask_true, cmap='gray')
        axes[1].set_title("Gabarito (Máscara Real)")
    else:
        axes[1].text(0.5, 0.5, 'Gabarito não encontrado',
                     ha='center', va='center')
        axes[1].set_title("Gabarito")
    axes[1].axis('off')

    # --- 3. NOVO PAINEL: Mapa de Confiança (Probabilidade) ---
    if mask_pred_prob.ndim == 3:
        mask_pred_prob = mask_pred_prob[:, :, 0]
    im = axes[2].imshow(mask_pred_prob, cmap='gray', vmin=0.0, vmax=1.0)
    axes[2].set_title("Mapa de Confiança (0.0 a 1.0)")
    axes[2].axis('off')
    fig.colorbar(im, ax=axes[2], shrink=0.6)

    # --- 4. PAINEL ANTIGO: Predição Final (Binária) ---
    if mask_pred_bin.ndim == 3:
        mask_pred_bin = mask_pred_bin[:, :, 0]
    axes[3].imshow(mask_pred_bin, cmap='gray')
    axes[3].set_title(f"Predição Final (Limiar {PREDICTION_THRESHOLD})")
    axes[3].axis('off')

    plt.tight_layout()
    plt.show()

# --- Bloco 6: Função Principal de Visualização (MODIFICADA) ---


def visualizar(target_id=None):
    """Orquestra a visualização (por ID ou validação)."""
    print("Iniciando Visualizador de Predições da IA...")
    model = carregar_modelo_ia(MODEL_FILENAME)
    if model is None:
        return

    if target_id is not None:
        # --- MODO: Visualizar por ID Específico ---
        print(f"\nModo: Visualizar ID {target_id}")
        image_records = get_images_by_ids([target_id])
        if not image_records:
            print(f"[ERRO] Imagem com ID {target_id} não encontrada.")
            return
        img_record = image_records[0]
        img_path_str = img_record.get('file_path')
        if not img_path_str:
            print(
                f"[ERRO] Caminho do arquivo não encontrado para ID {target_id}.")
            return

        # --- CORREÇÃO DE CAMINHO ---
        img_name = Path(img_path_str).name
        img_path_local = DATASET_ORIG_DIR / img_name
        print(f"Carregando imagem: {img_path_local.resolve()}")
        # --- FIM DA CORREÇÃO ---

        img_original = safe_imread(str(img_path_local), grayscale=False)
        if img_original is None:
            print("[ERRO] Falha ao carregar imagem.")
            return
        original_h, original_w = img_original.shape[:2]

        # Tenta carregar o gabarito
        mask_true = None
        possible_mask_path = DATASET_GABARITO_DIR / \
            f"{img_path_local.stem}_mask.png"
        if possible_mask_path.exists():
            print(f"Carregando gabarito: {possible_mask_path}")
            mask_true = safe_imread(str(possible_mask_path), grayscale=True)
        else:
            print(
                f"[AVISO] Máscara/Gabarito não encontrada em {possible_mask_path}")

        # Pré-processa para a IA
        img_resized = cv2.resize(
            img_original, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
        img_normalized = img_resized / 255.0
        img_batch = np.expand_dims(img_normalized, axis=0)

        # Faz a Previsão
        print("Executando inferência...")
        predicted_mask_prob_256 = model.predict(
            img_batch)[0]  # Mapa de probabilidade 256x256

        # Pós-processa - Precisamos de AMBOS (probabilidade e binário) redimensionados
        predicted_mask_prob_final = cv2.resize(
            predicted_mask_prob_256, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
        predicted_mask_bin_256 = (
            predicted_mask_prob_256 > PREDICTION_THRESHOLD).astype(np.uint8)
        predicted_mask_bin_final = cv2.resize(
            predicted_mask_bin_256, (original_w, original_h), interpolation=cv2.INTER_NEAREST)

        # Mostra a Comparação de 4 painéis
        show_comparison(img_original, mask_true, predicted_mask_prob_final,
                        predicted_mask_bin_final, title_prefix=f"ID {target_id}: ")

    else:
        # --- MODO: Visualizar Amostras da Validação ---
        print("\nModo: Visualizar amostras do conjunto de validação.")

        # (Lógica para carregar e dividir o dataset)
        # Encontra todas as máscaras primeiro
        mask_paths_all = sorted(DATASET_GABARITO_DIR.glob("*_mask.*"))

        paired_paths = []
        for mask_p in mask_paths_all:
            original_stem = mask_p.stem.replace("_mask", "")
            img_p = find_original_image(DATASET_ORIG_DIR, original_stem)

            if img_p:
                paired_paths.append((img_p, mask_p))
            else:
                print(f"[AVISO] Máscara não encontrada para: {mask_p.name}")

        if not paired_paths:
            print("[ERRO] Nenhum par válido (imagem + máscara) encontrado.")
            return

        try:
            _, val_paths = train_test_split(
                paired_paths, test_size=VAL_SPLIT, random_state=42)
        except ValueError:  # Se houver poucos dados, usa todos
            val_paths = paired_paths

        if not val_paths:
            print("[ERRO] Nenhuma amostra de validação.")
            return

        print(f"Encontradas {len(val_paths)} amostras de validação.")
        samples_to_show = val_paths[:NUM_SAMPLES_TO_SHOW]

        for i, (img_path, mask_path) in enumerate(samples_to_show):
            print(
                f"\nProcessando amostra {i+1}/{len(samples_to_show)}: {img_path.name}")
            img_original = safe_imread(str(img_path), grayscale=False)
            mask_true = safe_imread(str(mask_path), grayscale=True)
            if img_original is None or mask_true is None:
                continue
            original_h, original_w = img_original.shape[:2]

            # Pré-processa, prevê, pós-processa
            img_resized = cv2.resize(
                img_original, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
            img_normalized = img_resized / 255.0
            img_batch = np.expand_dims(img_normalized, axis=0)
            predicted_mask_prob_256 = model.predict(img_batch)[0]

            # Precisamos dos dois mapas redimensionados
            predicted_mask_prob_final = cv2.resize(
                predicted_mask_prob_256, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
            predicted_mask_bin_256 = (
                predicted_mask_prob_256 > PREDICTION_THRESHOLD).astype(np.uint8)
            predicted_mask_bin_final = cv2.resize(
                predicted_mask_bin_256, (original_w, original_h), interpolation=cv2.INTER_NEAREST)

            # Mostra a Comparação de 4 painéis
            show_comparison(img_original, mask_true, predicted_mask_prob_final,
                            predicted_mask_bin_final, title_prefix=f"Val {i+1}: ")

    print("\nVisualização concluída.")


# --- Bloco 7: Execução Principal ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualiza predições do modelo U-Net.")
    parser.add_argument(
        "--id", type=int, help="ID da imagem específica no banco de dados para visualizar.")
    args = parser.parse_args()
    visualizar(target_id=args.id)
