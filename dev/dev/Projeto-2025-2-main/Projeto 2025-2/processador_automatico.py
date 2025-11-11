# processador_automatico.py
# (Versão com INFERÊNCIA usando o modelo U-Net treinado)

from utils import safe_imread, ensure_dir, compute_metrics, overlay_mask
import numpy as np
from pathlib import Path
import sys
import json
import cv2  # Importa OpenCV
import tensorflow as tf  # Importa TensorFlow/Keras

# --- 1. DEFINIÇÕES E CONFIGURAÇÕES ---

# Nome do arquivo do modelo treinado (gerado pelo treinar_ia.py)
MODEL_FILENAME = "modelo_unet_desmatamento.h5"

# Dimensões que o modelo U-Net espera
IMG_HEIGHT = 256
IMG_WIDTH = 256
IMG_CHANNELS = 3

# Limiar para converter a saída da IA (probabilidade) em máscara binária
PREDICTION_THRESHOLD = 0.5

# --- CAMINHO ATUALIZADO ---
# Pasta de imagens dentro do projeto
OUTPUT_DIR = Path("images")
IMAGE_DIR = Path("images")  # De onde ele vai ler as imagens
# --- FIM DA ATUALIZAÇÃO ---

# Confiança padrão (podemos ajustar isso depois)
CONFIANCA_IA = 0.80  # Exemplo


# --- 2. FUNÇÕES AUXILIARES ---
# (O 'utils.py' já tem todas, menos 'dice_coef')
def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)


def dice_coef_loss(y_true, y_pred):
    return 1 - dice_coef(y_true, y_pred)


# --- 3. IMPORTANDO FERRAMENTAS DO BANCO DE DADOS ---
try:
    from database_manager import get_images_by_ids, update_image_analysis_result
except ImportError as e:
    print(f"[ERRO FATAL] Não foi possível importar 'database_manager.py': {e}")
    sys.exit(1)


# --- 4. CARREGANDO O MODELO TREINADO ---
def carregar_modelo_ia():
    """Carrega o modelo U-Net treinado do arquivo .h5."""
    model_path = Path(MODEL_FILENAME)
    if not model_path.exists():
        print(
            f"[ERRO FATAL] Arquivo do modelo treinado não encontrado: {MODEL_FILENAME}")
        print("Execute o script 'treinar_ia.py' primeiro.")
        sys.exit(1)

    print(f"Carregando modelo IA de: {MODEL_FILENAME}...")
    try:
        # Precisamos registrar a métrica customizada para que o Keras a reconheça
        model = tf.keras.models.load_model(
            model_path,
            custom_objects={'dice_coef': dice_coef,
                            'dice_coef_loss': dice_coef_loss}  # Registra a função
        )
        print("Modelo IA carregado com sucesso.")
        return model
    except Exception as e:
        print(
            f"[ERRO FATAL] Falha ao carregar o modelo '{MODEL_FILENAME}': {e}")
        print("Verifique se o arquivo está correto e se as dependências (TensorFlow) estão instaladas.")
        sys.exit(1)

# --- 5. O PIPELINE DE INFERÊNCIA ---


def rodar_pipeline_inferencia():
    print("="*30)
    print("INICIANDO PROCESSADOR DE IMAGENS (INFERÊNCIA IA)")
    print("="*30)

    # --- Carrega o modelo IA UMA VEZ ---
    model = carregar_modelo_ia()

    # --- Cria a pasta de saída ---
    ensure_dir(OUTPUT_DIR)

    # --- Lógica de Input de ID (sem alteração) ---
    id_input = input(
        "Digite os IDs das imagens para processar com a IA (separados por vírgula): ")
    ids_para_processar = []
    try:
        id_strings = id_input.split(',')
        for id_str in id_strings:
            ids_para_processar.append(int(id_str.strip()))
    except ValueError:
        print(f"\n[ERRO] Formato inválido. Saindo.")
        sys.exit()

    if not ids_para_processar:
        print("Nenhum ID fornecido. Encerrando.")
        return

    print(
        f"\nBuscando {len(ids_para_processar)} imagem(ns) no banco de dados...")

    try:
        lista_de_trabalhos = get_images_by_ids(ids_para_processar)
    except Exception as e:
        print(f"[ERRO NO BANCO] Não foi possível buscar trabalhos: {e}")
        return

    if not lista_de_trabalhos:
        print("\nNenhuma imagem encontrada com os IDs fornecidos. Encerrando.")
        return

    print(
        f"Sucesso! Encontrados {len(lista_de_trabalhos)} trabalhos para processar.")

    for trabalho in lista_de_trabalhos:
        image_id = trabalho['id']
        image_path_str = trabalho['file_path']
        image_path = Path(image_path_str)

        print(f"\n--- Processando Imagem ID: {image_id} (com IA) ---")

        # --- CORREÇÃO DE CAMINHO ---
        img_name = image_path.name
        img_path_local = IMAGE_DIR / img_name
        print(f"Caminho do arquivo: {img_path_local.resolve()}")
        # --- FIM DA CORREÇÃO ---

        # 1. Carregar a Imagem Original
        img_original = safe_imread(str(img_path_local), grayscale=False)
        if img_original is None:
            print(f"[ERRO] Falha ao carregar imagem em: {img_path_local}")
            continue

        original_h, original_w = img_original.shape[:2]

        # 2. Pré-processar para a IA
        img_resized = cv2.resize(
            img_original, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
        img_normalized = img_resized / 255.0
        # Adiciona a dimensão do Batch (o modelo espera lotes de imagens)
        img_batch = np.expand_dims(img_normalized, axis=0)

        # 3. Fazer a Previsão (Inferência)
        try:
            print("Executando inferência da IA...")
            # Pega a primeira (e única) máscara do lote
            predicted_mask_prob = model.predict(img_batch)[0]

            # 4. Pós-processar a Máscara
            predicted_mask_bin = (predicted_mask_prob >
                                  PREDICTION_THRESHOLD).astype(np.uint8)
            predicted_mask_original_size = cv2.resize(
                predicted_mask_bin, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
            predicted_mask_u8 = predicted_mask_original_size * 255

            # 5. Calcular Métricas
            metrics = compute_metrics(predicted_mask_u8)
            percentual = metrics.get('percentual', 0.0)
            area_em_pixels = metrics.get('pixels_desmatado', 0)
            print(
                f"Análise IA concluída. Resultado: {percentual:.4f}% de cobertura.")

            # 6. Salvar Overlay
            overlay_ia = overlay_mask(
                img_original, predicted_mask_u8, color=(0, 0, 255), alpha=0.5)
            out_overlay_path = OUTPUT_DIR / \
                f"{img_path_local.stem}_overlay_IA.png"
            cv2.imwrite(str(out_overlay_path), overlay_ia)
            print(f"Overlay da IA salvo em: {out_overlay_path.resolve()}")

            # 7. Salvar Resultados no Banco
            update_image_analysis_result(
                image_id=image_id,
                percentage=percentual,
                area=area_em_pixels,
                confidence=CONFIANCA_IA
            )
            print(
                f"Resultados da Imagem ID {image_id} (IA) salvos no banco de dados.")

        except Exception as e:
            print(
                f"[ERRO NA INFERÊNCIA] Falha ao processar a Imagem ID {image_id} com a IA: {e}")

    print("\n" + "="*30)
    print("PIPELINE DE INFERÊNCIA CONCLUÍDO.")
    print("="*30)


# --- 6. EXECUTAR O SCRIPT ---
if __name__ == "__main__":
    rodar_pipeline_inferencia()
