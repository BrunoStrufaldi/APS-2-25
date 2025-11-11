# treinar_ia.py
# Carrega o dataset (imagens originais + máscaras)
# Treina o modelo U-Net e salva o modelo treinado.

import os
import sys
from pathlib import Path
import numpy as np
import cv2  # Usaremos OpenCV para carregar e pré-processar imagens
import tensorflow as tf
from utils import safe_imread
from tensorflow.keras.optimizers import Adam
# Para dividir treino/validação
from sklearn.model_selection import train_test_split

# --- IMPORTAÇÃO ADICIONADA ---
import matplotlib.pyplot as plt
# --- FIM DA ADIÇÃO ---


# --- Importa a arquitetura do nosso outro arquivo ---
try:
    from modelo_unet import build_unet
except ImportError:
    print("[ERRO FATAL] Não foi possível encontrar 'modelo_unet.py'.")
    print("Verifique se este script está na mesma pasta que ele.")
    sys.exit(1)


# --- CAMINHO ATUALIZADO ---
# Pasta de imagens dentro do projeto
MASTER_IMAGE_PATH = Path("images")

DATASET_ORIG_DIR = MASTER_IMAGE_PATH
DATASET_GABARITO_DIR = MASTER_IMAGE_PATH
# --- FIM DA ATUALIZAÇÃO ---


# Dimensões que a rede U-Net vai esperar
IMG_HEIGHT = 256
IMG_WIDTH = 256
IMG_CHANNELS = 3  # Imagens coloridas (RGB/BGR)

# Parâmetros de Treinamento
BATCH_SIZE = 8
EPOCHS = 50
VAL_SPLIT = 0.15
LEARNING_RATE = 1e-4

# Nome do arquivo para salvar o modelo treinado
MODEL_OUTPUT_FILENAME = "modelo_unet_desmatamento.h5"

# --- FUNÇÃO DE CARREGAMENTO DE DADOS (corrigida anteriormente) ---


def find_original_image(orig_dir: Path, mask_stem: str):
    """Procura uma imagem original (jpg, png, tif) que corresponda ao stem da máscara."""
    for ext in ['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp']:
        orig_path = orig_dir / (mask_stem + ext)
        if orig_path.exists():
            return orig_path
    return None


def load_dataset(orig_dir, mask_dir, img_height, img_width):
    """
    Carrega imagens originais e máscaras, redimensiona e normaliza.
    A lógica agora procura máscaras e, em seguida, encontra as originais.
    """

    # 1. Encontra todas as máscaras de gabarito
    mask_paths = sorted([p for p in mask_dir.glob(
        "*_mask.*") if p.suffix.lower() in ['.png', '.jpg', '.jpeg']])

    if not mask_paths:
        print(f"[ERRO] Nenhuma máscara de gabarito (*_mask.png) encontrada em:")
        print(f"  Gabaritos (Máscaras): {mask_dir.resolve()}")
        print(
            "Use o 'calibrador' com a tecla 's' para gerar os arquivos de máscara primeiro.")
        sys.exit(1)  # <-- ESTA É A LÓGICA CORRETA

    print(f"Encontradas {len(mask_paths)} máscaras de gabarito.")
    print(
        f"Procurando imagens originais correspondentes em: {orig_dir.resolve()}")

    X_data = []  # Lista para imagens originais (np.array)
    Y_data = []  # Lista para máscaras (np.array)

    loaded_pairs = 0
    for mask_p in mask_paths:
        # Tira o sufixo "_mask" do nome
        original_stem = mask_p.stem.replace("_mask", "")

        # 2. Procura a imagem original correspondente na MESMA pasta
        img_p = find_original_image(orig_dir, original_stem)

        if not img_p:
            print(
                f"[AVISO] Máscara '{mask_p.name}' não possui imagem original ('{original_stem}.*') correspondente. Pulando.")
            continue

        # 3. Carrega os pares encontrados
        img = safe_imread(str(img_p), grayscale=False)
        mask = safe_imread(str(mask_p), grayscale=True)

        if img is None or mask is None:
            print(
                f"[AVISO] Falha ao carregar par: {img_p.name} / {mask_p.name}. Pulando.")
            continue

        # 4. Redimensiona para o tamanho esperado pela U-Net
        img_resized = cv2.resize(
            img, (img_width, img_height), interpolation=cv2.INTER_AREA)
        mask_resized = cv2.resize(mask, (img_width, img_height),
                                  interpolation=cv2.INTER_NEAREST)  # Nearest para máscaras!

        # Garante que a máscara redimensionada tenha a dimensão do canal (H, W, 1)
        if mask_resized.ndim == 2:
            mask_resized = np.expand_dims(mask_resized, axis=-1)

        X_data.append(img_resized)
        Y_data.append(mask_resized)
        loaded_pairs += 1

    print(f"Carregados e redimensionados {loaded_pairs} pares.")

    if not X_data:
        print(
            "[ERRO] Nenhum par válido de (imagem + máscara) foi carregado. Treinamento abortado.")
        sys.exit(1)  # <-- ESTA É A LÓGICA CORRETA

    # Converte listas para arrays NumPy
    X = np.array(X_data, dtype=np.float32)
    Y = np.array(Y_data, dtype=np.float32)

    # Normaliza pixels: Imagens para [0, 1], Máscaras para {0, 1}
    X /= 255.0
    Y /= 255.0
    Y[Y > 0.5] = 1.0  # Garante que máscara seja binária (0 ou 1)
    Y[Y <= 0.5] = 0.0

    return X, Y

# --- FUNÇÃO NOVA PARA PLOTAR GRÁFICOS ---
def plot_training_history(history):
    """Salva gráficos de métrica e perda do treinamento."""
    print("\nGerando gráficos do histórico de treinamento...")
    
    # --- Gráfico 1: Métrica (Dice Coefficient) ---
    try:
        plt.figure(figsize=(12, 5))
        
        # --- Gráfico de "Acertos" (Métrica Dice) ---
        plt.subplot(1, 2, 1)
        plt.plot(history.history['dice_coef'], label='Acerto (Treino)')
        plt.plot(history.history['val_dice_coef'], label='Acerto (Validação)')
        plt.title('Métrica: Dice Coefficient por Época')
        plt.xlabel('Época')
        plt.ylabel('Dice Coefficient (Sobreposição)')
        plt.legend()
        plt.grid(True)

        # --- Gráfico de "Erros" (Perda) ---
        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Erro (Treino)')
        plt.plot(history.history['val_loss'], label='Erro (Validação)')
        plt.title('Função de Perda por Época')
        plt.xlabel('Época')
        plt.ylabel('Perda (Loss)')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        
        # Salva o gráfico como um arquivo PNG
        output_filename = "grafico_treinamento.png"
        plt.savefig(output_filename)
        print(f"Gráfico de treinamento salvo em: {output_filename}")
        
    except KeyError:
        print("[ERRO DE GRÁFICO] Não foi possível encontrar as métricas 'dice_coef' ou 'loss' no histórico.")
    except Exception as e:
        print(f"[ERRO] Falha ao gerar gráfico: {e}")
# --- FIM DA FUNÇÃO NOVA ---


# --- Função Principal de Treinamento ---
def train():
    """
    Orquestra o carregamento, construção do modelo, treinamento e salvamento.
    """
    print("Iniciando Pipeline de Treinamento da IA...")

    # 1. Carregar e Preparar o Dataset
    print("\n--- Carregando Dataset ---")
    X, Y = load_dataset(
        DATASET_ORIG_DIR, DATASET_GABARITO_DIR, IMG_HEIGHT, IMG_WIDTH)

    # 2. Dividir em Treino e Validação
    print("\n--- Dividindo Dataset (Treino/Validação) ---")

    # Garante que tenhamos dados suficientes para dividir
    if len(X) <= 1:
        print(
            "[AVISO] Dados de treino insuficientes (<=1). Usando como treino e validação.")
        if len(X) == 0:
            print("[ERRO] Nenhum dado carregado. Abortando.")
            return
        X_train, X_val, Y_train, Y_val = X, X, Y, Y
    else:
        X_train, X_val, Y_train, Y_val = train_test_split(
            X, Y, test_size=VAL_SPLIT, random_state=42)

    print(f"  Treino: {len(X_train)} amostras")
    print(f"  Validação: {len(X_val)} amostras")

    # 3. Construir o Modelo U-Net
    print("\n--- Construindo Modelo U-Net ---")
    input_shape = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)
    model = build_unet(input_shape=input_shape, num_classes=1)

    # 4. Compilar o Modelo
    print("\n--- Compilando Modelo ---")
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss=dice_coef_loss,
                  metrics=['accuracy', dice_coef])

    model.summary()  # Mostra as camadas do modelo

    # 5. Treinar o Modelo
    print("\n--- Iniciando Treinamento ---")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_OUTPUT_FILENAME, save_best_only=True, monitor='val_dice_coef', mode='max'),
        tf.keras.callbacks.EarlyStopping(
            patience=10, monitor='val_dice_coef', mode='max', restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_dice_coef', factor=0.1, patience=5, mode='max')
    ]

    try:
        # --- MODIFICAÇÃO AQUI: Captura o 'history' ---
        history = model.fit(
            X_train, Y_train,
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
            validation_data=(X_val, Y_val),
            callbacks=callbacks
        )
        # --- FIM DA MODIFICAÇÃO ---

    except OSError as e:
        if "Errno 22" in str(e):
            print("\n" + "*"*60)
            print("[ERRO FATAL DE PERMISSÃO] OSError: Errno 22 - Invalid argument")
            print(
                "O Keras/TensorFlow foi BLOQUEADO ao tentar salvar 'modelo_unet_desmatamento.h5'.")
            print("\nCAUSA PROVÁVEL: O caminho do projeto contém acentos (ex: 'Área de Trabalho') ou está sendo verificado por um Antivírus.")
            print(
                "\nSOLUÇÃO: Mova a pasta do projeto para um caminho 'limpo' (ex: C:\\dev\\) e tente novamente.")
            print("*"*60 + "\n")
            sys.exit(1)
        else:
            raise e  # Lança outros erros

    print("\n--- Treinamento Concluído ---")

    # --- CHAMA A NOVA FUNÇÃO DE PLOTAGEM ---
    plot_training_history(history)
    # --- FIM DA CHAMADA ---

    # 6. (Opcional) Avaliar o modelo final no set de validação
    loss, accuracy, dice = model.evaluate(X_val, Y_val, verbose=0)
    print("\n--- Avaliação Final no Set de Validação ---")
    print(f"  Loss: {loss:.4f}")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Dice Coefficient: {dice:.4f}")

    # 7. Salvar o Modelo Treinado (já foi salvo pelo ModelCheckpoint)
    print(f"\nModelo treinado salvo em: {MODEL_OUTPUT_FILENAME}")
    print("Use este arquivo para fazer previsões (inferência) em novas imagens.")

# --- Métricas Customizadas (Exemplo: Dice Coefficient) ---


def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)


def dice_coef_loss(y_true, y_pred):
    return 1 - dice_coef(y_true, y_pred)


# --- Executa o Treinamento ---
if __name__ == "__main__":
    # Verifica se as pastas do dataset existem
    if not DATASET_ORIG_DIR.exists() or not DATASET_GABARITO_DIR.exists():
        print(f"[ERRO] Pastas do dataset não encontradas:")
        print(f"  Esperado (Originais): {DATASET_ORIG_DIR.resolve()}")
        print(f"  Esperado (Gabaritos): {DATASET_GABARITO_DIR.resolve()}")
        print("Verifique se o script está na pasta correta e se as pastas existem.")
    else:
        train()