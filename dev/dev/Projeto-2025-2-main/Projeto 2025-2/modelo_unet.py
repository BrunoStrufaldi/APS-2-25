# modelo_unet.py
# Define a arquitetura da Rede Neural U-Net usando TensorFlow/Keras

# Importa as camadas necessárias do Keras
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Conv2DTranspose, concatenate, BatchNormalization, Activation
from tensorflow.keras.models import Model


def conv_block(input_tensor, num_filters):
    """Cria um bloco convolucional padrão: Conv -> BN -> ReLU -> Conv -> BN -> ReLU"""
    x = Conv2D(num_filters, (3, 3), padding='same')(input_tensor)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    x = Conv2D(num_filters, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    return x


def build_unet(input_shape=(256, 256, 3), num_classes=1):
    """
    Constrói a arquitetura U-Net.

    Args:
        input_shape (tuple): Dimensão da imagem de entrada (altura, largura, canais). 
                             Deve ser divisível por 16 (devido aos MaxPoolings).
        num_classes (int): Número de classes a segmentar. Para desmatamento vs não-desmatamento, usamos 1 (com ativação sigmoid).

    Returns:
        model (keras.Model): O modelo Keras da U-Net.
    """

    inputs = Input(input_shape)

    # --- Caminho Contrativo (Encoder) ---
    # Bloco 1
    c1 = conv_block(inputs, 64)
    p1 = MaxPooling2D((2, 2))(c1)

    # Bloco 2
    c2 = conv_block(p1, 128)
    p2 = MaxPooling2D((2, 2))(c2)

    # Bloco 3
    c3 = conv_block(p2, 256)
    p3 = MaxPooling2D((2, 2))(c3)

    # Bloco 4
    c4 = conv_block(p3, 512)
    p4 = MaxPooling2D((2, 2))(c4)

    # Bloco Central (Gargalo)
    c5 = conv_block(p4, 1024)

    # --- Caminho Expansivo (Decoder) ---
    # Bloco 6
    u6 = Conv2DTranspose(512, (2, 2), strides=(2, 2), padding='same')(c5)
    u6 = concatenate([u6, c4])  # Skip Connection
    c6 = conv_block(u6, 512)

    # Bloco 7
    u7 = Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same')(c6)
    u7 = concatenate([u7, c3])  # Skip Connection
    c7 = conv_block(u7, 256)

    # Bloco 8
    u8 = Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c7)
    u8 = concatenate([u8, c2])  # Skip Connection
    c8 = conv_block(u8, 128)

    # Bloco 9
    u9 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c8)
    u9 = concatenate([u9, c1])  # Skip Connection
    c9 = conv_block(u9, 64)

    # --- Camada de Saída ---
    # Usamos 1 filtro com ativação sigmoid para segmentação binária (desmatamento vs fundo)
    outputs = Conv2D(num_classes, (1, 1), activation='sigmoid')(c9)

    # Cria o Modelo
    model = Model(inputs=[inputs], outputs=[outputs], name="U-Net")

    return model


# --- Exemplo de como usar (apenas para teste) ---
if __name__ == "__main__":
    # Define o tamanho das imagens que o modelo vai esperar
    # NOTA: O tamanho real será definido no script de treinamento
    INPUT_H = 256
    INPUT_W = 256
    INPUT_C = 3  # 3 canais de cor (RGB)

    # Constrói o modelo
    modelo = build_unet(input_shape=(INPUT_H, INPUT_W, INPUT_C), num_classes=1)

    # Mostra um resumo das camadas e parâmetros do modelo
    modelo.summary()

    print("\nModelo U-Net definido com sucesso em 'modelo_unet.py'.")
    print("O próximo passo é criar o script 'treinar_ia.py' para usar este modelo.")
