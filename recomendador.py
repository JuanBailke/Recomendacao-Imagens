import tensorflow
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import os

# --- 1. Carregar os Dados Salvos e o Modelo ---
# Carrega a lista de vetores de características e os caminhos das imagens
try:
    with open('features.pkl', 'rb') as f:
        feature_list = pickle.load(f)
    with open('image_paths.pkl', 'rb') as f:
        image_paths = pickle.load(f)
    print("Arquivos de features e caminhos carregados.")
except FileNotFoundError:
    print("Erro: Arquivos 'features.pkl' ou 'image_paths.pkl' não encontrados.")
    print("Por favor, execute o script 'extrator_de_features.py' primeiro.")
    exit()

# Carrega o mesmo modelo ResNet50 usado para a extração
try:
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    model = tensorflow.keras.Sequential([
        base_model,
        tensorflow.keras.layers.GlobalMaxPooling2D()
    ])
    print("Modelo ResNet50 carregado.")
except Exception as e:
    print(f"Erro ao carregar o modelo: {e}")
    exit()

# --- 2. Função para Extrair Features (a mesma do script anterior) ---
def extrair_features(img_path, model):
    """Carrega, pré-processa e extrai features de uma única imagem."""
    try:
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        expanded_img_array = np.expand_dims(img_array, axis=0)
        preprocessed_img = preprocess_input(expanded_img_array)
        result = model.predict(preprocessed_img).flatten()
        normalized_result = result / np.linalg.norm(result)
        return normalized_result
    except Exception as e:
        print(f"Erro ao processar a imagem de busca {img_path}: {e}")
        return None

# --- 3. Definir a Imagem de Busca e Encontrar Similares ---
caminho_imagem_busca = 'imagem_para_busca.jpg'

if not os.path.exists(caminho_imagem_busca):
    print(f"Erro: A imagem de busca '{caminho_imagem_busca}' não foi encontrada.")
    exit()

# Extrai as features da imagem de busca
query_features = extrair_features(caminho_imagem_busca, model)

if query_features is not None:
    # Calcula a similaridade de cossenos entre a imagem de busca e todas as outras
    # O .reshape(1, -1) é necessário para que o formato seja compatível
    similarities = cosine_similarity(query_features.reshape(1, -1), feature_list)

    # Obtém os índices das imagens mais similares
    # Usamos argsort para pegar os índices e [::-1] para inverter a ordem (do maior para o menor)
    top_indices = np.argsort(similarities[0])[::-1]

    # --- 4. Exibir os Resultados ---
    num_resultados = 6 # Quantidade de imagens a serem exibidas (1 de busca + 5 recomendações)

    # Exibe a imagem de busca
    plt.figure(figsize=(12, 8))
    plt.subplot(2, (num_resultados + 1) // 2, 1)
    img_busca = image.load_img(caminho_imagem_busca)
    plt.imshow(img_busca)
    plt.title("Imagem de Busca")
    plt.axis('off')

    # Exibe as imagens recomendadas
    for i, idx in enumerate(top_indices[1:num_resultados]): # Começamos do 1 para pular a própria imagem
        caminho_recomendado = image_paths[idx]
        img_recomendada = image.load_img(caminho_recomendado)

        plt.subplot(2, (num_resultados + 1) // 2, i + 2)
        plt.imshow(img_recomendada)
        plt.title(f"Recomendação {i+1}")
        plt.axis('off')

    plt.tight_layout()
    plt.show()