import tensorflow
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
import numpy as np
import os
from tqdm import tqdm # Biblioteca para criar barras de progresso (opcional, mas útil)
import pickle

# --- 1. Carregar o Modelo Pré-Treinado ---
# Carregamos o modelo ResNet50 treinado no dataset ImageNet.
# 'include_top=False' significa que não é incluída a última camada do modelo,
# sendo a camada de classificação para as 1000 classes do ImageNet.
# Utilizamos apenas a camada anterior a essa, que é o vetor de características (features).
try:
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False # Congelamos o modelo, pois não vamos treiná-lo
    model = tensorflow.keras.Sequential([
        base_model,
        tensorflow.keras.layers.GlobalMaxPooling2D() # Adiciona uma camada para achatar o resultado
    ])
    print("Modelo ResNet50 carregado com sucesso!")
except Exception as e:
    print(f"Erro ao carregar o modelo: {e}")
    exit()

# --- 2. Função para Extrair Features de uma Imagem ---
def extrair_features(img_path, model):
    """
    Carrega uma imagem, a pré-processa e extrai suas características (features)
    usando o modelo carregado.
    """
    try:
        # Carrega a imagem, garantindo que ela tenha o tamanho 224x224 pixels
        img = image.load_img(img_path, target_size=(224, 224))
        # Converte a imagem para um array numpy
        img_array = image.img_to_array(img)
        # Expande as dimensões do array para o formato que o modelo espera (1, 224, 224, 3)
        expanded_img_array = np.expand_dims(img_array, axis=0)
        # Pré-processa a imagem (normaliza os pixels) da mesma forma que o ResNet50 foi treinado
        preprocessed_img = preprocess_input(expanded_img_array)
        # Usa o modelo para "prever" e obter o vetor de características
        result = model.predict(preprocessed_img).flatten()
        # Normaliza o vetor de resultado para melhorar o cálculo de similaridade depois
        normalized_result = result / np.linalg.norm(result)
        return normalized_result
    except Exception as e:
        print(f"Erro ao processar a imagem {img_path}: {e}")
        return None

# --- 3. Apontar para a Pasta do Dataset e Percorrer as Imagens ---
dataset_path = 'dataset'
image_extensions = ['.jpg', '.jpeg', '.png']

# Aqui criamos as nossas duas listas!
image_paths = [] # Para guardar os caminhos de cada imagem processada
feature_list = []  # Para guardar os vetores de características de cada imagem

# Percorremos todas as subpastas e arquivos dentro do nosso dataset
for root, _, files in os.walk(dataset_path):
    for file in files:
        # Verificamos se o arquivo tem uma extensão de imagem válida
        if any(file.endswith(ext) for ext in image_extensions):
            full_path = os.path.join(root, file)
            image_paths.append(full_path)

print(f"Encontradas {len(image_paths)} imagens no dataset.")

# --- 4. Extrair Features e Salvar os Resultados ---
# Agora, iteramos por cada caminho de imagem encontrado e extraindo as suas features
for path in tqdm(image_paths, desc="Extraindo Features"):
    features = extrair_features(path, model)
    if features is not None:
        feature_list.append(features)

# Salvamos as duas listas em arquivos para usar no script de recomendação
# Usamos 'pickle' para salvar os objetos Python diretamente em disco
try:
    with open('features.pkl', 'wb') as f:
        pickle.dump(feature_list, f)
    print("Lista de features salva em 'features.pkl'")

    with open('image_paths.pkl', 'wb') as f:
        pickle.dump(image_paths, f)
    print("Lista de caminhos de imagem salva em 'image_paths.pkl'")
except Exception as e:
    print(f"Erro ao salvar os arquivos: {e}")