# Sistema de Recomendação por Imagens
Este projeto foi desenvolvido como parte do desafio final do track [BairesDev - Machine Learning Training](https://web.dio.me/track/bairesdev-machine-learning-training), oferecido pela [DIO (Digital Innovation One)](https://web.dio.me/).

O objetivo é construir um sistema capaz de recomendar produtos visualmente similares com base em uma imagem de entrada, utilizando técnicas de Deep Learning para análise de similaridade.

## Conceito do Projeto
O sistema funciona sem a necessidade de treinar uma rede neural do zero. Em vez disso, ele utiliza o conceito de **Transfer Learning (Aprendizagem por Transferência)**.

1. **Extração de Características (Feature Extraction)**: Uma rede neural convolucional poderosa, a ```ResNet50``` (pré-treinada no vasto dataset ImageNet), é usada para processar cada imagem do nosso banco de dados. A rede converte cada imagem em um vetor numérico (um "DNA" visual) que representa suas características visuais, como formas, cores e texturas.

2. **Cálculo de Similaridade**: Quando uma nova imagem é fornecida como busca, seu vetor de características também é extraído. Em seguida, a Similaridade de Cossenos (Cosine Similarity) é calculada entre o vetor da imagem de busca e todos os vetores do banco de dados.

3. **Recomendação**: As imagens do banco de dados com a maior pontuação de similaridade são retornadas como as mais recomendadas.

## Estrutura do Projeto
O projeto é composto pelos seguintes arquivos e diretórios:

```
/recomendacao-imagens/
├── dataset/            # Pasta para armazenar as imagens categorizadas.
│   ├── classe1/
│   │   ├── imagem1.jpg
│   │   └── ...
│   ├── classe2/
│   └── ...
├── extrator_de_features.py # Script para processar o dataset e salvar os vetores.
├── recomendador.py         # Script principal para realizar as recomendações.
├── requirements.txt        # Lista de dependências Python do projeto.
├── features.pkl            # Arquivo gerado com os vetores de características, não versionado pelo gitignore.
└── image_paths.pkl         # Arquivo gerado com os caminhos das imagens, não versionado pelo gitignore.
```
## Como Executar o Projeto
Siga os passos abaixo para configurar e executar o sistema de recomendação.

### Pré-requisitos
- Python 3.13

**Passo 1: Clonar o Repositório**

```Bash
git clone git@github.com:JuanBailke/Recomendacao-Imagens.git
cd recomendacao-imagens
```
**Passo 2: Criar e Ativar um Ambiente Virtual**

É altamente recomendado usar um ambiente virtual para isolar as dependências do projeto.

```Bash
# Criar o ambiente virtual
python -m venv venv

# Ativar no Windows
.\venv\Scripts\activate

# Ativar no macOS/Linux
source venv/bin/activate
```

**Passo 3: Instalar as Dependências**

Com o ambiente virtual ativado, instale todas as bibliotecas necessárias usando o arquivo ```requirements.txt```.

```Bash
pip install -r requirements.txt
```
**Passo 4: Preparação do Dataset**

1. Crie ou utilize a pasta chamada ```dataset``` no diretório raiz do projeto.

2. Dentro de ```dataset```, crie subpastas para cada uma das suas categorias (ex: ```botas```, ```chapeus```, ```camisetas```).

3. Popule cada subpasta com as respectivas imagens (.jpg, .png, etc.).

**Passo 5: Extrair as Características das Imagens**

Execute o script ```extrator_de_features.py``` para processar todas as imagens do seu dataset. Este processo pode levar alguns minutos, dependendo do tamanho do seu dataset e do seu hardware.

```Bash
python extrator_de_features.py
```

Ao final, este script criará dois arquivos na pasta raiz: ```features.pkl``` e ```image_paths.pkl```.

**Passo 6: Executar o Sistema de Recomendação**

1. Abra o arquivo ```recomendador.py``` em um editor de texto.

2. Localize a linha 52 e altere a variável ```caminho_imagem_busca``` para o caminho da imagem que você deseja usar para a busca (ou utilize o exemplo já salvo).

```Python
caminho_imagem_busca = 'imagem_para busca.jpg'
```

3. Salve o arquivo e execute o script no terminal:

```Bash
python recomendador.py
```

Uma janela do Matplotlib será aberta, exibindo a sua imagem de busca à esquerda e as 5 imagens mais similares do seu dataset à direita.

## Tecnologias Utilizadas
- **Python**
- **TensorFlow / Keras**: Para carregar o modelo pré-treinado ResNet50 e realizar a extração de características.
- **Scikit-learn**: Para calcular a similaridade de cossenos.
- **NumPy**: Para manipulação eficiente de vetores.
- **Pillow / Matplotlib**: Para manipulação e exibição de imagens.
- **Pickle**: Para serialização e salvamento dos dados processados.