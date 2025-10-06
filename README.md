# AI-Powered Image Processing API

Uma API avançada de processamento de imagens com Inteligência Artificial, demonstrando expertise em Computer Vision, Machine Learning e desenvolvimento de APIs modernas.

## 🚀 Características

- **Detecção de Objetos** com YOLOv5
- **Reconhecimento Facial** com face_recognition
- **OCR (Reconhecimento de Texto)** com Tesseract e EasyOCR
- **Melhoria de Imagem** com algoritmos avançados
- **Transferência de Estilo** com redes neurais
- **Geração de Imagens** com Stable Diffusion
- **Classificação de Imagens** com ResNet
- **Remoção de Fundo** automática
- **Dashboard Interativo** com Streamlit
- **API RESTful** completa

## 🏗️ Arquitetura

```
app/
├── services/
│   ├── ai_models.py           # Modelos de IA (YOLO, ResNet, etc.)
│   ├── face_recognition.py    # Reconhecimento facial
│   ├── ocr_service.py         # OCR e extração de texto
│   └── image_processor.py     # Processamento de imagens
├── core/                      # Configurações e utilitários
└── api/                       # Endpoints da API
```

## 🛠️ Tecnologias

- **FastAPI** - API RESTful moderna
- **PyTorch** - Framework de deep learning
- **TensorFlow** - Machine learning
- **OpenCV** - Processamento de imagens
- **PIL/Pillow** - Manipulação de imagens
- **face_recognition** - Reconhecimento facial
- **Tesseract** - OCR
- **EasyOCR** - OCR alternativo
- **Stable Diffusion** - Geração de imagens
- **Streamlit** - Dashboard interativo
- **Redis** - Cache e sessões

## 📦 Instalação

1. Clone o repositório:
```bash
git clone <repository-url>
cd ai-image-processing
```

2. Crie um ambiente virtual:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate     # Windows
```

3. Instale as dependências:
```bash
pip install -r requirements.txt
```

4. Instale dependências do sistema:
```bash
# Ubuntu/Debian
sudo apt-get install tesseract-ocr
sudo apt-get install libgl1-mesa-glx

# macOS
brew install tesseract

# Windows
# Baixe e instale o Tesseract OCR
```

## 🚀 Uso

### 1. Iniciar a API

```bash
# Iniciar a API
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Em outro terminal, iniciar o dashboard
streamlit run streamlit_app.py --server.port 8501
```

### 2. Acessar os Serviços

- **API**: http://localhost:8000/docs
- **Dashboard**: http://localhost:8501

## 📊 Funcionalidades

### 1. Detecção de Objetos
- **YOLOv5** para detecção em tempo real
- **80 classes** de objetos (COCO dataset)
- **Bounding boxes** com coordenadas
- **Confiança** personalizável
- **Múltiplos objetos** simultâneos

### 2. Reconhecimento Facial
- **Detecção de faces** com landmarks
- **Reconhecimento** de pessoas conhecidas
- **Análise de atributos** (idade, gênero, emoção)
- **Detecção de óculos** e sorriso
- **Comparação de faces**
- **Base de dados** de faces conhecidas

### 3. OCR (Reconhecimento de Texto)
- **Múltiplos idiomas** (EN, PT, ES, FR, DE, etc.)
- **Tesseract** e **EasyOCR** engines
- **Extração de dados estruturados** (emails, telefones, URLs)
- **Detecção de regiões** de texto
- **Confiança** por palavra
- **Bounding boxes** para texto

### 4. Melhoria de Imagem
- **Denoising** automático
- **Sharpening** inteligente
- **Ajuste de brilho** e contraste
- **CLAHE** para equalização
- **Filtros** personalizados
- **Melhoria automática**

### 5. Transferência de Estilo
- **Neural Style Transfer** com VGG
- **Múltiplos estilos** artísticos
- **Preservação de conteúdo**
- **Aplicação de estilo** personalizado
- **Processamento** em tempo real

### 6. Geração de Imagens
- **Stable Diffusion** para geração
- **Prompts de texto** em português/inglês
- **Múltiplos estilos** (realista, artístico, cartoon)
- **Diferentes tamanhos** (512x512, 768x768, 1024x1024)
- **Alta qualidade** de saída

### 7. Classificação de Imagens
- **ResNet50** pré-treinado
- **1000 classes** (ImageNet)
- **Top-K** predições
- **Confiança** por classe
- **Processamento** otimizado

### 8. Remoção de Fundo
- **Segmentação** automática
- **Remoção** de fundo
- **Transparência** PNG
- **Preservação** de detalhes
- **Processamento** rápido

## 🎯 Casos de Uso

### E-commerce
- Detecção de produtos em imagens
- Classificação automática de categorias
- Remoção de fundo para catálogos
- OCR para extrair informações de produtos

### Segurança
- Reconhecimento facial para acesso
- Detecção de objetos suspeitos
- Análise de comportamento
- Monitoramento em tempo real

### Marketing
- Geração de imagens para campanhas
- Análise de sentimentos em fotos
- Criação de conteúdo visual
- Personalização de imagens

### Documentos
- OCR para digitalização
- Extração de dados estruturados
- Classificação de documentos
- Processamento em lote

## 📈 Exemplos de Uso

### 1. Detecção de Objetos

```python
import requests

# Upload imagem e detectar objetos
with open("image.jpg", "rb") as f:
    files = {"file": f}
    data = {"confidence_threshold": 0.5}
    
    response = requests.post("http://localhost:8000/detect/objects", files=files, data=data)
    result = response.json()
    
    print(f"Found {result['count']} objects:")
    for detection in result["detections"]:
        print(f"- {detection['class']} (confidence: {detection['confidence']:.2f})")
```

### 2. Reconhecimento Facial

```python
# Reconhecer faces em imagem
with open("photo.jpg", "rb") as f:
    files = {"file": f}
    
    response = requests.post("http://localhost:8000/recognize/faces", files=files)
    result = response.json()
    
    for face in result["faces"]:
        print(f"Face: {face['name']} (confidence: {face['confidence']:.2f})")
        print(f"Attributes: {face['attributes']}")
```

### 3. Extração de Texto (OCR)

```python
# Extrair texto de imagem
with open("document.jpg", "rb") as f:
    files = {"file": f}
    data = {"language": "pt"}
    
    response = requests.post("http://localhost:8000/extract/text", files=files, data=data)
    result = response.json()
    
    print(f"Extracted text: {result['text']}")
    print(f"Confidence: {result['confidence']:.2f}")
    
    # Dados estruturados
    structured = result["structured_data"]
    print(f"Emails: {structured['emails']}")
    print(f"Phones: {structured['phones']}")
```

### 4. Geração de Imagens

```python
# Gerar imagem a partir de texto
data = {
    "prompt": "A beautiful sunset over mountains with a lake in the foreground",
    "style": "realistic",
    "size": "512x512"
}

response = requests.post("http://localhost:8000/generate/image", data=data)

# Salvar imagem gerada
with open("generated_image.png", "wb") as f:
    f.write(response.content)
```

### 5. Melhoria de Imagem

```python
# Melhorar qualidade da imagem
with open("blurry_image.jpg", "rb") as f:
    files = {"file": f}
    data = {"enhancement_type": "auto"}
    
    response = requests.post("http://localhost:8000/enhance/image", files=files, data=data)
    
    # Salvar imagem melhorada
    with open("enhanced_image.jpg", "wb") as f:
        f.write(response.content)
```

## 🔧 Configuração Avançada

### Variáveis de Ambiente

```env
# Database
DATABASE_URL=postgresql://user:password@localhost/image_processing

# Redis
REDIS_URL=redis://localhost:6379

# Security
SECRET_KEY=your-secret-key-here

# File Upload
MAX_FILE_SIZE=10485760  # 10MB
UPLOAD_DIR=uploads

# AI Models
MODEL_CACHE_DIR=models
ENABLE_GPU=true
```

### Configuração de Modelos

```python
# Configurar modelos de IA
ai_models = AIModels()

# Carregar modelos específicos
await ai_models.load_object_detection_model("yolov5s")
await ai_models.load_classification_model("resnet50")
await ai_models.load_face_recognition_model("facenet")
```

### Configuração de OCR

```python
# Configurar OCR
ocr_service = OCRService()

# Configurar idiomas suportados
supported_languages = ["en", "pt", "es", "fr", "de"]

# Configurar engines
ocr_engines = ["tesseract", "easyocr"]
```

## 🧪 Testes

```bash
# Executar testes
pytest tests/

# Com cobertura
pytest --cov=app tests/

# Testes específicos
pytest tests/test_ai_models.py
pytest tests/test_face_recognition.py
pytest tests/test_ocr_service.py
```

## 📊 Performance e Otimização

### Otimizações de Modelo
- **Quantização** de modelos para inferência mais rápida
- **Batch processing** para múltiplas imagens
- **Cache** de modelos em memória
- **GPU acceleration** quando disponível

### Otimizações de API
- **Async/await** para operações não-bloqueantes
- **Connection pooling** para banco de dados
- **Redis cache** para resultados frequentes
- **Compressão** de imagens

### Métricas de Performance
- **Latência** de inferência por modelo
- **Throughput** de requisições por segundo
- **Uso de memória** e GPU
- **Tempo de resposta** da API

## 🚀 Deploy

### Docker

```bash
# Build da imagem
docker build -t ai-image-processing .

# Executar container
docker run -p 8000:8000 -p 8501:8501 ai-image-processing
```

### Docker Compose

```yaml
version: '3.8'
services:
  api:
    build: .
    ports:
      - "8000:8000"
      - "8501:8501"
    environment:
      - REDIS_URL=redis://redis:6379
      - DATABASE_URL=postgresql://user:password@postgres:5432/image_processing
    volumes:
      - ./models:/app/models
      - ./uploads:/app/uploads
    depends_on:
      - redis
      - postgres
  
  redis:
    image: redis:alpine
    ports:
      - "6379:6379"
  
  postgres:
    image: postgres:13
    environment:
      POSTGRES_DB: image_processing
      POSTGRES_USER: user
      POSTGRES_PASSWORD: password
    ports:
      - "5432:5432"
```

### Kubernetes

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ai-image-processing
spec:
  replicas: 3
  selector:
    matchLabels:
      app: ai-image-processing
  template:
    metadata:
      labels:
        app: ai-image-processing
    spec:
      containers:
      - name: api
        image: ai-image-processing:latest
        ports:
        - containerPort: 8000
        - containerPort: 8501
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
          limits:
            memory: "4Gi"
            cpu: "2000m"
        env:
        - name: REDIS_URL
          value: "redis://redis-service:6379"
```

## 📚 Documentação

- **API Docs**: http://localhost:8000/docs
- **Streamlit Docs**: https://docs.streamlit.io
- **PyTorch Docs**: https://pytorch.org/docs
- **OpenCV Docs**: https://docs.opencv.org

## 🤝 Contribuição

1. Fork o projeto
2. Crie uma branch para sua feature
3. Commit suas mudanças
4. Push para a branch
5. Abra um Pull Request

## 📄 Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para detalhes.

## 👨‍💻 Autor

[Seu Nome] - [seu.email@exemplo.com]

## 🙏 Agradecimentos

- PyTorch por um framework incrível de deep learning
- OpenCV por processamento de imagens robusto
- FastAPI por uma API moderna e rápida
- Streamlit por dashboards interativos
- A comunidade open source por todos os modelos pré-treinados

