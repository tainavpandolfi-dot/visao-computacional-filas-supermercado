# Sistema Inteligente de Monitoramento e Contagem de Filas em Ambientes de Varejo

Pipeline integrado de **Visão Computacional** desenvolvido para a disciplina **INE410121 / INE5443 — Visão Computacional** da **Universidade Federal de Santa Catarina (UFSC)** (2026), sob orientação dos Profs. Dr. Aldo von Wangenheim e Dr. Antonio Carlos Sobieranski.

A solução combina processamento digital de imagens determinístico, detecção de pedestres por redes neurais convolucionais e modelagem geométrica em perspectiva para contabilizar clientes em filas de atendimento a partir de câmeras de vigilância (CFTV).

---

## Autores (Grupo 11)

- **Tainá Veloso Pandolfi** — Etapa 1: Gerenciamento de Dados e Pré-processamento nos Domínios do Valor e do Espaço
- **Victoria de Carvalho Taveira** — Etapa 2: Treinamento, Otimização e Inferência com Redes Neurais (YOLO)
- **Wagner Rodrigues Inacio Junior** — Etapa 3: Projeção Geométrica, Mapeamento de ROIs e Auditoria de Filas

---

## Arquitetura do Pipeline e Estrutura do Repositório

O sistema transforma matrizes de pixels brutas de câmeras CFTV em indicadores operacionais de ocupação de fila por meio de três estágios sequenciais:

```text
VisaoComp/
├── etapa1_preprocessamento/
│   └── processar_dataset.py              # Ingestão via Roboflow API e condicionamento fotométrico/espacial
├── etapa2_deteccao_yolo/
│   ├── parte2.ipynb                      # Treinamento comparativo, validação e extração de coordenadas
│   ├── resultados_modelo_otimizado/      # Hiperparâmetros (args.yaml), métricas (results.csv) e curvas
│   ├── coordenadas_extraidas/labels/     # 195 arquivos .txt com coordenadas normalizadas da validação
│   └── teste_de_fogo/                    # 5 quadros inéditos (Out-of-Distribution) e predições brutas
├── etapa3_geometria_roi/
│   ├── parte3.ipynb                      # Desnormalização por perspectiva, polígonos de ROI e cálculo de MAE
│   ├── csvs/                             # Tabelas de coordenadas absolutas, contagem por fila e auditoria
│   ├── graficos_apresentacao/            # Gráficos comparativos de geometria e decomposição de erro
│   └── demo_teste_de_fogo/               # Saídas visuais com polígonos de ROI e classificação na fila
├── Relatório_Grupo11.docx                # Relatório técnico-acadêmico completo (ABNT)
├── requirements.txt                      # Dependências Python do projeto
├── .gitignore                            # Exclusão de datasets massivos, pesos (.pt) e compactados (.zip)
└── README.md                             # Documentação geral do repositório
```

---

## Detalhamento das Etapas

### Etapa 1 — Pré-processamento e Condicionamento de Dados (`etapa1_preprocessamento/`)
- **Base de Dados:** `cf_4cam_verano_con_pies` (workspace `amuletspace`, versão 1, Roboflow, licença MIT), contendo **960 imagens** (765 de treino e 195 de validação) capturadas por quatro câmeras de supermercado (`camera52HD`, `camera62HD`, `camera71HD` e `camera122HD`) com classe única `person`.
- **Domínio do Valor:** Conversão para o espaço perceptual **CIE L\*a\*b\*** e aplicação de **CLAHE** (`clipLimit=2.5`, `tileGridSize=(8, 8)`) exclusivamente sobre o canal de luminância (`L*`), recuperando detalhes em áreas sombreadas sem saturar reflexos no piso ou distorcer cores.
- **Domínio do Espaço:** Aplicação de **Filtro Bilateral** (`d=9`, `sigmaColor=75`, `sigmaSpace=75`) para atenuar ruído granular de sensor preservando contornos, seguida de **Fechamento Morfológico** (`cv2.MORPH_CLOSE`, elemento estruturante elíptico `3x3`) para homogeneizar silhuetas.
- **Invariância Geométrica:** Todas as operações preservam a resolução espacial original, mantendo correspondência 1:1 com as anotações `.txt`.

### Etapa 2 — Detecção de Pessoas por Aprendizado Profundo (`etapa2_deteccao_yolo/`)
- **Arquitetura:** **YOLO11n** (`imgsz=640`, `batch=16`), selecionada pelo equilíbrio entre precisão e baixa latência para inferência contínua.
- **Comparação Experimental (195 imagens de validação):**
  - *Modelo Base (20 épocas):* `mAP50 = 95,5%`, com 10.649 falsos positivos no plano de fundo.
  - *Modelo Otimizado (100 épocas + Early Stopping com `patience=20`):* **`mAP50 = 96,1%`**, **`mAP50-95 > 0,71`** e **`F1-Score = 0,93`**, reduzindo os falsos positivos em **49,8%** (de 10.649 para 5.344 instâncias).
- **Saída:** Exportação dos 195 arquivos `.txt` no formato `(class_id, x_center, y_center, width, height, confidence)` e inferência sobre o conjunto externo de validação (*Prova de Fogo*).

### Etapa 3 — Geometria Espacial, Mapeamento de ROIs e Contagem (`etapa3_geometria_roi/`)
- **Desnormalização Condicionada à Perspectiva:** Identificação automática da câmera via expressão regular (`r"(camera\d+HD)"`) para selecionar o ponto de referência anatômico no plano da imagem:
  - *Câmeras inclinadas (`camera52HD`, `camera71HD`, `camera122HD`):* base da caixa delimitadora `(x_px, y_bottom_px)`, alinhada ao ponto de contato dos pés com o piso.
  - *Câmera zenital a 90° (`camera62HD`):* centro geométrico `(x_px, y_center_px)`, correspondente à projeção ortogonal do indivíduo visto de topo.
- **Filtragem por Ray Casting:** Teste de pertinência em polígonos de ROI calibrados por câmera utilizando `cv2.pointPolygonTest(..., measureDist=False) >= 0` (critério inclusivo de fronteira).

---

## Resumo dos Resultados Quantitativos

| Cenário de Avaliação | Escopo da Contagem | Amostra | Erro Médio Absoluto (MAE) |
| :--- | :--- | :---: | :---: |
| **Validação Interna (In-Distribution)** | Cena inteira (baseline do detector) | 195 imagens | `0,9436` pessoas/imagem |
| **Prova de Fogo (Out-of-Distribution)** | Cena inteira (minimercado inédito) | 5 imagens | `1,4000` pessoas/imagem |
| **Prova de Fogo (Out-of-Distribution)** | **Apenas dentro da ROI da fila** | **5 imagens** | **`0,6000` pessoas/imagem** |

- Na validação interna, o sistema contabilizou **1.187 clientes efetivamente em fila** (49,6% das 2.392 detecções totais), separando consumidores em espera de clientes apenas circulando pelos corredores.
- No cenário inédito (*Out-of-Distribution*), a filtragem espacial pelas ROIs reduziu o erro de contagem em **57,1%** frente à cena inteira (`1,4000` para `0,6000` pessoas/imagem).

---

## Como Reproduzir o Ambiente Local

1. **Clone o repositório:**
   ```bash
   git clone https://github.com/tainavpandolfi-dot/visao-computacional-filas-supermercado.git
   cd visao-computacional-filas-supermercado
   ```

2. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Execute o pipeline de pré-processamento (Etapa 1):**
   - Insira sua chave da API do Roboflow na variável `ROBOFLOW_API_KEY` em `etapa1_preprocessamento/processar_dataset.py`.
   - Rode o script em um diretório sem caracteres acentuados no caminho:
     ```bash
     python etapa1_preprocessamento/processar_dataset.py
     ```
   - Os diretórios `dataset_raw/` e `dataset_preprocessed/` (960 imagens e rótulos sincronizados) serão gerados automaticamente na raiz do projeto.

4. **Execute os notebooks das Etapas 2 e 3:**
   - Abra `etapa2_deteccao_yolo/parte2.ipynb` e `etapa3_geometria_roi/parte3.ipynb` no Jupyter Notebook, VS Code ou Google Colab para reproduzir o treinamento, a extração de coordenadas e a auditoria das ROIs.

   ## Rede Neural Utilizada e Link para os Checkpoints (`best.pt`)

- **Arquitetura Base:** **YOLO11n** (`yolo11n.pt`, biblioteca *Ultralytics*), inicializada com pesos pré-treinados no dataset MS COCO e ajustada via *Transfer Learning* (*Fine-Tuning*) sobre as 765 imagens pré-processadas de treino e 195 de validação do dataset `cf_4cam_verano_con_pies`.
- **Configuração do Treinamento Final (`modelo_otimizado`):** 100 épocas com *Early Stopping* (`patience=20`), resolução `imgsz=640` e `batch=16` (alcançando `mAP50 = 96,1%` e `F1-Score = 0,93`).
- **Download do Checkpoint Treinado (`best.pt`):** [Acessar checkpoint do modelo otimizado (YOLO11n)][(COLE_AQUI_O_LINK_DO_BEST_PT)](https://github.com/tainavpandolfi-dot/visao-computacional-filas-supermercado/releases/download/v1.0/best.pt)
- **Como carregar o modelo para inferência:**
  ```python
  from ultralytics import YOLO

  model = YOLO("best.pt")
  results = model.predict(source="caminho/das/imagens", imgsz=640, conf=0.25)
