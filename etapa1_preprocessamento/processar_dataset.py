import os
import cv2
import numpy as np
import shutil
from roboflow import Roboflow

def setup_dataset_from_roboflow(api_key: str, workspace: str, project_slug: str, version_num: int, target_dir: str):
    print("[INFO] Baixando dataset via Roboflow API...")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_slug)
    dataset = project.version(version_num).download("yolov8", location=target_dir)
    print(f"[INFO] Ingestao concluida. Localizacao: {dataset.location}")
    return dataset.location

class ImageConditioningPipeline:
    def __init__(self, clahe_clip_limit=2.5, clahe_tile_grid=(8, 8), 
                 bilateral_d=9, bilateral_sigma_color=75.0, bilateral_sigma_space=75.0,
                 morph_kernel_size=3):
        
        self.clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=clahe_tile_grid)
        self.bilateral_d = bilateral_d
        self.bilateral_sigma_color = bilateral_sigma_color
        self.bilateral_sigma_space = bilateral_sigma_space
        self.morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size)
        )

    def process_image(self, bgr_img: np.ndarray) -> np.ndarray:
        if bgr_img is None:
            raise ValueError("Matriz de imagem de entrada invalida.")

        lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        
        l_equalized = self.clahe.apply(l_channel)
        
        lab_equalized = cv2.merge((l_equalized, a_channel, b_channel))
        bgr_val_conditioned = cv2.cvtColor(lab_equalized, cv2.COLOR_LAB2BGR)

        bgr_space_conditioned = cv2.bilateralFilter(
            bgr_val_conditioned, 
            d=self.bilateral_d, 
            sigmaColor=self.bilateral_sigma_color, 
            sigmaSpace=self.bilateral_sigma_space
        )
        
        channels = cv2.split(bgr_space_conditioned)
        processed_channels = [
            cv2.morphologyEx(ch, cv2.MORPH_CLOSE, self.morph_kernel) for ch in channels
        ]
        return cv2.merge(processed_channels)

def process_dataset_split(input_img_dir: str, output_img_dir: str, pipeline: ImageConditioningPipeline):
    os.makedirs(output_img_dir, exist_ok=True)
    
    print(f"\n[DEBUG] --- Iniciando processamento de imagens ---")
    print(f"[DEBUG] Diretorio de origem (Imagens): {os.path.abspath(input_img_dir)}")
    print(f"[DEBUG] Diretorio de destino (Imagens): {os.path.abspath(output_img_dir)}")
    
    if not os.path.exists(input_img_dir):
        print(f"[ERRO] O diretorio de imagens origem nao existe: {input_img_dir}")
        return

    # Busca ignorando case sensitivity (JPG, jpg, Png, etc)
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    all_files = os.listdir(input_img_dir)
    image_paths = [os.path.join(input_img_dir, f) for f in all_files if f.lower().endswith(valid_extensions)]
        
    print(f"[DEBUG] Total de arquivos na pasta: {len(all_files)}")
    print(f"[DEBUG] Total de imagens encontradas para processar: {len(image_paths)}")
    
    if len(image_paths) == 0:
        print("[AVISO] Nenhuma imagem valida encontrada neste diretorio!")
        return

    processadas = 0
    for img_path in image_paths:
        filename = os.path.basename(img_path)
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"[ERRO] cv2 nao conseguiu ler a imagem: {img_path}")
            continue
            
        processed_img = pipeline.process_image(img)
        
        out_path = os.path.join(output_img_dir, filename)
        sucesso = cv2.imwrite(out_path, processed_img)
        if sucesso:
            processadas += 1
        else:
            print(f"[ERRO] Falha ao salvar a imagem em: {out_path}")
            
    print(f"[SUCESSO] {processadas}/{len(image_paths)} imagens processadas e salvas em {output_img_dir}")

def process_labels(input_label_dir: str, output_label_dir: str):
    os.makedirs(output_label_dir, exist_ok=True)
    
    print(f"\n[DEBUG] --- Iniciando copia de labels ---")
    print(f"[DEBUG] Diretorio de origem (Labels): {os.path.abspath(input_label_dir)}")
    print(f"[DEBUG] Diretorio de destino (Labels): {os.path.abspath(output_label_dir)}")
    
    if not os.path.exists(input_label_dir):
        print(f"[ERRO] O diretorio de labels origem nao existe: {input_label_dir}")
        return

    all_files = os.listdir(input_label_dir)
    label_files = [os.path.join(input_label_dir, f) for f in all_files if f.lower().endswith('.txt')]
    
    print(f"[DEBUG] Total de arquivos de texto (.txt) encontrados: {len(label_files)}")
    
    copiados = 0
    for lbl in label_files:
        lbl_name = os.path.basename(lbl)
        try:
            shutil.copy2(lbl, os.path.join(output_label_dir, lbl_name))
            copiados += 1
        except Exception as e:
            print(f"[ERRO] Falha ao copiar label {lbl_name}: {e}")
            
    print(f"[SUCESSO] {copiados}/{len(label_files)} labels copiados.")

def main():
    ROBOFLOW_API_KEY = "SUA_API_KEY_AQUI"
    WORKSPACE = "amuletspace"
    PROJECT_SLUG = "cf_4cam_verano_con_pies"
    VERSION = 1
    
    # Adicionando verificação de caminho absoluto para garantir onde estamos
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    print(f"[DEBUG] Diretorio base de execucao: {BASE_DIR}")
    
    RAW_DATASET_DIR = os.path.join(BASE_DIR, "dataset_raw")
    PROCESSED_DATASET_DIR = os.path.join(BASE_DIR, "dataset_preprocessed")
    
    if not os.path.exists(RAW_DATASET_DIR):
        print(f"[DEBUG] Criando pasta e baixando raw dataset em: {RAW_DATASET_DIR}")
        setup_dataset_from_roboflow(
            api_key=ROBOFLOW_API_KEY,
            workspace=WORKSPACE,
            project_slug=PROJECT_SLUG,
            version_num=VERSION,
            target_dir=RAW_DATASET_DIR
        )

    # Verifica se o data.yaml existe para copiar para a pasta de destino
    data_yaml_src = os.path.join(RAW_DATASET_DIR, "data.yaml")
    if os.path.exists(data_yaml_src):
        os.makedirs(PROCESSED_DATASET_DIR, exist_ok=True)
        shutil.copy2(data_yaml_src, os.path.join(PROCESSED_DATASET_DIR, "data.yaml"))
        print("[INFO] Arquivo data.yaml copiado com sucesso.")

    pipeline = ImageConditioningPipeline()
    splits = ["train", "valid", "test"]
    
    for split in splits:
        print(f"\n================ PROCESSANDO SPLIT: {split.upper()} ================")
        raw_img_path = os.path.join(RAW_DATASET_DIR, split, "images")
        raw_label_path = os.path.join(RAW_DATASET_DIR, split, "labels")
        
        proc_img_path = os.path.join(PROCESSED_DATASET_DIR, split, "images")
        proc_label_path = os.path.join(PROCESSED_DATASET_DIR, split, "labels")
        
        if os.path.exists(os.path.join(RAW_DATASET_DIR, split)):
            process_dataset_split(raw_img_path, proc_img_path, pipeline)
            process_labels(raw_label_path, proc_label_path)
        else:
            print(f"[AVISO] Pasta para o split '{split}' não encontrada em {RAW_DATASET_DIR}")
                    
    print("\n[SUCESSO] Pipeline concluido. Verifique os logs acima para confirmar o processamento.")

if __name__ == "__main__":
    main()