import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from pathlib import Path
import subprocess
import threading
import sys
import os
import shutil
import json
import numpy as np
import cv2
import tensorflow as tf

# --- Bloco 1: Adiciona a pasta raiz ao sys.path ---
try:
    script_path = os.path.abspath(__file__)
    project_root = os.path.dirname(script_path)
    if project_root not in sys.path:
        sys.path.append(project_root)
    print(f"Raiz do projeto adicionada ao sys.path: {project_root}")
except NameError:
    print("Aviso: Não foi possível determinar a raiz do projeto automaticamente.")
    project_root = "."

# --- Bloco 2: Importações dos Módulos do Projeto ---
try:
    from database_manager import (
        add_image, remove_image, update_image_analysis_result,
        get_images_by_ids, get_all_images_detailed, get_calibration_params
    )
    # Importa do arquivo que acabamos de corrigir
    from adicionar_imagem_gui import get_next_available_path, IMAGE_DIR
    from treinar_ia import dice_coef, dice_coef_loss, IMG_HEIGHT, IMG_WIDTH
    from utils import safe_imread, ensure_dir, compute_metrics, overlay_mask

    MODEL_FILENAME = "modelo_unet_desmatamento.h5"
    PREDICTION_THRESHOLD = 0.5

    # --- CAMINHO ATUALIZADO ---
    # Salva os overlays na pasta mestre 'images'
    OUTPUT_IA_DIR = Path("images")
    # --- FIM DA ATUALIZAÇÃO ---

    CONFIANCA_IA = 0.80

except ImportError as e:
    messagebox.showerror("Erro Crítico de Importação",
                         f"Falha ao importar módulo: {e}")
    sys.exit(1)

# --- Funções Auxiliares Globais ---
# (As funções ensure_dir, compute_metrics, e overlay_mask permanecem as mesmas)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
    return p


def compute_metrics(mask: np.ndarray) -> dict:
    mask_bin = (mask > 128).astype(np.uint8)
    total = mask_bin.size
    positive = int(mask_bin.sum())
    coverage = positive / total if total else 0.0
    return {"pixels_total": total, "pixels_desmatado": positive, "percentual": coverage * 100.0}


def overlay_mask(bgr: np.ndarray, mask: np.ndarray, color=(0, 0, 255), alpha=0.5) -> np.ndarray:
    overlay = bgr.copy()
    mask_u8 = (mask > 128).astype(np.uint8) * 255
    overlay[mask_u8 > 0] = color
    out = cv2.addWeighted(overlay, alpha, bgr, 1 - alpha, 0)
    return out

# --- Classe Principal da Aplicação GUI ---


class DeforestationApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sistema de Detecção de Desmatamento")
        self.geometry("850x600")

        self.loaded_model = None
        self.processing_thread = None

        self.create_widgets()
        self.refresh_image_list()

    def load_model_on_startup(self):
        """Carrega o modelo Keras na inicialização."""
        model_path = Path(MODEL_FILENAME)
        if not model_path.exists():
            messagebox.showwarning("Modelo Não Encontrado",
                                   f"Arquivo '{MODEL_FILENAME}' não encontrado.\n"
                                   "O processamento com IA estará desabilitado.\n"
                                   "Execute 'treinar_ia.py' para gerar o modelo.")
            return None
        try:
            print(f"Carregando modelo IA de: {MODEL_FILENAME}...")
            model = tf.keras.models.load_model(
                model_path,
                custom_objects={'dice_coef': dice_coef,
                                'dice_coef_loss': dice_coef_loss}
            )
            print("Modelo IA carregado com sucesso.")
            return model
        except Exception as e:
            messagebox.showerror("Erro ao Carregar Modelo",
                                 f"Falha ao carregar '{MODEL_FILENAME}':\n{e}")
            return None

    def create_widgets(self):
        # --- Frame Principal ---
        main_frame = ttk.Frame(self, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # --- Tabela (Treeview) para Listar Imagens ---
        tree_frame = ttk.Frame(main_frame)
        tree_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        columns = ("id", "filename", "status", "percentage", "added_at")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="headings")
        self.tree.heading("id", text="ID")
        self.tree.column("id", width=50, anchor=tk.CENTER, stretch=False)
        self.tree.heading("filename", text="Nome do Arquivo")
        self.tree.column("filename", width=280)
        self.tree.heading("status", text="Status")
        self.tree.column("status", width=100, anchor=tk.CENTER, stretch=False)
        self.tree.heading("percentage", text="Desmatamento (%)")
        self.tree.column("percentage", width=130, anchor=tk.E)
        self.tree.heading("added_at", text="Adicionado em")
        self.tree.column("added_at", width=150, stretch=False)
        scrollbar = ttk.Scrollbar(
            tree_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.bind('<<TreeviewSelect>>', self.on_item_select)
        self.selected_item_ids = []

        # --- Frame para os Botões ---
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X)

        self.add_button = ttk.Button(
            button_frame, text="Adicionar Imagem...", command=self.add_image_action)
        self.add_button.pack(side=tk.LEFT, padx=5, pady=5)
        process_state = tk.DISABLED if self.loaded_model is None else tk.DISABLED
        self.process_button = ttk.Button(
            button_frame, text="Processar Selecionadas (IA)", command=self.process_selected_action, state=process_state)
        self.process_button.pack(side=tk.LEFT, padx=5, pady=5)
        self.remove_button = ttk.Button(
            button_frame, text="Remover Selecionadas", command=self.remove_selected_action, state=tk.DISABLED)
        self.remove_button.pack(side=tk.LEFT, padx=5, pady=5)

        self.refresh_button = ttk.Button(
            button_frame, text="Atualizar Lista", command=self.refresh_image_list)
        self.refresh_button.pack(side=tk.RIGHT, padx=5, pady=5)

        # --- Barra de Status ---
        self.status_var = tk.StringVar()
        self.status_bar = ttk.Label(
            self, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W, padding="2 5")
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.update_status("Pronto.")

    def update_status(self, message):
        """Atualiza a mensagem na barra de status."""
        self.status_var.set(message)

    def on_item_select(self, event):
        """Chamado quando itens são selecionados na Treeview."""
        selected_items = self.tree.selection()
        self.selected_item_ids = [self.tree.item(
            item, "values")[0] for item in selected_items]
        has_selection = len(self.selected_item_ids) > 0

        self.process_button.config(
            state=tk.NORMAL if has_selection else tk.DISABLED)
        self.remove_button.config(
            state=tk.NORMAL if has_selection else tk.DISABLED)

    def refresh_image_list(self):
        """Busca os dados no DB e atualiza a Treeview."""
        self.update_status("Atualizando lista de imagens...")
        try:
            for item in self.tree.get_children():
                self.tree.delete(item)
            all_images_data = get_all_images_detailed()
            for image_data in all_images_data:
                percentage_str = ""
                status = image_data.get('analysis_status', 'N/A')
                if status == 'success':
                    percentage_val = image_data.get(
                        'deforestation_percentage', 0.0)
                    percentage_str = f"{percentage_val:.2f}" if percentage_val is not None else "0.00"
                added_at_val = image_data.get('added_at', '')
                added_at_str = added_at_val[:19] if added_at_val else ''

                # CORREÇÃO: Garante que o caminho da imagem esteja correto
                img_name = image_data.get('filename', '')
                img_path_local_str = str((IMAGE_DIR / img_name).resolve())

                self.tree.insert("", tk.END, values=(
                    image_data.get('id', ''), img_name, status,
                    percentage_str, added_at_str))
            self.update_status(f"{len(all_images_data)} imagens carregadas.")
        except Exception as e:
            messagebox.showerror("Erro de Banco de Dados",
                                 f"Falha ao buscar imagens: {e}")
            self.update_status("Erro ao buscar dados.")
        finally:
            self.on_item_select(None)

    def add_image_action(self):
        """Lógica para adicionar nova(s) imagem(ns)."""
        self.update_status("Selecionando imagem(ns)...")
        try:
            # --- ESTA É A VERSÃO CORRETA ---
            # A função é a MESMA ('askopenfilename'), mas com 'multiple=True'
            original_path_tuple = filedialog.askopenfilename(
                title="Selecione uma ou mais imagens (use Ctrl+Click)", 
                filetypes=[
                    ("Imagens", "*.png *.jpg *.jpeg *.tif *.webp")
                ],
                multiple=True  # <--- ESTE É O SEGREDO
            )
            # --- FIM DA CORREÇÃO ---

            if not original_path_tuple:
                self.update_status("Adição cancelada.")
                return

            added_count = 0
            # Quando multiple=True, ele retorna uma tupla, 
            # então o loop 'for' funciona.
            for original_path_str in original_path_tuple:
                
                original_path = Path(original_path_str)
                extension = original_path.suffix.lower()
                filename, destination_path = get_next_available_path(
                    IMAGE_DIR, extension)

                IMAGE_DIR.mkdir(exist_ok=True)
                shutil.copy(original_path, destination_path)
                
                add_image(filename=filename, file_path=str(destination_path.resolve()),
                          capture_date="N/A", source="Upload via GUI")
                
                added_count += 1

            self.update_status(f"{added_count} imagem(ns) adicionada(s).")
            self.refresh_image_list()

        except Exception as e:
            messagebox.showerror("Erro ao Adicionar", f"{e}")
            self.update_status("Erro ao adicionar.")

    def remove_selected_action(self):
        """Lógica para remover as imagens selecionadas."""
        if not self.selected_item_ids:
            messagebox.showwarning("Nenhuma Seleção", "Selecione imagens.")
            return
        ids_to_remove = [int(id_val) for id_val in self.selected_item_ids]
        ids_str = ', '.join(map(str, ids_to_remove))
        if not messagebox.askyesno("Confirmar Remoção", f"Remover {len(ids_to_remove)} imagem(ns) (IDs: {ids_str})?"):
            self.update_status("Remoção cancelada.")
            return
        self.update_status(f"Removendo IDs: {ids_str}...")
        removed_count = 0
        errors = []
        try:
            # Pega os caminhos antes de apagar do DB
            records = get_images_by_ids(ids_to_remove)

            for img_id in ids_to_remove:
                remove_image(img_id)  # Apaga do DB
                removed_count += 1

            # Apaga os arquivos físicos (inclusive máscaras e overlays)
            for r in records:
                img_path_db = r['file_path']
                # Constrói o caminho local correto
                p = IMAGE_DIR / Path(img_path_db).name

                if p.exists():
                    os.remove(p)
                # Apaga também a máscara e o overlay correspondentes
                mask_p = OUTPUT_IA_DIR / f"{p.stem}_mask.png"
                overlay_p = OUTPUT_IA_DIR / f"{p.stem}_overlay_IA.png"
                if mask_p.exists():
                    os.remove(mask_p)
                if overlay_p.exists():
                    os.remove(overlay_p)

        except Exception as e:
            errors.append(f"Erro ID {img_id}: {e}")
        if errors:
            messagebox.showerror("Erro na Remoção", "\n".join(errors))
        message = f"{removed_count} removida(s)."
        message += " Erros ocorreram." if errors else ""
        self.update_status(message)
        self.refresh_image_list()

    # --- FUNÇÕES DE PROCESSAMENTO COM THREAD ---

    def process_selected_action(self):
        """Inicia o processamento IA em uma thread separada."""
        if not self.selected_item_ids:
            messagebox.showwarning(
                "Nenhuma Seleção", "Selecione imagens para processar.")
            return
        # Carrega o modelo on-demand se não estiver carregado
        if self.loaded_model is None:
            self.loaded_model = self.load_model_on_startup()
            if self.loaded_model is None:
                return
        if self.processing_thread and self.processing_thread.is_alive():
            messagebox.showwarning(
                "Aguarde", "Um processamento já está em andamento.")
            return

        ids_to_process = [int(id_val) for id_val in self.selected_item_ids]
        ids_str = ', '.join(map(str, ids_to_process))

        if not messagebox.askyesno("Confirmar Processamento",
                                   f"Processar {len(ids_to_process)} imagem(ns) (IDs: {ids_str}) com a IA?\n"
                                   "A interface continuará responsiva."):
            self.update_status("Processamento cancelado.")
            return

        self._set_buttons_state(tk.DISABLED)
        self.update_status(
            f"Iniciando thread de processamento para {len(ids_to_process)} imagens...")

        self.processing_thread = threading.Thread(
            target=self._run_processing_thread,
            args=(ids_to_process,),
            daemon=True
        )
        self.processing_thread.start()

    def _run_processing_thread(self, ids_to_process):
        """Esta função roda na thread separada e faz o trabalho pesado."""
        total_items = len(ids_to_process)
        processed_count = 0
        errors = []

        try:
            ensure_dir(OUTPUT_IA_DIR)

            image_records = get_images_by_ids(ids_to_process)

            for i, record in enumerate(image_records):
                image_id = record['id']
                image_path_str = record['file_path']
                image_path = Path(image_path_str)

                self.after(0, self.update_status,
                           f"Processando {i+1}/{total_items}: ID {image_id}...")

                try:
                    # --- CORREÇÃO DE CAMINHO ---
                    # Garante que está lendo do local correto,
                    # mesmo que o DB tenha um caminho antigo
                    img_name = image_path.name
                    img_path_local = IMAGE_DIR / img_name
                    # --- FIM DA CORREÇÃO ---

                    img_original = safe_imread(
                        str(img_path_local), grayscale=False)
                    if img_original is None:
                        raise ValueError(
                            f"Falha ao carregar imagem {img_path_local.resolve()}")

                    original_h, original_w = img_original.shape[:2]
                    img_resized = cv2.resize(
                        img_original, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
                    img_normalized = img_resized / 255.0
                    img_batch = np.expand_dims(img_normalized, axis=0)

                    predicted_mask_prob = self.loaded_model.predict(
                        img_batch, verbose=0)[0]

                    predicted_mask_bin = (
                        predicted_mask_prob > PREDICTION_THRESHOLD).astype(np.uint8)
                    predicted_mask_original_size = cv2.resize(
                        predicted_mask_bin, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
                    predicted_mask_u8 = predicted_mask_original_size * 255

                    metrics = compute_metrics(predicted_mask_u8)
                    percentual = metrics.get('percentual', 0.0)
                    area_em_pixels = metrics.get('pixels_desmatado', 0)

                    # Salva o overlay na pasta mestre
                    overlay_ia = overlay_mask(img_original, predicted_mask_u8)
                    out_overlay_path = OUTPUT_IA_DIR / \
                        f"{img_path_local.stem}_overlay_IA.png"
                    cv2.imwrite(str(out_overlay_path), overlay_ia)

                    self.after(0, update_image_analysis_result, image_id,
                               percentual, area_em_pixels, CONFIANCA_IA)
                    processed_count += 1

                except Exception as e:
                    error_msg = f"Erro ao processar ID {image_id}: {e}"
                    print(f"[THREAD ERRO] {error_msg}")
                    errors.append(error_msg)

        except Exception as e:
            print(f"[THREAD ERRO GERAL] {e}")
            errors.append(f"Erro geral na thread: {e}")

        finally:
            self.after(0, self._processing_finished,
                       processed_count, total_items, errors)

    def _processing_finished(self, processed_count, total_items, errors):
        """Chamado pela thread via 'after' quando o processamento termina."""
        message = f"{processed_count}/{total_items} imagens processadas."
        if errors:
            message += f" ({len(errors)} erros ocorreram)."
            error_details = "\n".join(errors)
            messagebox.showerror(
                "Erros no Processamento", f"Ocorreram os seguintes erros:\n\n{error_details}")
        else:
            messagebox.showinfo("Processamento Concluído", message)

        self.update_status(message + " Atualizando lista...")
        self._set_buttons_state(tk.NORMAL)
        self.refresh_image_list()

    def _set_buttons_state(self, state):
        """Habilita ou desabilita os botões principais."""
        self.add_button.config(state=state)
        process_final_state = state if self.loaded_model else tk.DISABLED
        self.process_button.config(state=process_final_state)
        self.remove_button.config(state=state)
        self.refresh_button.config(state=state)


# --- Executa a Aplicação ---
if __name__ == "__main__":
    style = ttk.Style()
    available_themes = style.theme_names()
    if "clam" in available_themes:
        style.theme_use("clam")
    elif "vista" in available_themes:
        style.theme_use("vista")
    app = DeforestationApp()
    app.mainloop()
