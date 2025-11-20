"""
Módulo de Entrenamiento y Evaluación
Entrena y evalúa el modelo de clasificación de cáncer de piel
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    roc_curve, auc, roc_auc_score
)
from sklearn.preprocessing import label_binarize
import tensorflow as tf
from tensorflow import keras
import json
from datetime import datetime

# Importar módulos propios
from attention_model import AttentionSkinCancerModel, create_callbacks
from data_preparation import HAM10000DataPreparation


class ModelTrainer:
    """
    Clase para entrenar el modelo de clasificación de cáncer de piel
    """
    
    def __init__(self, model, train_gen, val_gen, test_gen, class_indices, 
                 output_dir='results'):
        """
        Args:
            model: Modelo de Keras a entrenar
            train_gen: Generador de datos de entrenamiento
            val_gen: Generador de datos de validación
            test_gen: Generador de datos de test
            class_indices: Diccionario de índices de clases
            output_dir: Directorio para guardar resultados
        """
        self.model = model
        self.train_gen = train_gen
        self.val_gen = val_gen
        self.test_gen = test_gen
        self.class_indices = class_indices
        self.class_names = {v: k for k, v in class_indices.items()}
        self.output_dir = output_dir
        self.history = None
        
        # Crear directorio de salida
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"✓ Trainer inicializado (output: {output_dir})")
    
    def train(self, epochs=50, class_weights=None, callbacks=None):
        """
        Entrena el modelo
        
        Args:
            epochs: Número de épocas
            class_weights: Pesos de clase para balanceo
            callbacks: Lista de callbacks
            
        Returns:
            history: Historial de entrenamiento
        """
        print("\n" + "="*60)
        print("🚀 INICIANDO ENTRENAMIENTO")
        print("="*60)
        print(f"Épocas: {epochs}")
        print(f"Train samples: {self.train_gen.samples}")
        print(f"Val samples: {self.val_gen.samples}")
        print(f"Batch size: {self.train_gen.batch_size}")
        print(f"Steps por época: {len(self.train_gen)}")
        
        # Entrenar
        start_time = datetime.now()
        
        self.history = self.model.fit(
            self.train_gen,
            validation_data=self.val_gen,
            epochs=epochs,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1
        )
        
        end_time = datetime.now()
        training_time = (end_time - start_time).total_seconds() / 60
        
        print("\n" + "="*60)
        print(f"✅ ENTRENAMIENTO COMPLETADO ({training_time:.1f} minutos)")
        print("="*60)
        
        # Guardar historial
        self._save_history()
        
        return self.history
    
    def _save_history(self):
        """Guarda el historial de entrenamiento"""
        history_path = os.path.join(self.output_dir, 'training_history.json')
        
        # Convertir a formato serializable
        history_dict = {}
        for key, values in self.history.history.items():
            history_dict[key] = [float(v) for v in values]
        
        with open(history_path, 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        print(f"✓ Historial guardado: {history_path}")
    
    def plot_training_history(self, save=True):
        """
        Grafica el historial de entrenamiento
        
        Args:
            save: Si guardar las gráficas
        """
        if self.history is None:
            print("⚠️ No hay historial de entrenamiento")
            return
        
        print("\n📊 Generando gráficas de entrenamiento...")
        
        history = self.history.history
        epochs_range = range(1, len(history['loss']) + 1)
        
        # Crear figura con subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Historial de Entrenamiento', fontsize=16, fontweight='bold')
        
        # 1. Loss
        axes[0, 0].plot(epochs_range, history['loss'], 'b-', label='Train Loss', linewidth=2)
        axes[0, 0].plot(epochs_range, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        axes[0, 0].set_title('Loss', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Época')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Accuracy
        axes[0, 1].plot(epochs_range, history['accuracy'], 'b-', label='Train Accuracy', linewidth=2)
        axes[0, 1].plot(epochs_range, history['val_accuracy'], 'r-', label='Val Accuracy', linewidth=2)
        axes[0, 1].set_title('Accuracy', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Época')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. AUC
        if 'auc' in history:
            axes[1, 0].plot(epochs_range, history['auc'], 'b-', label='Train AUC', linewidth=2)
            axes[1, 0].plot(epochs_range, history['val_auc'], 'r-', label='Val AUC', linewidth=2)
            axes[1, 0].set_title('AUC', fontsize=12, fontweight='bold')
            axes[1, 0].set_xlabel('Época')
            axes[1, 0].set_ylabel('AUC')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Precision y Recall
        if 'precision' in history and 'recall' in history:
            axes[1, 1].plot(epochs_range, history['precision'], 'b-', label='Train Precision', linewidth=2)
            axes[1, 1].plot(epochs_range, history['val_precision'], 'r-', label='Val Precision', linewidth=2)
            axes[1, 1].plot(epochs_range, history['recall'], 'g-', label='Train Recall', linewidth=2)
            axes[1, 1].plot(epochs_range, history['val_recall'], 'm-', label='Val Recall', linewidth=2)
            axes[1, 1].set_title('Precision & Recall', fontsize=12, fontweight='bold')
            axes[1, 1].set_xlabel('Época')
            axes[1, 1].set_ylabel('Score')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            save_path = os.path.join(self.output_dir, 'training_history.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Gráficas guardadas: {save_path}")
        
        plt.show()
    
    def evaluate(self, save_results=True):
        """
        Evalúa el modelo en el conjunto de test
        
        Args:
            save_results: Si guardar los resultados
            
        Returns:
            results: Diccionario con métricas de evaluación
        """
        print("\n" + "="*60)
        print("📊 EVALUANDO MODELO EN TEST SET")
        print("="*60)
        
        # Evaluar con Keras
        test_loss, test_acc, test_auc, test_precision, test_recall = self.model.evaluate(
            self.test_gen,
            verbose=1
        )
        
        # Obtener predicciones
        print("\n🔮 Generando predicciones...")
        y_pred_probs = self.model.predict(self.test_gen, verbose=1)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_true = self.test_gen.classes
        
        # Calcular métricas detalladas
        results = {
            'test_loss': float(test_loss),
            'test_accuracy': float(test_acc),
            'test_auc': float(test_auc),
            'test_precision': float(test_precision),
            'test_recall': float(test_recall),
            'num_samples': len(y_true),
            'num_classes': len(self.class_names)
        }
        
        # F1-Score
        from sklearn.metrics import f1_score
        f1_macro = f1_score(y_true, y_pred, average='macro')
        f1_weighted = f1_score(y_true, y_pred, average='weighted')
        results['f1_macro'] = float(f1_macro)
        results['f1_weighted'] = float(f1_weighted)
        
        # Mostrar resultados
        print("\n📈 RESULTADOS EN TEST SET:")
        print(f"  Loss: {test_loss:.4f}")
        print(f"  Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
        print(f"  AUC: {test_auc:.4f}")
        print(f"  Precision: {test_precision:.4f}")
        print(f"  Recall: {test_recall:.4f}")
        print(f"  F1-Score (macro): {f1_macro:.4f}")
        print(f"  F1-Score (weighted): {f1_weighted:.4f}")
        
        # Classification Report
        print("\n📋 Classification Report:")
        class_names_list = [self.class_names[i] for i in range(len(self.class_names))]
        report = classification_report(y_true, y_pred, target_names=class_names_list)
        print(report)
        
        # Guardar report
        if save_results:
            report_path = os.path.join(self.output_dir, 'classification_report.txt')
            with open(report_path, 'w') as f:
                f.write(report)
            print(f"✓ Report guardado: {report_path}")
        
        # Confusion Matrix
        self.plot_confusion_matrix(y_true, y_pred, save=save_results)
        
        # ROC Curves
        self.plot_roc_curves(y_true, y_pred_probs, save=save_results)
        
        # Guardar resultados
        if save_results:
            results_path = os.path.join(self.output_dir, 'test_results.json')
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"✓ Resultados guardados: {results_path}")
        
        return results
    
    def plot_confusion_matrix(self, y_true, y_pred, save=True):
        """
        Grafica la matriz de confusión
        
        Args:
            y_true: Etiquetas verdaderas
            y_pred: Predicciones
            save: Si guardar la gráfica
        """
        print("\n📊 Generando matriz de confusión...")
        
        # Calcular matriz de confusión
        cm = confusion_matrix(y_true, y_pred)
        
        # Normalizar
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Crear figura
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))
        
        # Matriz sin normalizar
        class_names_list = [self.class_names[i] for i in range(len(self.class_names))]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names_list,
                    yticklabels=class_names_list,
                    ax=axes[0])
        axes[0].set_title('Matriz de Confusión (Counts)', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Verdadero')
        axes[0].set_xlabel('Predicho')
        
        # Matriz normalizada
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=class_names_list,
                    yticklabels=class_names_list,
                    ax=axes[1])
        axes[1].set_title('Matriz de Confusión (Normalizada)', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Verdadero')
        axes[1].set_xlabel('Predicho')
        
        plt.tight_layout()
        
        if save:
            save_path = os.path.join(self.output_dir, 'confusion_matrix.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Matriz de confusión guardada: {save_path}")
        
        plt.show()
    
    def plot_roc_curves(self, y_true, y_pred_probs, save=True):
        """
        Grafica las curvas ROC para cada clase
        
        Args:
            y_true: Etiquetas verdaderas
            y_pred_probs: Probabilidades predichas
            save: Si guardar la gráfica
        """
        print("\n📊 Generando curvas ROC...")
        
        # Binarizar etiquetas
        n_classes = len(self.class_names)
        y_true_bin = label_binarize(y_true, classes=range(n_classes))
        
        # Calcular ROC para cada clase
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Micro-average ROC
        fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_pred_probs.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        
        # Graficar
        plt.figure(figsize=(12, 10))
        
        # Micro-average
        plt.plot(fpr["micro"], tpr["micro"],
                label=f'Micro-average (AUC = {roc_auc["micro"]:.2f})',
                color='deeppink', linestyle=':', linewidth=4)
        
        # Por clase
        colors = plt.cm.Set3(np.linspace(0, 1, n_classes))
        for i, color in zip(range(n_classes), colors):
            class_name = self.class_names[i]
            plt.plot(fpr[i], tpr[i], color=color, linewidth=2,
                    label=f'{class_name} (AUC = {roc_auc[i]:.2f})')
        
        # Línea diagonal
        plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random (AUC = 0.50)')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Curvas ROC Multi-clase', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, alpha=0.3)
        
        if save:
            save_path = os.path.join(self.output_dir, 'roc_curves.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Curvas ROC guardadas: {save_path}")
        
        plt.show()
    
    def plot_sample_predictions(self, num_samples=16, save=True):
        """
        Visualiza predicciones de muestra
        
        Args:
            num_samples: Número de muestras a visualizar
            save: Si guardar la gráfica
        """
        print(f"\n🖼️ Visualizando {num_samples} predicciones de muestra...")
        
        # Obtener batch de imágenes
        x_batch, y_batch = next(iter(self.test_gen))
        x_batch = x_batch[:num_samples]
        y_batch = y_batch[:num_samples]
        
        # Predecir
        y_pred_probs = self.model.predict(x_batch, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_true = np.argmax(y_batch, axis=1)
        
        # Visualizar
        rows = int(np.sqrt(num_samples))
        cols = int(np.ceil(num_samples / rows))
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols*3, rows*3))
        axes = axes.flatten()
        
        for i in range(num_samples):
            axes[i].imshow(x_batch[i])
            
            true_class = self.class_names[y_true[i]]
            pred_class = self.class_names[y_pred[i]]
            confidence = y_pred_probs[i][y_pred[i]] * 100
            
            color = 'green' if y_true[i] == y_pred[i] else 'red'
            
            axes[i].set_title(
                f'True: {true_class}\nPred: {pred_class}\nConf: {confidence:.1f}%',
                fontsize=8,
                color=color,
                fontweight='bold'
            )
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save:
            save_path = os.path.join(self.output_dir, 'sample_predictions.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Predicciones de muestra guardadas: {save_path}")
        
        plt.show()


if __name__ == "__main__":
    print("="*60)
    print("🎯 ENTRENAMIENTO Y EVALUACIÓN DE MODELO")
    print("="*60)
    
    # Este script se ejecutará desde el script principal
    print("\n⚠️ Este módulo debe ser importado desde el script principal")
    print("Ejecuta: python main.py")

