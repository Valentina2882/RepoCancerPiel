"""
Interfaz de Predicción con Gradio
Interfaz web interactiva para clasificar lesiones de piel
"""

import gradio as gr
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf # DLL load error often due to Python version incompatibility
from tensorflow import keras
from tensorflow.keras.layers import Layer
import matplotlib.pyplot as plt
from attention_model import SoftAttention
import os
import sys


class SkinCancerPredictor:
    """
    Predictor de cáncer de piel con interfaz Gradio
    """
    
    def __init__(self, model_path, class_names=None):
        """
        Args:
            model_path: Ruta al modelo guardado
            class_names: Diccionario de nombres de clases
        """
        self.model_path = model_path
        self.model = None
        
        # Nombres de clases por defecto
        if class_names is None:
            self.class_names = {
                0: 'akiec',  # Actinic keratoses
                1: 'bcc',    # Basal cell carcinoma
                2: 'bkl',    # Benign keratosis
                3: 'df',     # Dermatofibroma
                4: 'mel',    # Melanoma
                5: 'nv',     # Melanocytic nevi
                6: 'vasc'    # Vascular lesions
            }
        else:
            self.class_names = class_names
        
        # Descripciones de las lesiones
        self.lesion_descriptions = {
            'akiec': {
                'name': 'Queratosis Actínica',
                'description': 'Lesión precancerosa causada por exposición solar prolongada.',
                'severity': 'Media',
                'color': '#FFA500'
            },
            'bcc': {
                'name': 'Carcinoma Basocelular',
                'description': 'Tipo más común de cáncer de piel, generalmente no letal.',
                'severity': 'Alta',
                'color': '#FF6347'
            },
            'bkl': {
                'name': 'Queratosis Benigna',
                'description': 'Lesión benigna común, no cancerosa.',
                'severity': 'Baja',
                'color': '#90EE90'
            },
            'df': {
                'name': 'Dermatofibroma',
                'description': 'Nódulo benigno común en la piel.',
                'severity': 'Baja',
                'color': '#90EE90'
            },
            'mel': {
                'name': 'Melanoma',
                'description': 'Tipo más peligroso de cáncer de piel.',
                'severity': 'Muy Alta',
                'color': '#DC143C'
            },
            'nv': {
                'name': 'Nevo Melanocítico',
                'description': 'Lunar común, generalmente benigno.',
                'severity': 'Baja',
                'color': '#90EE90'
            },
            'vasc': {
                'name': 'Lesión Vascular',
                'description': 'Lesión relacionada con vasos sanguíneos.',
                'severity': 'Baja',
                'color': '#87CEEB'
            }
        }
        
        self.load_model()
    
    def load_model(self):
        """Carga el modelo entrenado"""
        try:
            # Importar Layer aquí para evitar problemas de importación
            from tensorflow.keras.layers import Layer
            from attention_model import AttentionSkinCancerModel
            
            # Registrar custom objects
            class CustomScaleLayer(Layer):
                """Capa personalizada usada en algunos modelos guardados"""
                def __init__(self, scale=1.0, **kwargs):
                    super(CustomScaleLayer, self).__init__(**kwargs)
                    self.scale = scale

                def call(self, inputs):
                    if isinstance(inputs, (list, tuple)):
                        return [inp * self.scale for inp in inputs]
                    return inputs * self.scale

                def get_config(self):
                    config = super(CustomScaleLayer, self).get_config()
                    config.update({'scale': self.scale})
                    return config

            custom_objects = {
                'SoftAttention': SoftAttention,
                'CustomScaleLayer': CustomScaleLayer
            }
            
            print(f"📥 Intentando cargar modelo desde: {self.model_path}")
            
            # Intentar cargar modelo completo
            try:
                self.model = keras.models.load_model(
                    self.model_path, 
                    custom_objects=custom_objects,
                    compile=False
                )
                print(f"✓ Modelo cargado exitosamente")
            except ValueError as ve:
                if "mismatch" in str(ve).lower() or "count" in str(ve).lower():
                    print(f"⚠️ Desajuste de capas, reconstruyendo modelo...")
                    # Reconstruir modelo y cargar solo pesos
                    model_builder = AttentionSkinCancerModel(
                        num_classes=7,
                        input_shape=(224, 224, 3),
                        attention_module='sa',
                        grid_size=12
                    )
                    self.model = model_builder.build_model(freeze_base=False, dropout_rate=0.5)
                    
                    # Forzar construcción de pesos
                    dummy_input = tf.zeros((1, 224, 224, 3))
                    _ = self.model(dummy_input, training=False)
                    
                    # Cargar pesos
                    self.model.load_weights(self.model_path, by_name=True, skip_mismatch=True)
                    print(f"✓ Modelo reconstruido y pesos cargados")
                else:
                    raise ve
            
            # Verificar que el modelo tiene capas
            if len(self.model.layers) == 0:
                print("⚠️ ADVERTENCIA: Modelo sin capas")
                self.model = None
                
        except Exception as e:
            print(f"❌ Error cargando modelo: {e}")
            print(f"   Tipo de error: {type(e).__name__}")
            import traceback
            traceback.print_exc()
            self.model = None
    
    def preprocess_image(self, image, target_size=(224, 224)):
        """
        Preprocesa la imagen para predicción
        
        Args:
            image: Imagen PIL o numpy array
            target_size: Tamaño objetivo
            
        Returns:
            processed_image: Imagen procesada
        """
        # Convertir a PIL si es necesario
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image.astype('uint8'))
        
        # Redimensionar
        image = image.resize(target_size, Image.LANCZOS)
        
        # Convertir a array y normalizar
        img_array = np.array(image) / 255.0
        
        # Expandir dimensiones para batch
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def predict(self, image):
        """
        Realiza predicción sobre una imagen
        
        Args:
            image: Imagen a clasificar
            
        Returns:
            results: Diccionario con resultados de predicción
        """
        if self.model is None:
            return {
                'error': 'Modelo no cargado. Por favor, entrena el modelo primero.'
            }
        
        try:
            # Preprocesar
            processed_image = self.preprocess_image(image)
            
            # Predecir
            predictions = self.model.predict(processed_image, verbose=0)[0]
            
            # Obtener clase predicha
            predicted_class_idx = np.argmax(predictions)
            predicted_class = self.class_names[predicted_class_idx]
            confidence = predictions[predicted_class_idx] * 100
            
            # Información de la lesión
            lesion_info = self.lesion_descriptions[predicted_class]
            
            # Crear diccionario de probabilidades
            probabilities = {
                self.lesion_descriptions[self.class_names[i]]['name']: float(predictions[i] * 100)
                for i in range(len(predictions))
            }
            
            # Resultados
            results = {
                'predicted_class': predicted_class,
                'predicted_name': lesion_info['name'],
                'confidence': confidence,
                'description': lesion_info['description'],
                'severity': lesion_info['severity'],
                'probabilities': probabilities,
                'all_predictions': predictions.tolist()
            }
            
            return results
            
        except Exception as e:
            return {
                'error': f'Error en predicción: {str(e)}'
            }
    
    def create_prediction_visualization(self, image, results):
        """
        Crea visualización de la predicción
        
        Args:
            image: Imagen original
            results: Resultados de predicción
            
        Returns:
            fig: Figura de matplotlib
        """
        if 'error' in results:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, results['error'], 
                   ha='center', va='center', fontsize=14, color='red')
            ax.axis('off')
            return fig
        
        # Crear figura
        fig = plt.figure(figsize=(16, 6))
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.5])
        
        # Imagen original
        ax1 = fig.add_subplot(gs[0])
        ax1.imshow(image)
        ax1.set_title('Imagen de Entrada', fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        # Gráfico de barras de probabilidades
        ax2 = fig.add_subplot(gs[1])
        
        probs = results['probabilities']
        classes = list(probs.keys())
        values = list(probs.values())
        
        # Ordenar por probabilidad
        sorted_indices = np.argsort(values)[::-1]
        classes = [classes[i] for i in sorted_indices]
        values = [values[i] for i in sorted_indices]
        
        # Colores basados en severidad
        colors = []
        for cls in classes:
            # Buscar el código de clase
            class_code = None
            for code, info in self.lesion_descriptions.items():
                if info['name'] == cls:
                    class_code = code
                    break
            if class_code:
                colors.append(self.lesion_descriptions[class_code]['color'])
            else:
                colors.append('#CCCCCC')
        
        # Graficar
        bars = ax2.barh(classes, values, color=colors, edgecolor='black', linewidth=1.5)
        
        # Resaltar la predicción principal
        bars[0].set_edgecolor('red')
        bars[0].set_linewidth(3)
        
        ax2.set_xlabel('Probabilidad (%)', fontsize=12, fontweight='bold')
        ax2.set_title('Probabilidades de Clasificación', fontsize=14, fontweight='bold')
        ax2.set_xlim([0, 100])
        
        # Agregar valores en las barras
        for i, (bar, value) in enumerate(zip(bars, values)):
            ax2.text(value + 1, bar.get_y() + bar.get_height()/2, 
                    f'{value:.1f}%', 
                    va='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        
        return fig
    
    def predict_and_visualize(self, image):
        """
        Función principal para Gradio: predice y visualiza
        
        Args:
            image: Imagen de entrada
            
        Returns:
            Tupla con (texto_resultado, gráfico)
        """
        if image is None:
            return "Por favor, carga una imagen.", None
        
        # Predecir
        results = self.predict(image)
        
        if 'error' in results:
            return results['error'], None
        
        # Crear texto de resultado
        result_text = f"""
        ## 🔬 Resultado del Diagnóstico
        
        ### Clasificación: **{results['predicted_name']}**
        
        **Confianza:** {results['confidence']:.2f}%
        
        **Severidad:** {results['severity']}
        
        **Descripción:** {results['description']}
        
        ---
        
        ⚠️ **IMPORTANTE:** Esta es una herramienta de apoyo diagnóstico. 
        Siempre consulte con un dermatólogo profesional para un diagnóstico definitivo.
        """
        
        # Crear visualización
        fig = self.create_prediction_visualization(image, results)
        
        return result_text, fig
    
    def create_interface(self):
        """
        Crea la interfaz Gradio
        
        Returns:
            interface: Interfaz Gradio
        """
        # Tema personalizado
        theme = gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="cyan",
        )
        
        # Crear interfaz
        with gr.Blocks(theme=theme, title="Clasificador de Cáncer de Piel") as interface:
            
            gr.Markdown("""
            # 🏥 Sistema de Clasificación de Lesiones de Piel
            ## Basado en Deep Learning con Soft-Attention
            
            Este sistema utiliza un modelo de Inception ResNet V2 con mecanismo de Soft-Attention
            entrenado en el dataset HAM10000 para clasificar lesiones de piel en 7 categorías.
            
            ### 📋 Instrucciones:
            1. Carga una imagen de una lesión de piel
            2. Haz clic en "Clasificar"
            3. Revisa los resultados y probabilidades
            
            ---
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    # Input
                    image_input = gr.Image(
                        label="Cargar Imagen de Lesión",
                        type="pil",
                        height=400,
                        sources=["upload", "clipboard"]
                    )
                    
                    classify_btn = gr.Button(
                        "🔍 Clasificar Lesión",
                        variant="primary",
                        size="lg"
                    )
                    
                    gr.Markdown("""
                    ### 💡 Consejos:
                    - Use imágenes claras y bien iluminadas
                    - La lesión debe ser visible
                    - Evite imágenes borrosas
                    """)
                
                with gr.Column(scale=2):
                    # Outputs
                    result_text = gr.Markdown(label="Resultado")
                    
                    with gr.Tabs():
                        with gr.Tab("📊 Visualización"):
                            plot_output = gr.Plot(label="Análisis de Probabilidades")
        
            
            # Conectar eventos
            classify_btn.click(
                fn=self.predict_and_visualize,
                inputs=[image_input],
                outputs=[result_text, plot_output]
            )
            
            gr.Markdown("""
            ---
            ### ℹ️ Información sobre las Clases:
            
            - **Melanoma (mel)**: Tipo más peligroso de cáncer de piel
            - **Carcinoma Basocelular (bcc)**: Cáncer de piel común, generalmente tratable
            - **Queratosis Actínica (akiec)**: Lesión precancerosa
            - **Queratosis Benigna (bkl)**: Lesión benigna común
            - **Nevo Melanocítico (nv)**: Lunar común, generalmente benigno
            - **Dermatofibroma (df)**: Nódulo benigno
            - **Lesión Vascular (vasc)**: Relacionada con vasos sanguíneos
            
            ---
            
            **⚕️ Descargo de Responsabilidad:** Este sistema es solo para fines educativos y de investigación.
            No reemplaza el diagnóstico médico profesional. Siempre consulte con un dermatólogo certificado.
            
            **📚 Basado en:** [Soft-Attention Improves Skin Cancer Classification Performance](https://arxiv.org/abs/2105.03358)
            """)
        
        return interface
    
    def launch(self, share=False, server_port=7860):
        """
        Lanza la interfaz Gradio
        
        Args:
            share: Si crear un link público
            server_port: Puerto del servidor
        """
        interface = self.create_interface()
        
        print("\n" + "="*60)
        print("🚀 LANZANDO INTERFAZ DE PREDICCIÓN")
        print("="*60)
        print(f"Puerto: {server_port}")
        print(f"Compartir: {'Sí' if share else 'No'}")
        print("="*60)
        
        interface.launch(
            share=share,
            server_port=server_port,
            server_name="0.0.0.0"
        )


def create_demo_interface(model_path=None):
    """
    Crea una interfaz de demostración
    
    Args:
        model_path: Ruta al modelo (opcional)
    """
    if model_path is None or not os.path.exists(model_path):
        print("⚠️ Modelo no encontrado. Usando modo demo.")
        
        # Crear interfaz de demostración sin modelo
        def demo_predict(image):
            if image is None:
                return "Por favor, carga una imagen.", None, {}
            
            result_text = """
            ## 🔬 Modo Demostración
            
            ⚠️ El modelo aún no ha sido entrenado.
            
            Para usar esta interfaz:
            1. Ejecuta `python main.py --train` para entrenar el modelo
            2. Luego ejecuta `python main.py --predict` para usar la interfaz
            
            ---
            """
            
            return result_text, None, {}
        
        interface = gr.Interface(
            fn=demo_predict,
            inputs=gr.Image(label="Cargar Imagen", type="pil", sources=["upload", "clipboard"]),
            outputs=[
                gr.Markdown(label="Resultado"),
                gr.Plot(label="Visualización"),
                gr.JSON(label="Probabilidades")
            ],
            title="🏥 Clasificador de Cáncer de Piel (Demo)",
            description="Modo demostración - Entrena el modelo primero"
        )
        
        interface.launch(share=False)
    else:
        # Crear interfaz real
        predictor = SkinCancerPredictor(model_path)
        predictor.launch(share=False)


if __name__ == "__main__":
    print("=" * 60)
    print("⚠️  ADVERTENCIA: No ejecutes este script directamente")
    print("=" * 60)
    print("\n❌ Error: Este script no puede ejecutarse directamente")
    print("   debido a problemas de inicialización de TensorFlow en Windows.\n")
    print("✅ SOLUCIÓN: Usa 'main.py' como punto de entrada:\n")
    print("   Para lanzar solo la interfaz de predicción:")
    print("   > python scripts/main.py --predict --model-path models/irv2_final_best.h5\n")
    print("   Para lanzar el sistema completo (predicción + chatbot):")
    print("   > python scripts/main.py --launch-all --model-path models/irv2_final_best.h5\n")
    print("=" * 60)
    sys.exit(1)

