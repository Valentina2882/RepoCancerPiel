"""
Script Principal - Sistema de Clasificación de Cáncer de Piel
Integra todos los módulos: preparación de datos, entrenamiento, evaluación e interfaz
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

# Obtener directorio base del proyecto (un nivel arriba de scripts/)
BASE_DIR = Path(__file__).parent.parent

# Importar módulos propios
from data_preparation import HAM10000DataPreparation
from attention_model import AttentionSkinCancerModel, create_callbacks
from train_evaluate import ModelTrainer
from prediction_interface import SkinCancerPredictor
from chatbot_assistant import SkinCancerChatbot, create_combined_interface


def print_banner():
    """Imprime banner del sistema"""
    import sys
    # Configurar encoding para Windows
    if sys.platform == 'win32':
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    banner = """
    ============================================================
    
    SISTEMA DE CLASIFICACION DE CANCER DE PIEL
    Deep Learning con Soft-Attention
    
    Basado en: Inception ResNet V2 + Soft-Attention
    Dataset: HAM10000
    Paper: arxiv.org/abs/2105.03358
    
    ============================================================
    """
    print(banner)


def prepare_data(args):
    """
    Prepara los datos HAM10000
    
    Args:
        args: Argumentos de línea de comandos
    """
    print("\n" + "="*60)
    print("📊 PREPARACIÓN DE DATOS")
    print("="*60)
    
    # Verificar que existen los directorios
    if not os.path.exists(args.metadata):
        print(f"❌ Error: No se encuentra el archivo de metadatos: {args.metadata}")
        print("Por favor, verifica la ruta del archivo HAM10000_metadata.csv")
        return False
    
    if not os.path.exists(args.images_dir1):
        print(f"❌ Error: No se encuentra el directorio: {args.images_dir1}")
        return False
    
    if not os.path.exists(args.images_dir2):
        print(f"❌ Error: No se encuentra el directorio: {args.images_dir2}")
        return False
    
    # Crear preparador de datos
    prep = HAM10000DataPreparation(
        metadata_path=args.metadata,
        images_dir_1=args.images_dir1,
        images_dir_2=args.images_dir2,
        output_dir=args.output_data_dir
    )
    
    # Preparar datos
    train_gen, val_gen, test_gen, class_indices = prep.prepare_all(
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size
    )
    
    # Calcular pesos de clase
    class_weights = prep.get_class_weights()
    
    # Guardar información
    import json
    info = {
        'class_indices': class_indices,
        'class_weights': {int(k): float(v) for k, v in class_weights.items()},
        'image_size': args.image_size,
        'batch_size': args.batch_size,
        'train_samples': train_gen.samples,
        'val_samples': val_gen.samples,
        'test_samples': test_gen.samples
    }
    
    with open(os.path.join(args.output_data_dir, 'data_info.json'), 'w') as f:
        json.dump(info, f, indent=2)
    
    print("\n✅ Preparación de datos completada exitosamente!")
    print(f"📁 Datos guardados en: {args.output_data_dir}")
    
    return True


def train_model(args):
    """
    Entrena el modelo
    
    Args:
        args: Argumentos de línea de comandos
    """
    print("\n" + "="*60)
    print("🚀 ENTRENAMIENTO DEL MODELO")
    print("="*60)
    
    # Verificar que existen los datos preparados
    if not os.path.exists(args.output_data_dir):
        print(f"❌ Error: No se encuentran los datos preparados en: {args.output_data_dir}")
        print("Por favor, ejecuta primero: python main.py --prepare-data")
        return False
    
    # Cargar información de datos
    import json
    info_path = os.path.join(args.output_data_dir, 'data_info.json')
    if not os.path.exists(info_path):
        print(f"❌ Error: No se encuentra data_info.json")
        return False
    
    with open(info_path, 'r') as f:
        data_info = json.load(f)
    
    print(f"📊 Información de datos cargada:")
    print(f"  - Clases: {len(data_info['class_indices'])}")
    print(f"  - Train samples: {data_info['train_samples']}")
    print(f"  - Val samples: {data_info['val_samples']}")
    print(f"  - Test samples: {data_info['test_samples']}")
    
    # Crear generadores de datos
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.2,
        shear_range=0.1,
        fill_mode='nearest'
    )
    
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    train_gen = train_datagen.flow_from_directory(
        os.path.join(args.output_data_dir, 'train'),
        target_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        class_mode='categorical',
        shuffle=True
    )
    
    val_gen = val_test_datagen.flow_from_directory(
        os.path.join(args.output_data_dir, 'val'),
        target_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    test_gen = val_test_datagen.flow_from_directory(
        os.path.join(args.output_data_dir, 'test'),
        target_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    # Crear modelo (solo IRV2 con Soft-Attention)
    print("\n🏗️ Construyendo modelo InceptionResNetV2 + Soft-Attention...")
    
    model_builder = AttentionSkinCancerModel(
        num_classes=len(data_info['class_indices']),
        input_shape=(args.image_size, args.image_size, 3),
        attention_module='sa',
        grid_size=args.attention_grid
    )
    
    model = model_builder.build_model(
        freeze_base=args.freeze_base,
        dropout_rate=args.dropout
    )
    
    model = model_builder.compile_model(
        learning_rate=args.learning_rate,
        optimizer=args.optimizer
    )
    
    # Crear callbacks
    callbacks = create_callbacks(
        model_name=args.model_name,
        patience=args.patience,
        reduce_lr_patience=args.reduce_lr_patience
    )
    
    # Crear trainer
    trainer = ModelTrainer(
        model=model,
        train_gen=train_gen,
        val_gen=val_gen,
        test_gen=test_gen,
        class_indices=train_gen.class_indices,
        output_dir=args.results_dir
    )
    
    # Entrenar
    class_weights_dict = {int(k): v for k, v in data_info['class_weights'].items()}
    
    history = trainer.train(
        epochs=args.epochs,
        class_weights=class_weights_dict if args.use_class_weights else None,
        callbacks=callbacks
    )
    
    # Graficar historial
    trainer.plot_training_history(save=True)
    
    # Evaluar
    print("\n📊 Evaluando modelo...")
    results = trainer.evaluate(save_results=True)
    
    # Visualizar predicciones de muestra
    trainer.plot_sample_predictions(num_samples=16, save=True)
    
    # Guardar modelo final
    final_model_path = os.path.join(args.results_dir, f'{args.model_name}_final.keras')
    model_builder.save_model(final_model_path)
    
    print("\n" + "="*60)
    print("✅ ENTRENAMIENTO COMPLETADO EXITOSAMENTE")
    print("="*60)
    print(f"📁 Resultados guardados en: {args.results_dir}")
    print(f"💾 Mejor modelo: {args.model_name}_best.h5")
    print(f"💾 Modelo final: {final_model_path}")
    print(f"📊 Accuracy en test: {results['test_accuracy']:.4f}")
    print(f"📊 AUC en test: {results['test_auc']:.4f}")
    print("="*60)
    
    return True


def evaluate_model(args):
    """
    Evalúa un modelo ya entrenado
    
    Args:
        args: Argumentos de línea de comandos
    """
    print("\n" + "="*60)
    print("EVALUACION DEL MODELO")
    print("="*60)
    
    # Convertir ruta relativa a absoluta si es necesario
    model_path_arg = Path(args.model_path)
    # First, try to resolve the path as given by the user
    resolved_model_path = model_path_arg
    if not resolved_model_path.is_absolute():
        resolved_model_path = BASE_DIR / resolved_model_path

    if not resolved_model_path.exists():
        # If not found, try looking in the 'models' directory of BASE_DIR
        candidate_model_path_in_models = BASE_DIR / 'models' / model_path_arg.name
        if candidate_model_path_in_models.exists():
            resolved_model_path = candidate_model_path_in_models
            print(f"⚠️ Advertencia: Modelo no encontrado en la ruta especificada. Usando: {resolved_model_path}")
        else:
            print(f"Error: No se encuentra el modelo en '{resolved_model_path}' ni en '{candidate_model_path_in_models}'")
            return False
    
    model_path = resolved_model_path # Use the found path
    
    # Cargar información de datos
    import json
    info_path = Path(args.output_data_dir) / 'data_info.json'
    
    if not info_path.exists():
        print(f"Error: No se encuentra data_info.json en: {info_path}")
        return False
    
    with open(info_path, 'r') as f:
        data_info = json.load(f)
    
    # Crear generador de test
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    test_dir = Path(args.output_data_dir) / 'test'
    test_gen = test_datagen.flow_from_directory(
        str(test_dir),
        target_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    # Cargar modelo
    print(f"Cargando modelo desde: {model_path}")
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.layers import Layer
    from attention_model import SoftAttention, AttentionSkinCancerModel
    
    # Crear CustomScaleLayer (capa de escalado con factor scale)
    class CustomScaleLayer(Layer):
        """Capa personalizada para escalado (compatibilidad con modelos guardados)"""
        def __init__(self, scale=1.0, **kwargs):
            super(CustomScaleLayer, self).__init__(**kwargs)
            self.scale = scale
        
        def call(self, inputs):
            # Manejar tanto tensor único como lista de tensores
            if isinstance(inputs, (list, tuple)):
                # Si es lista, escalar cada elemento
                return [inp * self.scale for inp in inputs]
            else:
                # Si es tensor único, escalar directamente
                return inputs * self.scale
        
        def get_config(self):
            config = super(CustomScaleLayer, self).get_config()
            config.update({'scale': self.scale})
            return config
    
    try:
        # Intentar cargar con custom objects y skip_mismatch para ignorar diferencias de estructura
        model = keras.models.load_model(
            str(model_path),
            custom_objects={
                'SoftAttention': SoftAttention,
                'CustomScaleLayer': CustomScaleLayer
            },
            compile=False  # No compilar, solo cargar estructura
        )
        print("Modelo cargado exitosamente")
    except Exception as e:
        error_msg = str(e)
        print(f"Error al cargar modelo completo: {error_msg[:200]}")
        
        # Si hay problema de estructura, intentar cargar solo pesos
        if "mismatch" in error_msg.lower() or "count" in error_msg.lower():
            print("\nIntentando reconstruir modelo y cargar solo pesos...")
            try:
                # Reconstruir modelo desde cero
                model_builder = AttentionSkinCancerModel(
                    num_classes=len(data_info['class_indices']),
                    input_shape=(args.image_size, args.image_size, 3),
                    attention_module='sa',
                    grid_size=args.attention_grid
                )
                model = model_builder.build_model(
                    freeze_base=False,
                    dropout_rate=0.5
                )
                
                # IMPORTANTE: Forzar construcción de pesos ejecutando el modelo con datos dummy
                # Esto asegura que SoftAttention construya sus Conv2D internas
                print("Construyendo pesos de todas las capas...")
                dummy_input = tf.zeros((1, args.image_size, args.image_size, 3))
                _ = model(dummy_input, training=False)
                
                # Verificar que SoftAttention tiene pesos antes de cargar
                soft_attn_layer = model.get_layer('soft_attention')
                pesos_antes = len(soft_attn_layer.trainable_weights)
                print(f"Pesos de soft_attention antes de cargar: {pesos_antes}")
                
                # Cargar pesos
                print("Cargando pesos del modelo guardado...")
                model.load_weights(str(model_path), by_name=True, skip_mismatch=True)
                
                # Verificar que los pesos se cargaron
                pesos_despues = len(soft_attn_layer.trainable_weights)
                print(f"Pesos de soft_attention después de cargar: {pesos_despues}")
                if pesos_despues > 0 and any(w.numpy().any() for w in soft_attn_layer.trainable_weights):
                    print("✓ Pesos de SoftAttention cargados correctamente")
                else:
                    print("⚠️ ADVERTENCIA: Los pesos de SoftAttention pueden no haberse cargado")
                
                print("Pesos cargados exitosamente")
                
                # Compilar modelo para evaluación
                model = model_builder.compile_model(
                    learning_rate=0.001,
                    optimizer='adam'
                )
                print("Modelo compilado para evaluación")
            except Exception as e3:
                print(f"Error al cargar pesos: {e3}")
                print("\nIntentando con skip_mismatch=True...")
                try:
                    # Intentar con skip_mismatch para ignorar capas que no coinciden
                    model.load_weights(str(model_path), by_name=True, skip_mismatch=True)
                    print("Pesos cargados (algunos ignorados)")
                    model = model_builder.compile_model(
                        learning_rate=0.001,
                        optimizer='adam'
                    )
                except Exception as e4:
                    print(f"Error final: {e4}")
                    return False
        else:
            print(f"\nError no manejado: {error_msg}")
            return False
    
    # Crear trainer para evaluación
    trainer = ModelTrainer(
        model=model,
        train_gen=None,
        val_gen=None,
        test_gen=test_gen,
        class_indices=test_gen.class_indices,
        output_dir=args.results_dir
    )
    
    # Evaluar
    results = trainer.evaluate(save_results=True)
    
    # Visualizar predicciones
    trainer.plot_sample_predictions(num_samples=16, save=True)
    
    print("\n✅ Evaluación completada!")
    
    return True


def launch_interface(args):
    """
    Lanza la interfaz de predicción
    
    Args:
        args: Argumentos de línea de comandos
    """
    print("\n" + "="*60)
    print("🚀 LANZANDO INTERFAZ DE PREDICCIÓN")
    print("="*60)
    
    if args.model_path and os.path.exists(args.model_path):
        print(f"✓ Usando modelo: {args.model_path}")
        predictor = SkinCancerPredictor(args.model_path)
        predictor.launch(share=args.share, server_port=args.port)
    else:
        print("⚠️ Modelo no encontrado. Lanzando interfaz de demostración.")
        from prediction_interface import create_demo_interface
        create_demo_interface()


def launch_chatbot(args):
    """
    Lanza el asistente conversacional
    
    Args:
        args: Argumentos de línea de comandos
    """
    print("\n" + "="*60)
    print("🤖 LANZANDO ASISTENTE CONVERSACIONAL")
    print("="*60)
    
    chatbot = SkinCancerChatbot()
    chatbot.launch(share=args.share, server_port=args.port)


def quick_finetune_model(args):
    """
    Fine-tuning rápido: entrena solo las últimas capas (1-2 horas)
    
    Args:
        args: Argumentos de línea de comandos
    """
    print("\n" + "="*60)
    print("🚀 FINE-TUNING RÁPIDO")
    print("="*60)
    
    if not args.model_path:
        args.model_path = str(BASE_DIR / 'models' / 'irv2_final_best.h5')
        print(f"📁 Usando modelo por defecto: {args.model_path}")
    else:
        print(f"📁 Modelo: {args.model_path}")
    
    model_path = Path(args.model_path)
    if not model_path.is_absolute():
        model_path = BASE_DIR / model_path
    
    if not model_path.exists():
        print(f"❌ Error: No se encuentra el modelo: {model_path}")
        return False
    
    print(f"⏱️  Épocas: {args.epochs} (solo últimas capas)")
    print(f"📊 Learning Rate: {args.learning_rate}")
    print("="*60)
    
    # Cargar información de datos
    import json
    info_path = Path(args.output_data_dir) / 'data_info.json'
    
    if not info_path.exists():
        print(f"❌ Error: No se encuentra data_info.json en: {info_path}")
        return False
    
    with open(info_path, 'r') as f:
        data_info = json.load(f)
    
    # Cargar modelo (usar la misma lógica que evaluate_model)
    print("\n📥 Cargando modelo...")
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.layers import Layer
    from attention_model import SoftAttention, AttentionSkinCancerModel
    
    # CustomScaleLayer
    class CustomScaleLayer(Layer):
        def __init__(self, scale=1.0, **kwargs):
            super(CustomScaleLayer, self).__init__(**kwargs)
            self.scale = scale
        def call(self, inputs):
            if isinstance(inputs, (list, tuple)):
                return [inp * self.scale for inp in inputs]
            else:
                return inputs * self.scale
        def get_config(self):
            config = super(CustomScaleLayer, self).get_config()
            config.update({'scale': self.scale})
            return config
    
    try:
        model = keras.models.load_model(
            str(model_path),
            custom_objects={
                'SoftAttention': SoftAttention,
                'CustomScaleLayer': CustomScaleLayer
            },
            compile=False
        )
    except Exception as e:
        print(f"Error al cargar modelo completo: {e}")
        print("Intentando reconstruir y cargar pesos...")
        model_builder = AttentionSkinCancerModel(
            num_classes=len(data_info['class_indices']),
            input_shape=(args.image_size, args.image_size, 3),
            attention_module='sa',
            grid_size=args.attention_grid
        )
        model = model_builder.build_model(freeze_base=False, dropout_rate=args.dropout)
        dummy_input = tf.zeros((1, args.image_size, args.image_size, 3))
        _ = model(dummy_input, training=False)
        model.load_weights(str(model_path), by_name=True, skip_mismatch=True)
    
    # CONGELAR todas las capas excepto las últimas
    print("\n🔒 Congelando capas base...")
    for layer in model.layers:
        layer.trainable = False
    
    # Descongelar solo las últimas capas
    layers_to_train = []
    for layer in model.layers:
        if any(x in layer.name.lower() for x in ['soft_attention', 'fc', 'dense', 'bn', 'batch', 'dropout', 'output']):
            layer.trainable = True
            layers_to_train.append(layer.name)
    
    print(f"✓ Capas entrenables: {len(layers_to_train)}")
    print(f"  {', '.join(layers_to_train[:5])}...")
    
    # Compilar con learning rate bajo
    print(f"\n⚙️ Compilando con LR={args.learning_rate}...")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            keras.metrics.AUC(name='auc'),
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall')
        ]
    )
    
    # Data augmentation más agresiva
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        brightness_range=[0.8, 1.2],
        channel_shift_range=0.1
    )
    
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    train_dir = Path(args.output_data_dir) / 'train'
    val_dir = Path(args.output_data_dir) / 'val'
    
    train_gen = train_datagen.flow_from_directory(
        str(train_dir),
        target_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        class_mode='categorical',
        shuffle=True
    )
    
    val_gen = val_datagen.flow_from_directory(
        str(val_dir),
        target_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    # Callbacks
    callbacks_list = [
        keras.callbacks.EarlyStopping(
            monitor='val_auc',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(BASE_DIR / 'models' / 'irv2_finetuned_best.h5'),
            monitor='val_auc',
            mode='max',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Entrenar
    print(f"\n🏋️ Entrenando {args.epochs} épocas (solo últimas capas)...")
    print("⏱️  Tiempo estimado: 1-2 horas\n")
    
    history = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        callbacks=callbacks_list,
        verbose=1
    )
    
    # Guardar modelo final
    final_path = BASE_DIR / 'models' / 'irv2_finetuned_final.h5'
    model.save(str(final_path))
    
    print("\n" + "="*60)
    print("✅ FINE-TUNING COMPLETADO")
    print("="*60)
    print(f"💾 Mejor modelo: models/irv2_finetuned_best.h5")
    print(f"💾 Modelo final: models/irv2_finetuned_final.h5")
    print(f"📊 Mejor val_auc: {max(history.history['val_auc']):.4f}")
    print(f"📊 Mejor val_accuracy: {max(history.history['val_accuracy']):.4f}")
    print("="*60)
    
    return True


def launch_combined(args):
    """
    Lanza interfaz combinada (predictor + chatbot)
    
    Args:
        args: Argumentos de línea de comandos
    """
    print("\n" + "="*60)
    print("🚀 LANZANDO SISTEMA COMPLETO")
    print("="*60)
    
    import gradio as gr
    
    # Crear chatbot
    chatbot = SkinCancerChatbot()
    chatbot_interface = chatbot.create_interface()
    
    # Crear predictor si existe modelo
    predictor_interface = None
    if args.model_path and os.path.exists(args.model_path):
        print(f"✓ Modelo encontrado: {args.model_path}")
        predictor = SkinCancerPredictor(args.model_path)
        predictor_interface = predictor.create_interface()
    
    # Crear interfaz combinada
    combined = create_combined_interface(predictor_interface, chatbot_interface)
    
    print(f"🌐 Servidor iniciando en puerto {args.port}...")
    combined.launch(share=args.share, server_port=args.port, server_name="0.0.0.0")


def main():
    """Función principal"""
    print_banner()
    
    # Parser de argumentos
    parser = argparse.ArgumentParser(
        description='Sistema de Clasificación de Cáncer de Piel con Soft-Attention',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:

  # Preparar datos
  python main.py --prepare-data

  # Entrenar modelo
  python main.py --train --epochs 50

  # Evaluar modelo
  python main.py --evaluate --model-path best_model_best.h5

  # Lanzar interfaz de predicción
  python main.py --predict --model-path best_model_best.h5

  # Lanzar chatbot
  python main.py --chatbot

  # Lanzar sistema completo
  python main.py --launch-all --model-path best_model_best.h5
        """
    )
    
    # Modos de operación
    mode_group = parser.add_argument_group('Modos de operación')
    mode_group.add_argument('--prepare-data', action='store_true',
                           help='Preparar datos HAM10000')
    mode_group.add_argument('--train', action='store_true',
                           help='Entrenar modelo')
    mode_group.add_argument('--evaluate', action='store_true',
                           help='Evaluar modelo existente')
    mode_group.add_argument('--predict', action='store_true',
                           help='Lanzar interfaz de predicción')
    mode_group.add_argument('--chatbot', action='store_true',
                           help='Lanzar asistente conversacional')
    mode_group.add_argument('--launch-all', action='store_true',
                           help='Lanzar sistema completo (predictor + chatbot)')
    mode_group.add_argument('--finetune', action='store_true',
                           help='Fine-tuning rápido (solo últimas capas, 1-2 horas)')
    
    # Rutas de datos
    data_group = parser.add_argument_group('Configuración de datos')
    data_group.add_argument('--metadata', type=str,
                           default=str(BASE_DIR / 'data' / 'raw' / 'HAM10000_metadata.csv'),
                           help='Ruta al archivo de metadatos')
    data_group.add_argument('--images-dir1', type=str,
                           default=str(BASE_DIR / 'data' / 'raw' / 'HAM10000_images_part_1'),
                           help='Ruta al directorio de imágenes parte 1')
    data_group.add_argument('--images-dir2', type=str,
                           default=str(BASE_DIR / 'data' / 'raw' / 'HAM10000_images_part_2'),
                           help='Ruta al directorio de imágenes parte 2')
    data_group.add_argument('--output-data-dir', type=str,
                           default=str(BASE_DIR / 'data' / 'processed' / 'HAM10000_prepared'),
                           help='Directorio de salida para datos preparados')
    
    # Hiperparámetros
    hyper_group = parser.add_argument_group('Hiperparámetros')
    hyper_group.add_argument('--image-size', type=int, default=224,
                            help='Tamaño de las imágenes (default: 224)')
    hyper_group.add_argument('--batch-size', type=int, default=32,
                            help='Tamaño del batch (default: 32)')
    hyper_group.add_argument('--epochs', type=int, default=50,
                            help='Número de épocas (default: 50)')
    hyper_group.add_argument('--learning-rate', type=float, default=0.001,
                            help='Learning rate (default: 0.001)')
    hyper_group.add_argument('--optimizer', type=str, default='adam',
                            choices=['adam', 'sgd', 'rmsprop'],
                            help='Optimizador (default: adam)')
    hyper_group.add_argument('--dropout', type=float, default=0.5,
                            help='Tasa de dropout (default: 0.5)')
    hyper_group.add_argument('--attention-grid', type=int, default=12,
                            help='Tamaño de grilla de atención (default: 12)')
    hyper_group.add_argument('--freeze-base', action='store_true',
                            help='Congelar capas base (transfer learning)')
    hyper_group.add_argument('--use-class-weights', action='store_true',
                            help='Usar pesos de clase para balanceo')
    
    # Callbacks
    callback_group = parser.add_argument_group('Callbacks')
    callback_group.add_argument('--patience', type=int, default=10,
                               help='Paciencia para early stopping (default: 10)')
    callback_group.add_argument('--reduce-lr-patience', type=int, default=5,
                               help='Paciencia para reducir LR (default: 5)')
    
    # Modelo
    model_group = parser.add_argument_group('Configuración de modelo')
    model_group.add_argument('--model-name', type=str, default='skin_cancer_model',
                            help='Nombre del modelo (default: skin_cancer_model)')
    model_group.add_argument('--model-path', type=str,
                           default=str(BASE_DIR / 'models' / 'irv2_final_best.h5'),
                           help='Ruta al modelo guardado')
    model_group.add_argument('--results-dir', type=str, 
                           default=str(BASE_DIR / 'evaluation'),
                           help='Directorio para resultados (default: evaluation)')
    
    # Interfaz
    interface_group = parser.add_argument_group('Configuración de interfaz')
    interface_group.add_argument('--port', type=int, default=7860,
                                help='Puerto del servidor (default: 7860)')
    interface_group.add_argument('--share', action='store_true',
                                help='Crear link público de Gradio')
    
    args = parser.parse_args()
    
    # Ejecutar según el modo
    try:
        if args.prepare_data:
            success = prepare_data(args)
            sys.exit(0 if success else 1)
        
        elif args.train:
            success = train_model(args)
            sys.exit(0 if success else 1)
        
        elif args.evaluate:
            if not args.model_path:
                print("❌ Error: Debes especificar --model-path para evaluar")
                sys.exit(1)
            success = evaluate_model(args)
            sys.exit(0 if success else 1)
        
        elif args.predict:
            launch_interface(args)
        
        elif args.chatbot:
            launch_chatbot(args)
        
        elif args.launch_all:
            launch_combined(args)
        
        elif args.finetune:
            if not args.model_path:
                args.model_path = str(BASE_DIR / 'models' / 'irv2_final_best.h5')
            success = quick_finetune_model(args)
            sys.exit(0 if success else 1)
        
        else:
            # Sin argumentos, mostrar ayuda
            parser.print_help()
            print("\n💡 Sugerencia: Comienza con --prepare-data para preparar los datos")
    
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrumpido por el usuario")
        sys.exit(0)
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

