"""
Script de Fine-Tuning Rápido
Entrena solo las últimas capas del modelo para mejorar la precisión
sin necesidad de reentrenar todo el modelo (1-2 horas vs 27 horas)
"""

import os
import sys
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from attention_model import AttentionSkinCancerModel, SoftAttention
import json

# Directorio base
BASE_DIR = Path(__file__).parent.parent

def quick_finetune(model_path, epochs=10, learning_rate=0.0001, batch_size=32):
    """
    Fine-tuning rápido: entrena solo las últimas capas
    
    Args:
        model_path: Ruta al modelo pre-entrenado
        epochs: Número de épocas (10-15 es suficiente)
        learning_rate: Learning rate muy bajo para fine-tuning
        batch_size: Tamaño de batch
    """
    print("="*60)
    print("🚀 FINE-TUNING RÁPIDO")
    print("="*60)
    print(f"📁 Modelo: {model_path}")
    print(f"⏱️  Épocas: {epochs} (solo últimas capas)")
    print(f"📊 Learning Rate: {learning_rate}")
    print("="*60)
    
    # Cargar información de datos
    data_dir = BASE_DIR / 'data' / 'processed' / 'HAM10000_prepared'
    info_path = data_dir / 'data_info.json'
    
    with open(info_path, 'r') as f:
        data_info = json.load(f)
    
    image_size = 224
    
    # Definir CustomScaleLayer
    class CustomScaleLayer(keras.layers.Layer):
        """Capa personalizada para escalado (compatibilidad con modelos guardados)"""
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
    
    # Cargar modelo
    print("\n📥 Cargando modelo...")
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
        # Reconstruir modelo
        model_builder = AttentionSkinCancerModel(
            num_classes=7,
            input_shape=(image_size, image_size, 3),
            attention_module='sa',
            grid_size=12
        )
        model = model_builder.build_model(freeze_base=False, dropout_rate=0.5)
        # Forzar construcción
        dummy_input = tf.zeros((1, image_size, image_size, 3))
        _ = model(dummy_input, training=False)
        # Cargar pesos
        model.load_weights(str(model_path), by_name=True, skip_mismatch=True)
    
    # CONGELAR todas las capas excepto las últimas
    print("\n🔒 Congelando capas base...")
    for layer in model.layers:
        layer.trainable = False
    
    # Descongelar solo las últimas capas (SoftAttention + Dense)
    layers_to_train = []
    for layer in model.layers:
        if 'soft_attention' in layer.name.lower():
            layer.trainable = True
            layers_to_train.append(layer.name)
        elif 'fc' in layer.name or 'dense' in layer.name.lower():
            layer.trainable = True
            layers_to_train.append(layer.name)
        elif 'bn' in layer.name or 'batch' in layer.name.lower():
            layer.trainable = True
            layers_to_train.append(layer.name)
        elif 'dropout' in layer.name.lower():
            layer.trainable = True
            layers_to_train.append(layer.name)
        elif 'output' in layer.name.lower():
            layer.trainable = True
            layers_to_train.append(layer.name)
    
    print(f"✓ Capas entrenables: {len(layers_to_train)}")
    print(f"  {', '.join(layers_to_train[:5])}...")
    
    # Compilar con learning rate muy bajo
    print(f"\n⚙️ Compilando con LR={learning_rate}...")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            keras.metrics.AUC(name='auc'),
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall')
        ]
    )
    
    # Data augmentation más agresiva para fine-tuning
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
    
    # Generadores
    train_dir = data_dir / 'train'
    val_dir = data_dir / 'val'
    
    train_gen = train_datagen.flow_from_directory(
        str(train_dir),
        target_size=(image_size, image_size),
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )
    
    val_gen = val_datagen.flow_from_directory(
        str(val_dir),
        target_size=(image_size, image_size),
        batch_size=batch_size,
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
    print(f"\n🏋️ Entrenando {epochs} épocas (solo últimas capas)...")
    print("⏱️  Tiempo estimado: 1-2 horas\n")
    
    history = model.fit(
        train_gen,
        epochs=epochs,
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
    
    return model, history


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Fine-tuning rápido del modelo')
    parser.add_argument('--model-path', type=str, 
                       default='models/irv2_final_best.h5',
                       help='Ruta al modelo pre-entrenado')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Número de épocas (default: 10)')
    parser.add_argument('--learning-rate', type=float, default=0.0001,
                       help='Learning rate (default: 0.0001)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Tamaño de batch (default: 32)')
    
    args = parser.parse_args()
    
    model_path = BASE_DIR / args.model_path
    if not model_path.exists():
        print(f"❌ Error: No se encuentra el modelo: {model_path}")
        sys.exit(1)
    
    quick_finetune(
        str(model_path),
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size
    )

