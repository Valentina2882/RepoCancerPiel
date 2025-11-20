"""
Módulo de Modelo con Soft-Attention
Implementa Inception ResNet V2 con mecanismo de Soft-Attention
Basado en el paper: https://arxiv.org/abs/2105.03358
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as K
from tensorflow.keras.layers import (
    Layer, Dense, Conv2D, MaxPooling2D, GlobalAveragePooling2D,
    Flatten, Input, Activation, Multiply, BatchNormalization, Dropout,
    Reshape, Permute
)
from tensorflow.keras.models import Model
from tensorflow.keras.applications import InceptionResNetV2
import numpy as np


class SoftAttention(Layer):
    """
    Implementación de Soft-Attention Layer
    
    El mecanismo de atención aprende a enfocarse en las regiones más importantes
    de la imagen para la clasificación.
    """
    
    def __init__(self, ch, m, concat_with_x=False, aggregate=False, **kwargs):
        """
        Args:
            ch: Número de canales de entrada
            m: Factor de reducción de canales en la capa intermedia
            concat_with_x: Si concatenar la salida con la entrada original
            aggregate: Si agregar información espacial
        """
        self.channels = int(ch)
        self.multiheads = m
        self.aggregate_channels = aggregate
        self.concat_input_with_scaled = concat_with_x
        
        super(SoftAttention, self).__init__(**kwargs)
    
    def build(self, input_shape):
        """Construye las capas de la atención"""
        self.i_shape = input_shape
        
        # Usar Conv2D en lugar de pesos manuales para mejor compatibilidad
        if self.aggregate_channels == False:
            # Query convolution
            self.query_conv = Conv2D(
                filters=self.channels,
                kernel_size=(3, 3),
                padding='same',
                name='query_conv'
            )
            
            # Key convolution
            self.key_conv = Conv2D(
                filters=self.channels,
                kernel_size=(3, 3),
                padding='same',
                name='key_conv'
            )
        else:
            # Versión agregada - solo query
            self.query_conv = Conv2D(
                filters=self.channels,
                kernel_size=(3, 3),
                padding='same',
                name='query_conv'
            )
        
        super(SoftAttention, self).build(input_shape)
    
    def call(self, x):
        """Forward pass de la capa de atención"""
        if self.aggregate_channels == False:
            # Generar mapas de atención usando Conv2D
            temp_query = self.query_conv(x)
            temp_key = self.key_conv(x)
            
            # Calcular scores de atención
            attention_maps = tf.nn.sigmoid(temp_query + temp_key)
            
            if self.concat_input_with_scaled:
                # Concatenar con entrada original
                attention_output = tf.concat([x, x * attention_maps], axis=-1)
            else:
                # Solo aplicar atención
                attention_output = x * attention_maps
        else:
            # Versión agregada (la que se usa por defecto)
            temp_query = self.query_conv(x)
            attention_maps = tf.nn.sigmoid(temp_query)
            
            if self.concat_input_with_scaled:
                attention_output = tf.concat([x, x * attention_maps], axis=-1)
            else:
                attention_output = x * attention_maps
        
        return attention_output
    
    def compute_output_shape(self, input_shape):
        """Calcula la forma de salida"""
        if self.concat_input_with_scaled:
            return input_shape[0:-1] + (input_shape[-1] * 2,)
        else:
            return input_shape
    
    def get_config(self):
        """Configuración para serialización"""
        config = super(SoftAttention, self).get_config()
        config.update({
            'ch': self.channels,
            'm': self.multiheads,
            'concat_with_x': self.concat_input_with_scaled,
            'aggregate': self.aggregate_channels
        })
        return config


class AttentionSkinCancerModel:
    """
    Modelo de clasificación de cáncer de piel con Soft-Attention
    Basado en Inception ResNet V2
    """
    
    def __init__(self, num_classes=7, input_shape=(224, 224, 3), 
                 attention_module='sa', grid_size=12):
        """
        Args:
            num_classes: Número de clases a predecir
            input_shape: Forma de entrada de las imágenes
            attention_module: Tipo de módulo de atención ('sa' para soft-attention)
            grid_size: Tamaño de la grilla de atención (5, 12, etc.)
        """
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.attention_module = attention_module
        self.grid_size = grid_size
        self.model = None
        
        print(f"✓ Inicializado modelo con Soft-Attention (grid: {grid_size}x{grid_size})")
    
    def build_model(self, freeze_base=True, dropout_rate=0.5):
        """
        Construye el modelo completo con Soft-Attention
        
        Args:
            freeze_base: Si congelar las capas base de InceptionResNetV2
            dropout_rate: Tasa de dropout para regularización
            
        Returns:
            model: Modelo de Keras compilado
        """
        print("\n🏗️ Construyendo modelo Inception ResNet V2 + Soft-Attention...")
        
        # Input
        input_tensor = Input(shape=self.input_shape, name='input_image')
        
        # Base model: Inception ResNet V2
        base_model = InceptionResNetV2(
            include_top=False,
            weights='imagenet',
            input_tensor=input_tensor,
            input_shape=self.input_shape
        )
        
        # Congelar capas base si se especifica
        if freeze_base:
            for layer in base_model.layers:
                layer.trainable = False
            print("  ✓ Capas base congeladas (transfer learning)")
        else:
            print("  ✓ Capas base entrenables (fine-tuning)")
        
        # Obtener salida del base model
        x = base_model.output
        
        # Aplicar Soft-Attention
        if self.attention_module == 'sa':
            # Obtener número de canales
            channels = int(x.shape[-1])
            
            # Aplicar Soft-Attention
            x = SoftAttention(
                ch=channels,
                m=self.grid_size,
                concat_with_x=False,
                aggregate=True,
                name='soft_attention'
            )(x)
            
            print(f"  ✓ Soft-Attention agregado (canales: {channels}, grid: {self.grid_size})")
        
        # Global Average Pooling
        x = GlobalAveragePooling2D(name='global_avg_pool')(x)
        
        # Dense layers con regularización
        x = Dense(512, activation='relu', name='fc1')(x)
        x = BatchNormalization(name='bn1')(x)
        x = Dropout(dropout_rate, name='dropout1')(x)
        
        x = Dense(256, activation='relu', name='fc2')(x)
        x = BatchNormalization(name='bn2')(x)
        x = Dropout(dropout_rate / 2, name='dropout2')(x)
        
        # Output layer
        output = Dense(self.num_classes, activation='softmax', name='output')(x)
        
        # Crear modelo (nombre sin espacios para TensorFlow)
        self.model = Model(inputs=input_tensor, outputs=output, name='IRV2_SoftAttention')
        
        print(f"  ✓ Modelo construido con {self.model.count_params():,} parámetros")
        
        return self.model
    
    def compile_model(self, learning_rate=0.001, optimizer='adam'):
        """
        Compila el modelo con métricas y optimizador
        
        Args:
            learning_rate: Tasa de aprendizaje
            optimizer: Optimizador a usar ('adam', 'sgd', etc.)
        """
        print(f"\n⚙️ Compilando modelo (lr={learning_rate}, optimizer={optimizer})...")
        
        # Seleccionar optimizador
        if optimizer == 'adam':
            opt = keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer == 'sgd':
            opt = keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        elif optimizer == 'rmsprop':
            opt = keras.optimizers.RMSprop(learning_rate=learning_rate)
        else:
            opt = optimizer
        
        # Compilar
        self.model.compile(
            optimizer=opt,
            loss='categorical_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.AUC(name='auc'),
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall')
            ]
        )
        
        print("  ✓ Modelo compilado")
        
        return self.model
    
    def summary(self):
        """Muestra resumen del modelo"""
        if self.model is None:
            print("⚠️ Modelo no construido aún")
            return
        
        self.model.summary()
    
    def get_attention_model(self):
        """
        Crea un modelo para visualizar los mapas de atención
        
        Returns:
            attention_model: Modelo que devuelve los mapas de atención
        """
        if self.model is None:
            print("⚠️ Modelo no construido aún")
            return None
        
        # Buscar la capa de atención
        attention_layer = None
        for layer in self.model.layers:
            if 'soft_attention' in layer.name:
                attention_layer = layer
                break
        
        if attention_layer is None:
            print("⚠️ Capa de atención no encontrada")
            return None
        
        # Crear modelo que devuelve atención y predicción
        attention_model = Model(
            inputs=self.model.input,
            outputs=[
                attention_layer.output,
                self.model.output
            ]
        )
        
        print("✓ Modelo de visualización de atención creado")
        
        return attention_model
    
    def save_model(self, filepath):
        """Guarda el modelo"""
        if self.model is None:
            print("⚠️ Modelo no construido aún")
            return
        
        self.model.save(filepath)
        print(f"✓ Modelo guardado en: {filepath}")
    
    def load_model(self, filepath):
        """Carga un modelo guardado"""
        # Registrar custom objects
        custom_objects = {'SoftAttention': SoftAttention}
        self.model = keras.models.load_model(filepath, custom_objects=custom_objects)
        print(f"✓ Modelo cargado desde: {filepath}")
        
        return self.model


def create_callbacks(model_name='best_model', patience=10, reduce_lr_patience=5):
    """
    Crea callbacks para el entrenamiento
    
    Args:
        model_name: Nombre base para guardar el modelo
        patience: Paciencia para early stopping
        reduce_lr_patience: Paciencia para reducir learning rate
        
    Returns:
        list: Lista de callbacks
    """
    callbacks_list = [
        # Early Stopping
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Model Checkpoint
        keras.callbacks.ModelCheckpoint(
            filepath=f'{model_name}_best.h5',
            monitor='val_auc',
            mode='max',
            save_best_only=True,
            verbose=1
        ),
        
        # Reduce Learning Rate
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=reduce_lr_patience,
            min_lr=1e-7,
            verbose=1
        ),
        
        # TensorBoard
        keras.callbacks.TensorBoard(
            log_dir=f'./logs/{model_name}',
            histogram_freq=1,
            write_graph=True
        ),
        
        # CSV Logger
        keras.callbacks.CSVLogger(
            filename=f'{model_name}_training.csv',
            separator=',',
            append=False
        )
    ]
    
    print(f"✓ Callbacks configurados (patience={patience})")
    
    return callbacks_list


if __name__ == "__main__":
    # Ejemplo de uso
    print("="*60)
    print("🧠 MODELO DE CLASIFICACIÓN CON SOFT-ATTENTION")
    print("="*60)
    
    # Crear modelo
    model_builder = AttentionSkinCancerModel(
        num_classes=7,
        input_shape=(224, 224, 3),
        attention_module='sa',
        grid_size=12
    )
    
    # Construir y compilar
    model = model_builder.build_model(freeze_base=True, dropout_rate=0.5)
    model = model_builder.compile_model(learning_rate=0.001, optimizer='adam')
    
    # Mostrar resumen
    print("\n📋 Resumen del modelo:")
    model_builder.summary()
    
    print("\n✅ Modelo listo para entrenamiento!")

