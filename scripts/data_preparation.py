"""
Módulo de Preparación de Datos HAM10000
Prepara el dataset HAM10000 para entrenamiento con mecanismo de atención
"""

import pandas as pd
import numpy as np
import os
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from glob import glob
import shutil
from PIL import Image

class HAM10000DataPreparation:
    """
    Clase para preparar el dataset HAM10000 para clasificación de cáncer de piel
    """
    
    def __init__(self, metadata_path, images_dir_1, images_dir_2, output_dir='HAM10000_prepared'):
        """
        Inicializa el preparador de datos
        
        Args:
            metadata_path: Ruta al archivo HAM10000_metadata.csv
            images_dir_1: Ruta a HAM10000_images_part_1
            images_dir_2: Ruta a HAM10000_images_part_2
            output_dir: Directorio de salida para datos preparados
        """
        self.metadata_path = metadata_path
        self.images_dir_1 = images_dir_1
        self.images_dir_2 = images_dir_2
        self.output_dir = output_dir
        self.data_pd = None
        self.train_df = None
        self.test_df = None
        
        # Mapeo de clases
        self.lesion_type_dict = {
            'nv': 'Melanocytic nevi',
            'mel': 'Melanoma',
            'bkl': 'Benign keratosis',
            'bcc': 'Basal cell carcinoma',
            'akiec': 'Actinic keratoses',
            'vasc': 'Vascular lesions',
            'df': 'Dermatofibroma'
        }
        
        print("✓ Inicializado preparador de datos HAM10000")
    
    def load_metadata(self):
        """Carga y procesa el archivo de metadatos"""
        print("\n📊 Cargando metadatos...")
        self.data_pd = pd.read_csv(self.metadata_path)
        
        # Agregar columna de nombre completo de lesión
        self.data_pd['lesion_type'] = self.data_pd['dx'].map(self.lesion_type_dict)
        
        print(f"✓ Metadatos cargados: {len(self.data_pd)} imágenes")
        print(f"\nDistribución de clases:")
        print(self.data_pd['dx'].value_counts())
        
        return self.data_pd
    
    def remove_duplicates(self):
        """
        Identifica y maneja imágenes duplicadas basándose en lesion_id
        Para evitar data leakage entre train y test
        """
        print("\n🔍 Identificando duplicados...")
        
        # Contar imágenes por lesion_id
        df_count = self.data_pd.groupby('lesion_id').count()
        df_count = df_count[df_count['dx'] == 1]
        df_count.reset_index(inplace=True)
        
        # Marcar duplicados
        def is_duplicate(x):
            unique = set(df_count['lesion_id'])
            return 'no' if x in unique else 'duplicates'
        
        self.data_pd['is_duplicate'] = self.data_pd['lesion_id'].apply(is_duplicate)
        
        duplicates_count = len(self.data_pd[self.data_pd['is_duplicate'] == 'duplicates'])
        print(f"✓ Duplicados identificados: {duplicates_count}")
        
        return self.data_pd
    
    def split_data(self, test_size=0.15, val_size=0.15, random_state=42):
        """
        Divide los datos en train, validation y test
        
        Args:
            test_size: Proporción para test
            val_size: Proporción para validación (del conjunto de entrenamiento)
            random_state: Semilla para reproducibilidad
        """
        print(f"\n✂️ Dividiendo datos (test={test_size}, val={val_size})...")
        
        # Usar solo imágenes no duplicadas para el split
        df_no_duplicates = self.data_pd[self.data_pd['is_duplicate'] == 'no']
        
        # Split train/test
        train_val, test = train_test_split(
            df_no_duplicates, 
            test_size=test_size, 
            stratify=df_no_duplicates['dx'],
            random_state=random_state
        )
        
        # Split train/validation
        train, val = train_test_split(
            train_val,
            test_size=val_size,
            stratify=train_val['dx'],
            random_state=random_state
        )
        
        # Marcar en el dataframe original
        def identify_split(x):
            if x in set(test['image_id']):
                return 'test'
            elif x in set(val['image_id']):
                return 'val'
            else:
                return 'train'
        
        self.data_pd['split'] = self.data_pd['image_id'].apply(identify_split)
        
        self.train_df = self.data_pd[self.data_pd['split'] == 'train']
        self.val_df = self.data_pd[self.data_pd['split'] == 'val']
        self.test_df = self.data_pd[self.data_pd['split'] == 'test']
        
        print(f"✓ Train: {len(self.train_df)} imágenes")
        print(f"✓ Validation: {len(self.val_df)} imágenes")
        print(f"✓ Test: {len(self.test_df)} imágenes")
        
        return self.train_df, self.val_df, self.test_df
    
    def organize_images(self, image_size=(224, 224)):
        """
        Organiza las imágenes en carpetas por clase y split
        
        Args:
            image_size: Tamaño al que redimensionar las imágenes
        """
        print(f"\n📁 Organizando imágenes en carpetas (tamaño: {image_size})...")
        
        # Crear estructura de directorios
        for split in ['train', 'val', 'test']:
            for lesion_class in self.data_pd['dx'].unique():
                class_dir = os.path.join(self.output_dir, split, lesion_class)
                os.makedirs(class_dir, exist_ok=True)
        
        # Copiar y redimensionar imágenes
        processed = 0
        total = len(self.data_pd)
        
        for idx, row in self.data_pd.iterrows():
            image_id = row['image_id']
            lesion_class = row['dx']
            split = row['split']
            
            # Buscar imagen en ambos directorios
            img_path_1 = os.path.join(self.images_dir_1, f"{image_id}.jpg")
            img_path_2 = os.path.join(self.images_dir_2, f"{image_id}.jpg")
            
            if os.path.exists(img_path_1):
                img_path = img_path_1
            elif os.path.exists(img_path_2):
                img_path = img_path_2
            else:
                print(f"⚠️ Imagen no encontrada: {image_id}")
                continue
            
            # Cargar, redimensionar y guardar
            try:
                img = Image.open(img_path)
                img = img.resize(image_size, Image.LANCZOS)
                
                output_path = os.path.join(
                    self.output_dir, split, lesion_class, f"{image_id}.jpg"
                )
                img.save(output_path, 'JPEG', quality=95)
                
                processed += 1
                if processed % 1000 == 0:
                    print(f"  Procesadas: {processed}/{total}")
                    
            except Exception as e:
                print(f"⚠️ Error procesando {image_id}: {e}")
        
        print(f"✓ Imágenes organizadas: {processed}/{total}")
    
    def create_data_generators(self, batch_size=32, image_size=(224, 224)):
        """
        Crea generadores de datos con data augmentation
        
        Args:
            batch_size: Tamaño del batch
            image_size: Tamaño de las imágenes
            
        Returns:
            train_gen, val_gen, test_gen: Generadores de datos
        """
        print(f"\n🔄 Creando generadores de datos (batch_size={batch_size})...")
        
        # Data augmentation para entrenamiento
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
        
        # Solo rescaling para validación y test
        val_test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Crear generadores
        train_gen = train_datagen.flow_from_directory(
            os.path.join(self.output_dir, 'train'),
            target_size=image_size,
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=True
        )
        
        val_gen = val_test_datagen.flow_from_directory(
            os.path.join(self.output_dir, 'val'),
            target_size=image_size,
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        test_gen = val_test_datagen.flow_from_directory(
            os.path.join(self.output_dir, 'test'),
            target_size=image_size,
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        print(f"✓ Generadores creados:")
        print(f"  - Train: {train_gen.samples} imágenes, {len(train_gen.class_indices)} clases")
        print(f"  - Val: {val_gen.samples} imágenes")
        print(f"  - Test: {test_gen.samples} imágenes")
        print(f"  - Clases: {train_gen.class_indices}")
        
        return train_gen, val_gen, test_gen
    
    def prepare_all(self, image_size=(224, 224), batch_size=32):
        """
        Ejecuta todo el pipeline de preparación de datos
        
        Args:
            image_size: Tamaño de las imágenes
            batch_size: Tamaño del batch
            
        Returns:
            train_gen, val_gen, test_gen, class_indices
        """
        print("="*60)
        print("🚀 INICIANDO PREPARACIÓN DE DATOS HAM10000")
        print("="*60)
        
        # Pipeline completo
        self.load_metadata()
        self.remove_duplicates()
        self.split_data()
        self.organize_images(image_size=image_size)
        train_gen, val_gen, test_gen = self.create_data_generators(
            batch_size=batch_size, 
            image_size=image_size
        )
        
        print("\n" + "="*60)
        print("✅ PREPARACIÓN DE DATOS COMPLETADA")
        print("="*60)
        
        return train_gen, val_gen, test_gen, train_gen.class_indices
    
    def get_class_weights(self):
        """
        Calcula pesos de clase para balancear el entrenamiento
        
        Returns:
            dict: Diccionario de pesos por clase
        """
        from sklearn.utils.class_weight import compute_class_weight
        
        class_counts = self.train_df['dx'].value_counts()
        classes = sorted(class_counts.index.tolist())
        
        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=np.array(classes),
            y=self.train_df['dx']
        )
        
        class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}
        
        print("\n⚖️ Pesos de clase calculados:")
        for i, (cls, weight) in enumerate(zip(classes, class_weights)):
            print(f"  {cls} ({self.lesion_type_dict[cls]}): {weight:.2f}")
        
        return class_weight_dict


if __name__ == "__main__":
    # Ejemplo de uso
    prep = HAM10000DataPreparation(
        metadata_path="HAM10000_metadata.csv",
        images_dir_1="HAM10000_images_part_1",
        images_dir_2="HAM10000_images_part_2",
        output_dir="HAM10000_prepared"
    )
    
    train_gen, val_gen, test_gen, class_indices = prep.prepare_all(
        image_size=(224, 224),
        batch_size=32
    )
    
    class_weights = prep.get_class_weights()
    
    print("\n✅ Datos listos para entrenamiento!")

