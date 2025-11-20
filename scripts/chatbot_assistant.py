"""
Asistente Conversacional para Cáncer de Piel
Chatbot educativo e informativo sobre lesiones de piel
"""

import gradio as gr
import json
import os
import re
import unicodedata
from datetime import datetime


class SkinCancerChatbot:
    """
    Chatbot educativo sobre cáncer de piel y lesiones cutáneas
    """
    
    def __init__(self):
        """Inicializa el chatbot con base de conocimientos"""
        
        # Función de normalización de texto
        self.normalize_text = self._create_normalizer()
        
        # Base de conocimientos sobre lesiones de piel
        self.knowledge_base = {
            'lesiones': {
                'melanoma': {
                    'nombre': 'Melanoma',
                    'nombre_alternativo': ['Melanoma maligno', 'Cáncer de melanocitos'],
                    'descripcion': 'El melanoma es el tipo más peligroso de cáncer de piel. Se desarrolla en los melanocitos (células que producen melanina). Representa solo el 1% de los cánceres de piel pero causa la mayoría de las muertes. Puede aparecer en cualquier parte del cuerpo, incluso en áreas no expuestas al sol.',
                    'descripcion_detallada': 'El melanoma es un cáncer agresivo que puede diseminarse rápidamente a otros órganos si no se detecta temprano. Puede desarrollarse a partir de un lunar existente o aparecer como una nueva lesión. Hay cuatro tipos principales: melanoma de extensión superficial, melanoma nodular, melanoma lentigo maligno y melanoma acral lentiginoso.',
                    'sintomas': [
                        'Lunar que cambia de tamaño, forma o color',
                        'Bordes irregulares, borrosos o dentados',
                        'Asimetría (una mitad diferente a la otra)',
                        'Múltiples colores (marrón, negro, azul, rojo, blanco)',
                        'Diámetro mayor a 6mm (tamaño de un borrador de lápiz)',
                        'Evolución rápida en semanas o meses',
                        'Picazón, sangrado o formación de costras',
                        'Lesión nueva que parece diferente a otros lunares',
                        'Lunar que se eleva o tiene superficie irregular'
                    ],
                    'factores_riesgo': [
                        'Exposición excesiva a rayos UV (sol o camas bronceadoras)',
                        'Quemaduras solares severas, especialmente en la infancia',
                        'Antecedentes familiares de melanoma',
                        'Piel clara, cabello rubio o pelirrojo, ojos claros',
                        'Muchos lunares (más de 50)',
                        'Lunares atípicos o displásicos',
                        'Sistema inmune debilitado',
                        'Edad avanzada (aunque puede ocurrir a cualquier edad)',
                        'Xeroderma pigmentoso (enfermedad genética rara)',
                        'Antecedentes personales de melanoma previo'
                    ],
                    'tratamiento': 'El tratamiento depende del estadio: Estadio 0-1: Cirugía de extirpación. Estadio 2-3: Cirugía + biopsia de ganglio centinela + posible inmunoterapia adyuvante. Estadio 4: Inmunoterapia, terapia dirigida (BRAF/MEK), quimioterapia, radioterapia. Opciones incluyen: cirugía de Mohs, inmunoterapia (ipilimumab, pembrolizumab, nivolumab), terapia dirigida (vemurafenib, dabrafenib), radioterapia.',
                    'pronostico': 'El pronóstico depende del estadio al diagnóstico. Estadio 0-1: Tasa de supervivencia a 5 años >95%. Estadio 2: 60-80%. Estadio 3: 40-70%. Estadio 4: 10-20%. La detección temprana es crucial.',
                    'prevencion': 'Protección solar rigurosa (SPF 30+), evitar exposición al sol entre 10am-4pm, usar ropa protectora y sombreros, evitar camas bronceadoras completamente, autoexamen mensual de la piel, exámenes dermatológicos anuales, especialmente si hay factores de riesgo',
                    'estadisticas': 'El melanoma representa aproximadamente el 1% de todos los cánceres de piel pero causa más del 75% de las muertes por cáncer de piel. La incidencia está aumentando, especialmente en personas jóvenes. La tasa de supervivencia a 5 años es del 93% si se detecta temprano.',
                    'diagnostico': 'Dermatoscopia, biopsia (punch, excisional o incisional), análisis histopatológico, posiblemente pruebas genéticas (BRAF, NRAS), estadificación con pruebas de imagen si hay sospecha de metástasis'
                },
                'bcc': {
                    'nombre': 'Carcinoma Basocelular',
                    'nombre_alternativo': ['Carcinoma de células basales', 'BCC', 'Basalioma'],
                    'descripcion': 'El carcinoma basocelular es el tipo más común de cáncer de piel, representando aproximadamente el 80% de todos los casos. Crece lentamente y raramente se propaga (metastatiza) a otros órganos, pero puede ser localmente destructivo si no se trata.',
                    'descripcion_detallada': 'Se origina en las células basales de la epidermis. Aunque raramente es mortal, puede causar desfiguración significativa si crece en áreas sensibles como la cara. Hay varios subtipos: nodular, superficial, esclerótico, infiltrativo y pigmentado.',
                    'sintomas': [
                        'Protuberancia perlada o cerosa con bordes elevados',
                        'Lesión plana color carne, rosa o marrón',
                        'Llaga que sangra, forma costra y no sana en semanas',
                        'Cicatriz blanca, amarillenta o cerosa sin trauma previo',
                        'Lesión con vasos sanguíneos visibles (telangiectasias)',
                        'Área elevada con depresión central (úlcera)',
                        'Crecimiento lento pero persistente',
                        'Puede tener apariencia de "perla" translúcida',
                        'En ocasiones puede picar o sangrar fácilmente'
                    ],
                    'factores_riesgo': [
                        'Exposición crónica y acumulativa al sol',
                        'Quemaduras solares frecuentes',
                        'Piel clara, cabello rubio o pelirrojo',
                        'Edad avanzada (más común después de los 50 años)',
                        'Exposición a radiación (incluyendo radioterapia previa)',
                        'Exposición al arsénico',
                        'Sistema inmune debilitado',
                        'Antecedentes familiares de cáncer de piel',
                        'Síndrome de Gorlin (genético, raro)',
                        'Exposición a rayos X'
                    ],
                    'tratamiento': 'Cirugía de extirpación (método más común), cirugía de Mohs (para áreas sensibles o recurrentes), criocirugía (congelamiento con nitrógeno líquido), curetaje y electrodesecación, terapia fotodinámica, medicamentos tópicos (imiquimod, 5-fluorouracilo), radioterapia (para casos no quirúrgicos), láser',
                    'pronostico': 'Excelente. La tasa de curación es superior al 95% con tratamiento adecuado. Raramente metastatiza (<0.1% de casos), pero puede recurrir localmente si no se extirpa completamente.',
                    'prevencion': 'Protección solar diaria (SPF 30+), evitar exposición prolongada al sol, usar ropa protectora, sombreros y gafas de sol, evitar camas bronceadoras, exámenes dermatológicos regulares, autoexamen de la piel',
                    'estadisticas': 'Es el cáncer más común en humanos. Representa aproximadamente el 80% de todos los cánceres de piel no melanoma. Más de 3 millones de casos al año solo en EE.UU. Afecta más a hombres que a mujeres. La incidencia está aumentando.',
                    'diagnostico': 'Examen clínico, dermatoscopia, biopsia (punch o shave), análisis histopatológico para confirmar subtipo y márgenes'
                },
                'akiec': {
                    'nombre': 'Queratosis Actínica',
                    'nombre_alternativo': ['Queratosis solar', 'AK', 'Queratosis por radiación'],
                    'descripcion': 'Lesión precancerosa causada por exposición solar prolongada y acumulativa. Se considera una forma temprana de carcinoma de células escamosas. Aproximadamente el 5-10% de las queratosis actínicas pueden progresar a carcinoma invasivo si no se tratan.',
                    'descripcion_detallada': 'Son lesiones escamosas que aparecen en áreas expuestas al sol. Representan el crecimiento anormal de queratinocitos en la capa externa de la piel. Pueden ser individuales o múltiples (campo de cancerización).',
                    'sintomas': [
                        'Parche áspero, escamoso y seco',
                        'Color rosado, rojo, marrón o color carne',
                        'Textura similar a papel de lija al tacto',
                        'Puede picar, arder o ser sensible',
                        'Tamaño variable (milímetros a centímetros)',
                        'Bordes mal definidos',
                        'Puede tener costra o descamación',
                        'Más fácil de sentir que de ver',
                        'Puede sangrar si se rasca',
                        'Aparece típicamente en cara, cuero cabelludo, manos, brazos'
                    ],
                    'factores_riesgo': [
                        'Exposición solar acumulada a lo largo de la vida',
                        'Quemaduras solares frecuentes',
                        'Piel clara, cabello rubio o pelirrojo',
                        'Edad mayor a 40 años (más común en mayores de 60)',
                        'Sistema inmune debilitado (trasplantes, VIH, medicamentos inmunosupresores)',
                        'Exposición a radiación',
                        'Vivir en climas soleados o a gran altitud',
                        'Trabajos al aire libre',
                        'Antecedentes de queratosis actínica previa',
                        'Exposición al arsénico'
                    ],
                    'tratamiento': 'Crioterapia (congelamiento con nitrógeno líquido - más común), medicamentos tópicos (5-fluorouracilo, imiquimod, ingenol mebutato), terapia fotodinámica (PDT), curetaje y electrodesecación, láser (ablación con láser), peeling químico, cirugía (para casos resistentes o sospechosos de transformación)',
                    'pronostico': 'Muy bueno con tratamiento. La mayoría se resuelven completamente. Sin tratamiento, aproximadamente 5-10% pueden progresar a carcinoma de células escamosas invasivo en 10 años. El riesgo aumenta con múltiples lesiones.',
                    'prevencion': 'Protección solar rigurosa y diaria (SPF 30+), usar ropa protectora, sombreros de ala ancha, evitar exposición al sol entre 10am-4pm, exámenes dermatológicos regulares, autoexamen de áreas expuestas al sol',
                    'estadisticas': 'Muy común, especialmente en personas mayores. Afecta a millones de personas. Más común en hombres que en mujeres. La incidencia aumenta con la edad y la exposición solar acumulada.',
                    'diagnostico': 'Examen clínico, dermatoscopia, biopsia si hay sospecha de transformación maligna o diagnóstico incierto'
                },
                'bkl': {
                    'nombre': 'Queratosis Seborreica',
                    'nombre_alternativo': ['Queratosis seborreica', 'Verruga seborreica', 'Queratosis senil'],
                    'descripcion': 'Crecimiento benigno común de la piel que aparece con la edad. No es canceroso, no es contagioso y generalmente no requiere tratamiento. Son completamente benignos y no representan ningún riesgo para la salud.',
                    'descripcion_detallada': 'Son lesiones epidérmicas benignas que se desarrollan a partir de queratinocitos. Pueden aparecer en cualquier parte del cuerpo excepto palmas y plantas. Son muy comunes y aumentan en número con la edad. Aunque pueden parecer preocupantes, son completamente benignos.',
                    'sintomas': [
                        'Protuberancia cerosa, elevada o plana',
                        'Color marrón, negro, bronceado o color carne',
                        'Apariencia de "pegado" o "adherido" a la piel',
                        'Superficie verrugosa, áspera o con pequeños quistes',
                        'Bordes bien definidos',
                        'Tamaño variable (milímetros a varios centímetros)',
                        'Pueden ser únicos o múltiples',
                        'No duelen ni pican generalmente',
                        'Pueden descamarse o formar costras',
                        'Crecimiento lento a lo largo de años'
                    ],
                    'factores_riesgo': [
                        'Edad (más común después de los 50 años)',
                        'Genética (tendencia familiar)',
                        'No relacionado con exposición solar',
                        'No relacionado con virus',
                        'Más común en personas de piel clara',
                        'Pueden aparecer durante el embarazo'
                    ],
                    'tratamiento': 'Generalmente no requiere tratamiento médico. Puede removerse por razones estéticas o si causa molestias (fricción, irritación): crioterapia, curetaje, electrodesecación, láser, shave excision, extirpación quirúrgica si es necesario',
                    'pronostico': 'Excelente. Son completamente benignos y no tienen riesgo de convertirse en cáncer. No requieren seguimiento médico a menos que causen síntomas.',
                    'prevencion': 'No prevenible. Son parte del envejecimiento normal de la piel. No están relacionados con exposición solar ni otros factores ambientales.',
                    'estadisticas': 'Extremadamente común. La mayoría de las personas mayores de 50 años tienen al menos una. Pueden aparecer cientos en una sola persona. No hay riesgo de malignidad.',
                    'diagnostico': 'Generalmente diagnóstico clínico por apariencia característica. Dermatoscopia puede ayudar. Biopsia solo si hay duda diagnóstica o apariencia atípica'
                },
                'nv': {
                    'nombre': 'Nevo Melanocítico (Lunar)',
                    'nombre_alternativo': ['Lunar', 'Nevo', 'Nevus', 'Lunar común', 'Nevo adquirido'],
                    'descripcion': 'Crecimiento común de la piel formado por una acumulación de melanocitos (células productoras de pigmento). La gran mayoría son completamente benignos y normales. Los lunares son muy comunes y la mayoría de las personas tienen entre 10 y 40 lunares.',
                    'descripcion_detallada': 'Los lunares pueden ser congénitos (presentes al nacer) o adquiridos (aparecen durante la vida). Pueden ser planos o elevados, de varios colores y tamaños. La mayoría aparecen en la infancia y adolescencia, y pueden cambiar ligeramente con el tiempo.',
                    'sintomas': [
                        'Mancha redonda u ovalada',
                        'Color uniforme (marrón, negro, rosado, azul, rojo)',
                        'Bordes bien definidos y regulares',
                        'Tamaño típicamente menor a 6mm',
                        'Puede ser plano o elevado',
                        'Superficie lisa',
                        'Puede tener pelo',
                        'Simétrico (ambas mitades similares)',
                        'Color uniforme en toda la lesión',
                        'Crecimiento muy lento o estable'
                    ],
                    'factores_riesgo': [
                        'Genética (tendencia familiar)',
                        'Exposición solar (puede aumentar número)',
                        'Normal tener 10-40 lunares en adultos',
                        'Más comunes en personas de piel clara',
                        'Pueden aparecer o oscurecerse durante embarazo',
                        'Algunos medicamentos pueden causar nuevos lunares',
                        'Sistema inmune debilitado puede aumentar número'
                    ],
                    'tratamiento': 'La mayoría no requiere tratamiento. Monitoreo regular con autoexamen mensual y exámenes dermatológicos. Remoción quirúrgica si: hay cambios sospechosos, diagnóstico incierto, causa molestias (fricción, irritación), razones estéticas. Métodos: extirpación quirúrgica completa, shave excision, láser (solo para lunares planos pequeños)',
                    'pronostico': 'Excelente para lunares benignos. La mayoría permanecen benignos toda la vida. Algunos lunares atípicos pueden tener riesgo ligeramente aumentado de desarrollar melanoma, requiriendo monitoreo.',
                    'prevencion': 'Protección solar desde la infancia, evitar quemaduras solares, autoexamen mensual de todos los lunares, exámenes dermatológicos regulares (anual o según recomendación), documentar cambios con fotos',
                    'estadisticas': 'Extremadamente común. La mayoría de adultos tienen 10-40 lunares. Los lunares aparecen típicamente en los primeros 30 años de vida. Menos del 1% de los lunares se convierten en melanoma.',
                    'diagnostico': 'Examen clínico, dermatoscopia (examen con lupa especializada), mapeo de lunares, biopsia si hay cambios sospechosos o diagnóstico incierto, seguimiento fotográfico para detectar cambios'
                },
                'df': {
                    'nombre': 'Dermatofibroma',
                    'nombre_alternativo': ['Fibroma histiocítico', 'Hemangioma esclerosante'],
                    'descripcion': 'Nódulo benigno común en la piel que se desarrolla en la dermis (capa media de la piel). Es completamente benigno, no es canceroso y generalmente no requiere tratamiento. Es más común en mujeres y típicamente aparece en las piernas.',
                    'descripcion_detallada': 'Es un tumor benigno compuesto por fibroblastos e histiocitos. Aunque puede parecer preocupante, es completamente inofensivo. Puede persistir durante años sin cambios significativos.',
                    'sintomas': [
                        'Nódulo firme y duro bajo la piel',
                        'Color marrón rojizo, marrón o gris',
                        'Tamaño pequeño (típicamente 0.5-1cm)',
                        'Puede picar ocasionalmente',
                        'Se siente como un "botón" bajo la piel',
                        'Signo del "dimple" (se hunde al pellizcar)',
                        'Puede ser sensible al tacto',
                        'Crecimiento muy lento o estable',
                        'Aparece típicamente en piernas, brazos o tronco',
                        'Puede ser único o múltiple'
                    ],
                    'factores_riesgo': [
                        'Trauma menor previo (rasguños, picaduras)',
                        'Picaduras de insectos',
                        'Más común en mujeres (2:1)',
                        'Edad adulta (20-50 años)',
                        'No relacionado con exposición solar',
                        'Puede tener componente genético leve'
                    ],
                    'tratamiento': 'Generalmente no requiere tratamiento. Puede removerse si: causa molestias, picazón persistente, razones estéticas, diagnóstico incierto. Métodos: extirpación quirúrgica completa (recomendado para evitar recurrencia), inyección de esteroides (puede reducir tamaño)',
                    'pronostico': 'Excelente. Completamente benigno, no tiene riesgo de malignidad. Puede persistir durante años sin cambios. La extirpación quirúrgica completa es curativa.',
                    'prevencion': 'No prevenible. No está relacionado con factores ambientales modificables. Evitar traumas menores puede reducir ligeramente el riesgo, pero no es práctico.',
                    'estadisticas': 'Común, especialmente en mujeres adultas. Puede aparecer a cualquier edad pero más común entre 20-50 años. No hay riesgo de malignidad.',
                    'diagnostico': 'Examen clínico (signo del dimple característico), dermatoscopia, biopsia si hay duda diagnóstica o apariencia atípica'
                },
                'vasc': {
                    'nombre': 'Lesión Vascular',
                    'nombre_alternativo': ['Hemangioma', 'Angioma', 'Mancha vascular', 'Lesión vascular benigna'],
                    'descripcion': 'Lesiones relacionadas con vasos sanguíneos anormales en la piel. Incluyen varios tipos como hemangiomas, angiomas en araña, angiomas cereza, y malformaciones vasculares. La mayoría son completamente benignos.',
                    'descripcion_detallada': 'Son crecimientos benignos de vasos sanguíneos. Pueden ser congénitos (presentes al nacer) o adquiridos (aparecen durante la vida). Incluyen: hemangiomas infantiles, angiomas en araña, angiomas cereza (puntos de Campbell de Morgan), malformaciones capilares, entre otros.',
                    'sintomas': [
                        'Manchas rojas, rosadas o púrpuras',
                        'Pueden ser planas o elevadas',
                        'No duelen generalmente',
                        'Pueden blanquearse al presionar (signo de diascopia)',
                        'Pueden sangrar si se traumatizan',
                        'Tamaño variable (milímetros a varios centímetros)',
                        'Pueden tener forma de araña (telangiectasias)',
                        'Pueden ser puntos pequeños rojos brillantes (angiomas cereza)',
                        'Algunos pueden crecer durante la infancia',
                        'Color que varía de rojo claro a púrpura oscuro'
                    ],
                    'factores_riesgo': [
                        'Congénitas (presentes al nacer)',
                        'Adquiridas (aparecen con la edad)',
                        'Edad (angiomas cereza más comunes con edad avanzada)',
                        'Trauma menor',
                        'Embarazo (pueden aparecer o aumentar)',
                        'Exposición solar (algunos tipos)',
                        'Genética (algunos tipos)',
                        'Enfermedades hepáticas (angiomas en araña)',
                        'Cambios hormonales'
                    ],
                    'tratamiento': 'La mayoría no requiere tratamiento. Opciones si es necesario: láser (pulsed dye laser, láser de colorante pulsado - más común), escleroterapia (inyección de solución esclerosante), crioterapia, electrodesecación, cirugía (para lesiones grandes o problemáticas), observación (especialmente para hemangiomas infantiles que pueden regresar espontáneamente)',
                    'pronostico': 'Excelente. La mayoría son completamente benignos y no tienen riesgo de malignidad. Algunos hemangiomas infantiles pueden regresar espontáneamente. Las lesiones tratadas generalmente responden bien.',
                    'prevencion': 'La mayoría no son prevenibles, especialmente las congénitas. Protección solar puede ayudar con algunos tipos adquiridos. Evitar traumas puede prevenir complicaciones.',
                    'estadisticas': 'Muy comunes. Los angiomas cereza afectan a la mayoría de adultos mayores. Los hemangiomas infantiles afectan aproximadamente al 5-10% de los bebés. No hay riesgo de malignidad en la mayoría de los casos.',
                    'diagnostico': 'Examen clínico (apariencia característica), dermatoscopia, signo de diascopia (blanqueamiento al presionar), biopsia solo si hay duda diagnóstica o apariencia atípica, ecografía doppler para lesiones profundas'
                }
            },
            'regla_abcde': {
                'titulo': 'Regla ABCDE para Detectar Melanoma',
                'descripcion': 'Método para identificar lunares sospechosos:',
                'criterios': {
                    'A': 'Asimetría - Una mitad diferente a la otra',
                    'B': 'Bordes - Irregulares, borrosos o dentados',
                    'C': 'Color - Múltiples colores o distribución desigual',
                    'D': 'Diámetro - Mayor a 6mm (tamaño de un borrador de lápiz)',
                    'E': 'Evolución - Cambios en tamaño, forma, color o síntomas'
                }
            },
            'prevencion_general': {
                'titulo': 'Prevención del Cáncer de Piel',
                'consejos': [
                    'Usar protector solar SPF 30+ diariamente',
                    'Evitar el sol entre 10am y 4pm',
                    'Usar ropa protectora (sombreros, mangas largas)',
                    'No usar camas bronceadoras',
                    'Realizar autoexamen mensual de la piel',
                    'Visitar al dermatólogo anualmente',
                    'Proteger a los niños del sol',
                    'Buscar sombra cuando sea posible'
                ]
            },
            'cuando_consultar': {
                'titulo': '¿Cuándo Consultar al Médico?',
                'señales_alarma': [
                    'Lunar que cambia de tamaño, forma o color',
                    'Llaga que no sana en 4 semanas',
                    'Mancha que pica, sangra o forma costra',
                    'Lunar con bordes irregulares',
                    'Lesión con múltiples colores',
                    'Cualquier crecimiento nuevo sospechoso',
                    'Antecedentes familiares de melanoma'
                ]
            }
        }
        
        # Palabras clave para respuestas (expandidas con normalización)
        self.keywords = {
            'melanoma': [
                'melanoma', 'melanomas', 'melanoma maligno', 'cancer de melanocitos', 'cancer mas peligroso',
                'cancer mas peligroso de piel', 'tipo de cancer mas peligroso', 'maligno', 'cancer maligno',
                'melanocitos', 'cancer agresivo', 'cancer que se propaga', 'cancer que metastatiza',
                'melanoma nodular', 'melanoma superficial', 'melanoma lentigo', 'melanoma acral'
            ],
            'bcc': [
                'basocelular', 'bcc', 'carcinoma basal', 'carcinoma basocelular', 'carcinoma de celulas basales',
                'basalioma', 'cancer mas comun', 'cancer de piel mas comun', 'tipo mas comun de cancer',
                'carcinoma celulas basales', 'cancer que crece lento', 'cancer que no se propaga',
                'cancer local', 'carcinoma no melanoma'
            ],
            'akiec': [
                'queratosis actinica', 'queratosis actínica', 'queratosis solar', 'ak', 'akiec',
                'precancerosa', 'precanceroso', 'lesion precancerosa', 'lesion precanceroso',
                'pre cancer', 'precancer', 'queratosis por radiacion', 'queratosis por radiación',
                'lesion que puede volverse cancer', 'campo de cancerizacion', 'campo de cancerización',
                'queratosis que puede volverse cancer'
            ],
            'bkl': [
                'queratosis seborreica', 'queratosis seborreicas', 'verruga seborreica', 'verruga seborreicas',
                'queratosis senil', 'queratosis seniles', 'bkl', 'lesion benigna comun',
                'crecimiento benigno', 'verruga benigna', 'lesion que parece verruga',
                'lesion cerosa', 'lesion que parece pegada', 'lesion que no es cancer'
            ],
            'nv': [
                'lunar', 'lunares', 'nevo', 'nevos', 'nevus', 'nevus melanocitico', 'nevo melanocitico',
                'lunar comun', 'lunar normal', 'lunar benigno', 'lunares benignos', 'nv',
                'mancha en la piel', 'manchas en la piel', 'punto en la piel', 'puntos en la piel',
                'lunar que no cambia', 'lunar estable', 'lunar tipico'
            ],
            'df': [
                'dermatofibroma', 'dermatofibromas', 'fibroma histiocitico', 'fibroma histiocítico',
                'hemangioma esclerosante', 'nodulo firme', 'nódulo firme', 'bulto bajo la piel',
                'bulto duro', 'nodulo duro', 'nódulo duro', 'df', 'lesion que se hunde',
                'lesion con dimple', 'bulto que se hunde al pellizcar'
            ],
            'vasc': [
                'vascular', 'lesion vascular', 'lesión vascular', 'hemangioma', 'hemangiomas',
                'angioma', 'angiomas', 'angioma en araña', 'angioma araña', 'angioma cereza',
                'puntos de campbell', 'puntos de morgan', 'mancha roja', 'manchas rojas',
                'mancha vascular', 'manchas vasculares', 'vasc', 'lesion roja', 'lesiones rojas',
                'telangiectasia', 'telangiectasias', 'malformacion vascular', 'malformación vascular'
            ],
            'prevencion': [
                'prevenir', 'prevencion', 'prevención', 'proteccion', 'protección', 'cuidado', 'cuidados',
                'como prevenir', 'como protegerse', 'como cuidarse', 'medidas preventivas',
                'prevencion cancer piel', 'prevención cáncer piel', 'proteccion solar',
                'protección solar', 'protector solar', 'bloqueador solar', 'filtro solar',
                'spf', 'factor proteccion', 'factor de protección', 'evitar sol',
                'proteccion uv', 'protección uv', 'rayos uv', 'rayos ultravioleta',
                'camas bronceadoras', 'bronceado artificial', 'autoexamen', 'auto examen',
                'examen de piel', 'revision de piel', 'revisión de piel'
            ],
            'sintomas': [
                'sintomas', 'síntomas', 'sintoma', 'síntoma', 'senales', 'señales', 'senal', 'señal',
                'identificar', 'detectar', 'reconocer', 'como identificar', 'como detectar',
                'como reconocer', 'que buscar', 'que debo buscar', 'signos', 'signo',
                'apariencia', 'como se ve', 'como se vea', 'caracteristicas', 'características',
                'como luce', 'como se presenta', 'manifestaciones', 'manifestacion', 'manifestación'
            ],
            'tratamiento': [
                'tratamiento', 'tratamientos', 'tratar', 'cura', 'curar', 'terapia', 'terapias',
                'como tratar', 'como curar', 'opciones tratamiento', 'opciones de tratamiento',
                'que tratamiento', 'que tratamientos', 'medicamentos', 'medicamento',
                'cirugia', 'cirugía', 'operacion', 'operación', 'extirpacion', 'extirpación',
                'remocion', 'remoción', 'quitar', 'eliminar', 'procedimiento', 'procedimientos',
                'crioterapia', 'criocirugia', 'criocirugía', 'laser', 'láser', 'radioterapia',
                'quimioterapia', 'inmunoterapia', 'medicamentos topicos', 'medicamentos tópicos'
            ],
            'abcde': [
                'abcde', 'regla abcde', 'criterios abcde', 'metodo abcde', 'método abcde',
                'regla para detectar', 'regla para identificar', 'criterios para detectar',
                'como identificar melanoma', 'como detectar melanoma', 'regla del abcde',
                'criterios del abcde', 'asimetria', 'asimetría', 'bordes', 'color',
                'diametro', 'diámetro', 'evolucion', 'evolución', 'cambios en lunar',
                'cambios en lunares', 'lunar sospechoso', 'lunares sospechosos'
            ],
            'consultar': [
                'medico', 'médico', 'doctor', 'doctores', 'dermatologo', 'dermatólogo', 'dermatologos', 'dermatólogos',
                'consultar', 'consulta', 'cuando consultar', 'cuándo consultar', 'cuando ir al medico',
                'cuándo ir al médico', 'cuando ver al doctor', 'cuándo ver al doctor',
                'cuando ir al dermatologo', 'cuándo ir al dermatólogo', 'cuando preocuparse',
                'cuándo preocuparse', 'señales de alarma', 'senales de alarma', 'alarma',
                'urgencia', 'emergencia', 'cuando es urgente', 'cuándo es urgente',
                'revision medica', 'revisión médica', 'examen medico', 'examen médico',
                'chequeo', 'chequeos', 'seguimiento', 'control medico', 'control médico'
            ],
            'riesgo': [
                'riesgo', 'riesgos', 'factores riesgo', 'factores de riesgo', 'causas', 'causa',
                'que causa', 'qué causa', 'por que aparece', 'por qué aparece', 'por que se desarrolla',
                'por qué se desarrolla', 'factores', 'predisposicion', 'predisposición',
                'vulnerabilidad', 'susceptibilidad', 'probabilidad', 'chance', 'posibilidad',
                'antecedentes', 'historia familiar', 'genetica', 'genética', 'hereditario',
                'exposicion solar', 'exposición solar', 'quemaduras solares', 'quemadura solar'
            ],
            'pronostico': [
                'pronostico', 'pronóstico', 'supervivencia', 'tasa supervivencia', 'tasa de supervivencia',
                'expectativa', 'expectativas', 'prognosis', 'que tan grave', 'qué tan grave',
                'que tan peligroso', 'qué tan peligroso', 'mortalidad', 'letalidad',
                'probabilidad cura', 'probabilidad de cura', 'chance de curar', 'posibilidad de curar',
                'resultado', 'resultados', 'desenlace', 'evolucion', 'evolución'
            ],
            'estadisticas': [
                'estadisticas', 'estadísticas', 'estadistica', 'estadística', 'incidencia',
                'prevalencia', 'frecuencia', 'comun', 'común', 'raro', 'rara', 'cuantos casos',
                'cuántos casos', 'cuantas personas', 'cuántas personas', 'que tan comun',
                'qué tan común', 'datos', 'numeros', 'números', 'informacion numerica',
                'información numérica'
            ],
            'diagnostico': [
                'diagnostico', 'diagnóstico', 'diagnosticar', 'como diagnosticar', 'como se diagnostica',
                'cómo se diagnostica', 'pruebas', 'prueba', 'examenes', 'exámenes', 'examen',
                'biopsia', 'biopsias', 'dermatoscopia', 'dermatoscopio', 'analisis', 'análisis',
                'histopatologia', 'histopatología', 'patologia', 'patología', 'confirmacion',
                'confirmación', 'detectar', 'identificar lesion', 'identificar lesión'
            ]
        }
        
        print("✓ Chatbot inicializado con base de conocimientos")
    
    def _create_normalizer(self):
        """
        Crea una función de normalización de texto que:
        - Convierte a minúsculas
        - Quita acentos
        - Normaliza espacios
        - Quita caracteres especiales innecesarios
        """
        def normalize(text):
            if not text:
                return ""
            # Convertir a minúsculas
            text = text.lower()
            # Quitar acentos
            text = unicodedata.normalize('NFD', text)
            text = ''.join(char for char in text if unicodedata.category(char) != 'Mn')
            # Normalizar espacios
            text = re.sub(r'\s+', ' ', text)
            # Quitar caracteres especiales pero mantener letras, números y espacios
            text = re.sub(r'[^\w\s]', ' ', text)
            return text.strip()
        return normalize
    
    def detect_intent(self, message):
        """
        Detecta la intención del usuario basándose en palabras clave con normalización
        
        Args:
            message: Mensaje del usuario
            
        Returns:
            intent: Intención detectada
        """
        # Normalizar el mensaje
        normalized_message = self.normalize_text(message)
        
        # Buscar palabras clave (también normalizadas)
        detected_intents = []
        
        for intent, keywords in self.keywords.items():
            for keyword in keywords:
                # Normalizar la palabra clave también
                normalized_keyword = self.normalize_text(keyword)
                # Buscar como palabra completa o como parte de otra palabra
                if normalized_keyword in normalized_message:
                    if intent not in detected_intents:
                        detected_intents.append(intent)
                    break
        
        return detected_intents if detected_intents else ['general']
    
    def generate_response(self, message, history):
        """
        Genera respuesta basada en el mensaje del usuario
        
        Args:
            message: Mensaje del usuario
            history: Historial de conversación
            
        Returns:
            response: Respuesta del chatbot
        """
        if not message or message.strip() == "":
            return "Por favor, escribe una pregunta sobre lesiones de piel o cáncer de piel."
        
        # Normalizar mensaje para búsquedas (debe estar antes de cualquier uso)
        normalized_msg = self.normalize_text(message)
        
        # Detectar intención
        intents = self.detect_intent(message)
        
        # Generar respuesta
        response = ""
        
        # Saludo
        saludo_words = ['hola', 'buenos', 'buenas', 'saludos', 'hey', 'hi', 'hello', 'buen dia', 'buen día', 'buenas tardes', 'buenas noches']
        if any(word in normalized_msg for word in saludo_words):
            response = """¡Hola! 👋 Soy tu asistente virtual especializado en salud de la piel.

Puedo ayudarte con información detallada sobre:

🔬 **Tipos de lesiones de piel:**
- Melanoma (el más peligroso)
- Carcinoma basocelular (el más común)
- Queratosis actínica (precancerosa)
- Queratosis seborreica (benigna)
- Nevos/lunares
- Dermatofibroma
- Lesiones vasculares

🛡️ **Prevención del cáncer de piel**
🔍 **Cómo identificar lesiones sospechosas (Regla ABCDE)**
💊 **Tratamientos disponibles**
📊 **Estadísticas y pronóstico**
⚕️ **Cuándo consultar al médico**
🔬 **Procesos de diagnóstico**

Puedes preguntarme sobre síntomas, factores de riesgo, tratamientos, prevención, estadísticas, pronóstico o cualquier aspecto relacionado con lesiones de piel.

¿Qué te gustaría saber?"""
            return response
        
        # Respuestas específicas por intención
        for intent in intents:
            if intent in self.knowledge_base['lesiones']:
                lesion = self.knowledge_base['lesiones'][intent]
                response += f"\n\n### 📋 {lesion['nombre']}\n\n"
                
                # Descripción detallada si está disponible
                if 'descripcion_detallada' in lesion and ('detall' in normalized_msg or 'mas informacion' in normalized_msg or 'mas info' in normalized_msg):
                    response += f"**Descripción detallada:** {lesion['descripcion_detallada']}\n\n"
                else:
                    response += f"**Descripción:** {lesion['descripcion']}\n\n"
                
                # Nombres alternativos
                if 'nombre_alternativo' in lesion:
                    response += f"**También conocido como:** {', '.join(lesion['nombre_alternativo'])}\n\n"
                
                # Síntomas
                if any(word in normalized_msg for word in ['sintoma', 'senal', 'identificar', 'detectar', 'reconocer', 'apariencia', 'como se ve', 'caracteristica']):
                    response += "**Síntomas y características:**\n"
                    for sintoma in lesion['sintomas']:
                        response += f"- {sintoma}\n"
                    response += "\n"
                
                # Factores de riesgo
                if any(word in normalized_msg for word in ['riesgo', 'causa', 'factor', 'por que', 'porque', 'predisposicion']):
                    response += "**Factores de riesgo:**\n"
                    for factor in lesion['factores_riesgo']:
                        response += f"- {factor}\n"
                    response += "\n"
                
                # Tratamiento
                if any(word in normalized_msg for word in ['tratamiento', 'cura', 'tratar', 'terapia', 'medicamento', 'cirugia', 'operacion', 'remover', 'quitar']):
                    response += f"**Tratamiento:** {lesion['tratamiento']}\n\n"
                
                # Pronóstico
                if 'pronostico' in intents or any(word in normalized_msg for word in ['pronostico', 'supervivencia', 'expectativa', 'prognosis', 'que tan grave', 'que tan peligroso', 'mortalidad']):
                    if 'pronostico' in lesion:
                        response += f"**Pronóstico:** {lesion['pronostico']}\n\n"
                
                # Estadísticas
                if 'estadisticas' in intents or any(word in normalized_msg for word in ['estadistica', 'incidencia', 'prevalencia', 'frecuencia', 'comun', 'raro', 'cuantos casos', 'datos']):
                    if 'estadisticas' in lesion:
                        response += f"**Estadísticas:** {lesion['estadisticas']}\n\n"
                
                # Diagnóstico
                if 'diagnostico' in intents or any(word in normalized_msg for word in ['diagnostico', 'diagnosticar', 'prueba', 'examen', 'biopsia', 'dermatoscopia']):
                    if 'diagnostico' in lesion:
                        response += f"**Diagnóstico:** {lesion['diagnostico']}\n\n"
                
                # Prevención
                if any(word in normalized_msg for word in ['prevencion', 'prevenir', 'proteccion', 'cuidado', 'evitar']):
                    response += f"**Prevención:** {lesion['prevencion']}\n\n"
                
                # Si no se especificó nada, dar info general completa
                if not any(word in normalized_msg for word in ['sintoma', 'riesgo', 'tratamiento', 'prevencion', 'pronostico', 'estadistica', 'diagnostico']):
                    response += "**Síntomas principales:**\n"
                    for sintoma in lesion['sintomas'][:5]:
                        response += f"- {sintoma}\n"
                    response += f"\n**Tratamiento:** {lesion['tratamiento']}\n"
                    if 'pronostico' in lesion:
                        response += f"\n**Pronóstico:** {lesion['pronostico']}\n"
        
        # Prevención general
        if 'prevencion' in intents:
            prev = self.knowledge_base['prevencion_general']
            response += f"\n\n### 🛡️ {prev['titulo']}\n\n"
            for consejo in prev['consejos']:
                response += f"✓ {consejo}\n"
        
        # Regla ABCDE
        if 'abcde' in intents or any(word in normalized_msg for word in ['identificar', 'detectar', 'reconocer', 'regla', 'criterio', 'asimetria', 'bordes', 'diametro', 'evolucion']):
            regla = self.knowledge_base['regla_abcde']
            response += f"\n\n### 🔍 {regla['titulo']}\n\n"
            response += f"{regla['descripcion']}\n\n"
            for letra, criterio in regla['criterios'].items():
                response += f"**{letra}** - {criterio}\n"
        
        # Cuándo consultar
        if 'consultar' in intents or any(word in normalized_msg for word in ['medico', 'doctor', 'dermatologo', 'consultar', 'cuando', 'urgencia', 'alarma', 'preocuparse']):
            consulta = self.knowledge_base['cuando_consultar']
            response += f"\n\n### ⚕️ {consulta['titulo']}\n\n"
            response += "Consulta a un dermatólogo si observas:\n\n"
            for señal in consulta['señales_alarma']:
                response += f"⚠️ {señal}\n"
        
        # Si no se detectó ninguna intención específica
        if response == "":
            response = """No estoy seguro de entender tu pregunta. Puedo ayudarte con:

🔬 **Información sobre lesiones:**
- Melanoma
- Carcinoma basocelular
- Queratosis actínica
- Queratosis seborreica
- Nevos (lunares)
- Dermatofibroma
- Lesiones vasculares

🛡️ **Prevención del cáncer de piel**

🔍 **Regla ABCDE para detectar melanoma**

⚕️ **Cuándo consultar al médico**

Por favor, pregúntame sobre alguno de estos temas."""
        
        # Agregar disclaimer
        response += """\n\n---
⚠️ **Importante:** Esta información es solo educativa. No reemplaza la consulta médica profesional. 
Siempre consulta con un dermatólogo certificado para diagnóstico y tratamiento."""
        
        return response
    
    def create_interface(self):
        """
        Crea la interfaz del chatbot con Gradio
        
        Returns:
            interface: Interfaz Gradio
        """
        # Ejemplos de preguntas
        examples = [
            "¿Qué es el melanoma?",
            "¿Cómo puedo prevenir el cáncer de piel?",
            "¿Cuáles son los síntomas del carcinoma basocelular?",
            "¿Qué es la regla ABCDE?",
            "¿Cuándo debo consultar al dermatólogo?",
            "¿Qué es una queratosis actínica?",
            "¿Los lunares son peligrosos?",
            "¿Cómo identificar un lunar sospechoso?",
            "¿Cuál es el pronóstico del melanoma?",
            "¿Qué tan común es el carcinoma basocelular?",
            "¿Cómo se diagnostica el melanoma?",
            "¿Cuáles son los factores de riesgo del cáncer de piel?",
            "¿Qué tratamiento tiene el melanoma?",
            "¿Qué es un dermatofibroma?",
            "¿Las queratosis seborreicas son peligrosas?",
            "¿Cómo se tratan las lesiones vasculares?"
        ]
        
        # Crear interfaz
        interface = gr.ChatInterface(
            fn=self.generate_response,
            title="🏥 Asistente Virtual de Salud de la Piel",
            description="""
            Soy tu asistente virtual especializado en información sobre lesiones de piel y cáncer de piel.
            
            Puedo responder preguntas sobre:
            - Tipos de lesiones (melanoma, carcinoma, queratosis, etc.)
            - Síntomas y señales de alarma
            - Prevención y cuidado de la piel
            - Cuándo consultar al médico
            
            **Nota:** Esta información es solo educativa y no reemplaza la consulta médica.
            """,
            examples=examples,
            theme=gr.themes.Soft(primary_hue="blue")
        )
        
        return interface
    
    def launch(self, share=False, server_port=7861):
        """
        Lanza el chatbot
        
        Args:
            share: Si crear link público
            server_port: Puerto del servidor
        """
        interface = self.create_interface()
        
        print("\n" + "="*60)
        print("🤖 LANZANDO ASISTENTE CONVERSACIONAL")
        print("="*60)
        print(f"Puerto: {server_port}")
        print(f"Compartir: {'Sí' if share else 'No'}")
        print("="*60)
        
        interface.launch(
            share=share,
            server_port=server_port,
            server_name="0.0.0.0"
        )


def create_combined_interface(predictor_interface=None, chatbot_interface=None):
    """
    Crea una interfaz combinada con predictor y chatbot
    
    Args:
        predictor_interface: Interfaz del predictor
        chatbot_interface: Interfaz del chatbot
        
    Returns:
        combined_interface: Interfaz combinada
    """
    with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue"), 
                   title="Sistema Completo de Clasificación de Cáncer de Piel") as combined:
        
        gr.Markdown("""
        # 🏥 Sistema Integral de Clasificación y Asesoría sobre Cáncer de Piel
        ## Deep Learning con Soft-Attention + Asistente Virtual
        
        Este sistema combina:
        - 🔬 **Clasificador de lesiones** con Deep Learning
        - 🤖 **Asistente virtual** para consultas sobre salud de la piel
        
        ---
        """)
        
        with gr.Tabs():
            with gr.Tab("🔬 Clasificador de Lesiones"):
                if predictor_interface:
                    predictor_interface.render()
                else:
                    gr.Markdown("⚠️ Clasificador no disponible. Entrena el modelo primero.")
            
            with gr.Tab("🤖 Asistente Virtual"):
                if chatbot_interface:
                    chatbot_interface.render()
                else:
                    chatbot = SkinCancerChatbot()
                    chatbot_interface = chatbot.create_interface()
                    chatbot_interface.render()
            
            with gr.Tab("ℹ️ Información"):
                gr.Markdown("""
                ## Sobre este Sistema
                
                ### 🔬 Clasificador de Lesiones
                
                Utiliza un modelo de **Inception ResNet V2** con mecanismo de **Soft-Attention**
                entrenado en el dataset **HAM10000** (10,000+ imágenes dermatoscópicas).
                
                **Clases que puede identificar:**
                1. Melanoma (mel)
                2. Carcinoma Basocelular (bcc)
                3. Queratosis Actínica (akiec)
                4. Queratosis Seborreica (bkl)
                5. Nevo Melanocítico (nv)
                6. Dermatofibroma (df)
                7. Lesión Vascular (vasc)
                
                ### 🤖 Asistente Virtual
                
                Proporciona información educativa sobre:
                - Tipos de lesiones de piel
                - Síntomas y señales de alarma
                - Prevención del cáncer de piel
                - Regla ABCDE para detección
                - Cuándo consultar al médico
                
                ### 📚 Referencias
                
                - **Paper:** [Soft-Attention Improves Skin Cancer Classification Performance](https://arxiv.org/abs/2105.03358)
                - **Dataset:** [HAM10000](https://www.nature.com/articles/sdata2018161)
                
                ### ⚕️ Descargo de Responsabilidad
                
                Este sistema es solo para fines **educativos y de investigación**.
                No reemplaza el diagnóstico médico profesional.
                
                **Siempre consulte con un dermatólogo certificado para:**
                - Diagnóstico definitivo
                - Plan de tratamiento
                - Seguimiento médico
                
                ---
                
                **Desarrollado con:** TensorFlow, Keras, Gradio
                """)
    
    return combined


if __name__ == "__main__":
    # Lanzar solo el chatbot
    chatbot = SkinCancerChatbot()
    chatbot.launch(share=False, server_port=7861)

