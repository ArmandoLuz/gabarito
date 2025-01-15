from skimage.io import imread
from ultralytics import YOLO
import torch

MODEL_VERSION = 'v2'
MODEL_PATH = f"weights_yolov11n/{MODEL_VERSION}/best.pt"
ANSWER_KEYS_DETECTOR = YOLO(MODEL_PATH) # Carrega o modelo treinado.

DEVICE = torch.device("cpu") # Move o modelo para o processamento em CPU.

def sort_coordinates(coordinates, margin=20):
    """
    Ordena as coordenadas com base na proximidade do canto superior esquerdo,
    agrupando primeiro por faixas no eixo Y e depois ordenando no eixo X dentro das faixas.

    Params:
        coordenadas (list): Lista de tuplas (x_min, y_min, x_max, y_max).
        margem (int): Tolerância para considerar coordenadas na mesma faixa no eixo Y.

    Returns:
        list: Lista ordenada de coordenadas.
    """
    # Ordena inicialmente por y_min (prioridade vertical)
    coordinates.sort(key=lambda coordinate: coordinate[1])

    ranges = []
    current_range = []

    # Agrupa as coordinates em faixas no eixo Y
    for coord in coordinates:
        if not current_range or abs(coord[1] - current_range[-1][1]) <= margin:
            current_range.append(coord)
        else:
            ranges.append(current_range)
            current_range = [coord]
    if current_range:
        ranges.append(current_range)

    # Ordena cada faixa pelo eixo X (horizontalmente)
    for range in ranges:
        range.sort(key=lambda coordinate: coordinate[0])

    # Recombina as faixas ordenadas
    coordenadas_ordenadas = [coord for range in ranges for coord in range]
    return coordenadas_ordenadas

def detect_answer_keys_columns(src, confidence_threshold = 0.6):
    """
        Realiza a detecção das colunas do gabarito.

        Params:
            src -> ndarray: Caminho para a imagem.
            confidence_threshold -> Float: Valor entre 0 e 1 indicando a mínima confiança aceitável para a detecção.

        Return:
            columns_detected -> list: Lista contendo as colunas detectadas.
    
    """

    image = imread(src)

    results = ANSWER_KEYS_DETECTOR.predict(image, conf = confidence_threshold, verbose = False) # Realiza a inferência

    # Obtém as coordenadas das colunas detectadas e as ordena
    columns_coordinates = [coordinates.cpu().numpy() for coordinates in results[0].boxes.xyxy]
    columns_coordinates = sort_coordinates(columns_coordinates)
    
    columns_detected = []

    for detection in columns_coordinates:
        x_min, y_min, x_max, y_max = map(int, detection) # Converte as coordenadas para valores inteiros.

        # Recortar a região da coluna.
        column = image[y_min:y_max, x_min:x_max]

        columns_detected.append(column)

    return columns_detected # Retorna uma lista contendo as colunas detectadas.






