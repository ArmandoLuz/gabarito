import statistics
from skimage.measure import label, regionprops
from skimage.morphology import binary_dilation, binary_erosion
import numpy as np
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu

def binarize(image):
    """
        Binariza uma imagem usando a técnica de otsu.
        
        Params:
            image -> imagem a ser binarizada.

        Returns:
            binary_image -> Imagem binarizada.
    """
    threshold = threshold_otsu(image)
    binary_image = image < threshold

    return binary_image

def clear_noise(binary_image, threshold = 150):
    """
        Limpa ruídos menores ou iguais a um limite estabelecido em pixels de área.

        Params:
            binary_image -> Imagem binária
            threshold -> Inteiro indicando o limite da área em pixels

        Returns:
            binary_image -> imagem binária com ruídos limpos.
    """
    properties, label_image = calcule_properties(binary_image)
    for prop in properties:
        if prop.area <= threshold:
            binary_image[label_image == prop.label] = 0

    return binary_image

def preprocessing_segmentation(binary_image):
    """
        Realiza o préprocessameto das segmentações aplicando duas dilatações seguidas de uma erosão, 
        usando um kernel quadrado de 2x2.

        Params:
            binary_image -> Imagem binarizada (segmentação).

        Returns:
            preprocessed_binary_image -> Segmentação préprocessada.
    """
    kernel = np.ones((2, 2), np.uint8)

    dilated_binary_image = binary_dilation(binary_image, footprint = kernel) # Operação de dilatação da area segmentada
    dilated_binary_image = binary_dilation(dilated_binary_image, footprint = kernel) 
    preprocessed_binary_image = binary_erosion(dilated_binary_image, footprint = kernel) # Operação de erosão na area segmentada
    preprocessed_binary_image = clear_noise(preprocessed_binary_image, threshold = 150)

    return preprocessed_binary_image 

def calcule_properties(binary_image):
    """
        Calcula as propriedades de regiões em uma imagem binarizada.

        Params:
            binary_image -> Imagem binarizada.

        Returns: 
            Tuple[properties, label_image] -> Propiedades de todas as regiões encontradas e máscara rotulada dessas regiões.
    """
    label_image = label(binary_image)
    properties = regionprops(label_image)

    return properties, label_image

def clean_labeled_region(label_image, label_region):
    """
        Elimina uma região baseado em um rótulo.
    """
    label_image[label_image == label_region] = 0

    return label_image

def calcule_area_mode(properties):
    areas = [prop.bbox_area for prop in properties]
    area_mode = statistics.mode(areas)

    return area_mode

def filter_regions(label_image, properties, area_mode = None):
    """
        Realiza a filtragem de regiões rotuladas com base na moda de área do conjunto de regiões.
        O filtro elimina região que sejam duas vezes maiores que a moda de área, e regiões menores que a moda
        de área menos um quarto do valor da própria moda, além de filtrar com base em um limite de desproporção entre os eixos.

        Params:
            label_image -> Imagem com regiões rotuladas.
            properties -> Conjunto de propriedades de cada região da imagem rotulada.
            area_mode (Opcional) -> Quando definido, utiliza o valor passando no parâmetro. Quando não definido, calcula com base nas propriedades de região.

        Returns:
            Tuple(label_image, new_properties) -> Retorna os argumentos de entrada filtrados.
    """
    new_properties = []
    max_disproportion = 1.5

    if area_mode == None: # Se area_mode for none, um novo valor será calculado com base nas propriedades locais.
        area_mode = calcule_area_mode(properties)

    for prop in properties:
        min_row, min_col, max_row, max_col = prop.bbox
        width = max_col - min_col
        height = max_row - min_row
        disproportion = max(width, height) / min(width, height)
        if (prop.bbox_area > (2 * area_mode)) or (prop.bbox_area < (area_mode - (area_mode / 4)) or (disproportion > max_disproportion)):
            label_image = clean_labeled_region(label_image, prop.label)
        else:
            new_properties.append(prop)
    
    return label_image, new_properties

def check_image_dimensions(image):
    """
        Realiza a checagem das dimensões de uma imagem. Retorna True se houver dimensões válidas, e False caso contrário.

        Params:
            image -> imagem a ser checada.

        Returns:
            is_valid (bool) -> Booleano indicando se as dimensões são válidas.
    """

    height, width = image.shape
    is_valid = False if height == 0 or width == 0 else True

    return is_valid

def extract_questions(label_image, area_mode, question_index = 0, aditional_limit_factor = 0.2):
    """
        Extrai recortes das questões e suas alternativas através de uma imagem rotulada.

        Params:
            label_image -> Rótulos das regiões de uma imagem.
            question_index -> ìndice inicial da questao.
            aditional_limit_factor -> Fator de aumento do limite superior. 

        Returns:
            questions -> Ao final das chamadas recursivas, retorna um dicionário contendo todas as imagens de questões.
    """
    questions = {}
    #NOTA: Pode ser possível calcular a moda baseado nessas propriedades. 
    #Pode ser mais eficiente pra lidar com distorções, já que a moda pode ir sendo ajustada a medida em que o algoritmo vai lendo as questões.
    properties = regionprops(label_image) if check_image_dimensions(label_image) else [] 

    if len(properties) > 0:
        min_row, _, max_row, _ = properties[0].bbox # Pega somente as coordenadas do eixo Y.
        max_row = int(max_row + (max_row * aditional_limit_factor)) # Estabelece uma folga de 20% no limite superior
        min_col = 0
        max_col = label_image.shape[1] # Definide as coordenadas do eixo X como sendo a largura total da imagem.

        question_cut = label_image[min_row:max_row, min_col:max_col]
        local_region_properties = regionprops(question_cut)
        question_cut, _ = filter_regions(question_cut, local_region_properties, area_mode)

        if np.sum(question_cut) > 0: # Verifica se a imagem não é uma região vazia.
            questions[str(question_index)] = question_cut
        else: # Se for uma região vazia, decrementa o índice para não afetar a contagem das questões.
            question_index -= 1
        
        remainign_label_image = label_image[max_row:label_image.shape[0], min_col:max_col] # Exclui a parte extraída da imagem.
        remaining_questions = extract_questions(remainign_label_image, area_mode, question_index + 1) # Combina o resultado atual com os resultados restantes
        questions.update(remaining_questions)

    return questions

def question_image_to_lyrics(question_images, confidence_threshold = 0.1):
    """
        Realiza a transformação das imagens de questões para o formato de caracteres e booleanos.

        Params:
            question_images -> dicionário contendo o id da questão e a imagem correspondente a ela.
            confidence_threshold -> Estabelece um limiar para considerar um preenchimento de alternativa válido ou não.

        Returns:
            question_lyrics -> Retorna um dicionário contendo o id de cada questão com um vetor informando as alternativas marcadas e não marcadas.
    """
    question_lyrics = {}

    for id, question_label_image in question_images.items():
        question_properties = regionprops(question_label_image)

        # Realiza a ordenação das alternativas baseado no quão próxima cada uma está do lado esquerdo.
        answer_choices_order = [prop.bbox[1] for prop in question_properties]
        sorted_indexes = np.argsort(answer_choices_order)

        # Calcula a área mínima aceitável para considerar uma alternativa como marcada e verifica cada região correspondente a um alternativa.
        question_lyrics[str(int(id) + 1)] = ([question_properties[index].area >= (question_properties[index].area_filled - (question_properties[index].area_filled * confidence_threshold)) for index in sorted_indexes])

    return question_lyrics

def make_answer_key(question_lyrics):
    """
        Constrói o gabarito a partir de um dicionário contendo cada questão com um vetor informando as alternativas marcadas e não marcadas (booleanos).

        Params:
            question_lyrics -> Dicionário contendo cada questão com um vetor informando as alternativas marcadas e não marcadas (vetor de booleanos).

        Results:
            answer_key -> Dicionário informando o id da questão e a opção marcada.
    """
    answer_key = {} #Gabarito de fato.

    for id, answer_choices in question_lyrics.items():
        unique_values = np.unique(answer_choices, return_counts = True)

        if len(unique_values[0]) == 1 or sum(answer_choices) > 1: # Caso em que nenhuma alternativa foi marcada ou que todas foram marcadas, ou ainda que há mais de uma marcada.
            answer_key[id] = None # Questão Anulada.
        else:
            index = np.argmax(answer_choices)
            answer_key[id] = chr(97 + index) # Realiza a transformação da posição da alternativa, para o caractere correspondente.

    return answer_key

def get_labeled_segmentation_and_properties(answer_key_column):
    """
        Realiza a segmentação, filtragem, e rotulação das questões do gabarito.

        Params:
            answer_key_column -> Imagem RGB de uma coluna do gabarito.

        Returns:
            Tuple(filtered_image_labels, filtered_properties) -> Imagem rotulada e as propriedades filtradas..
    """
    image_gray = rgb2gray(answer_key_column)
        
    binary_image = binarize(image_gray)
    segmentation_preprocessed = preprocessing_segmentation(binary_image)
    segmentation_properties, label_image = calcule_properties(segmentation_preprocessed)
    filtered_image_labels, filtered_properties = filter_regions(label_image, segmentation_properties)

    return filtered_image_labels, filtered_properties

def extract_lyrics(list_answer_keys_columns):
    """
        Extrai respostas de um gabarito.

        Params:
            list_answer_keys_columns -> Lista contendo todas as colunas de um gabarito.

        Returs:
            answer_key -> Dicionário contendo a resposta marcada em cada questão.
    """
    answer_key = {}
    question_index = 0

    for index, answer_key_column in enumerate(list_answer_keys_columns):
        labeled_segmentation, properties = get_labeled_segmentation_and_properties(answer_key_column)
        area_mode = calcule_area_mode(properties)

        try:
            questions_cuts = extract_questions(labeled_segmentation, area_mode, question_index)
            question_lyrics = question_image_to_lyrics(questions_cuts)
            current_answer_key = make_answer_key(question_lyrics)
            answer_key.update(current_answer_key)
            question_index = len(answer_key)
        except:
            question_index += len(answer_key)
            print(f"Não foi possível extrair as questões da coluna {index + 1} do gabarito.")

    return answer_key